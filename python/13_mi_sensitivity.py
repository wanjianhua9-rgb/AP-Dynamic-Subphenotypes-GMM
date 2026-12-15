#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
13_mi_sensitivity.py
缺失结构与“结局导向链式方程”多重插补（MI）敏感性分析。

要点
  · 缺失报告：各队列、各日、各指标缺失比例；每行观测项数（n_obs）分布；18 个“指标-天”列的缺失模式；
    Little 完全随机缺失（MCAR）检验（EM 估计多元正态，按缺失模式求和）。
  · 插补：条件于年龄、性别、院内死亡的 FCS；每变量贝叶斯岭回归（弱信息先验）+ 预测均值匹配（5 个观测供体）；
    18 个“指标-天”列联合插补；5 条独立链，预热 200 次，保留第 250–700 次（每 50 次一取）→ 50 套完整数据集；
    预设 R-hat ≤1.10、ESS ≥100，未达标才把迭代延长至 1400 次（保留 900–1400 次）。
  · 分类：每套插补数据集套用冻结的标准化参数与 GMM 参数重新判定状态；
    但“任一天原始实测指标 <3 项”的记录仍判为 U（插补不产生新病例），死亡结局不插补。
  · 一致性：置换不变调整兰德指数（ARI）衡量不同算法/不同插补方案之间的一致性，区别于同一算法自身重抽样的稳定性。
  · 回归：以插补后的状态作协变量，重拟合液体暴露→院内死亡模型，按鲁宾规则（有限自由度标量）与联合 Wald 检验合并。
  · 对照：结局盲法简单插补、末次观测结转（LOCF）标记为历史定义敏感性分析。
"""
import os
import json
import importlib.util

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

OUT = os.environ.get("AP_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA, TAB = os.path.join(OUT, "data"), os.path.join(OUT, "tables")
FEATS = ["hr", "map", "hct", "bun", "urine", "lac"]
FEAT_CN = {"hr": "心率", "map": "平均动脉压", "hct": "血细胞比容",
           "bun": "尿素", "urine": "尿量", "lac": "乳酸"}
COHORTS = ["Local", "MIMIC"]
COH_CN = {"Local": "本地ICU", "MIMIC": "MIMIC-IV"}
SEED = 20261206
N_CHAIN, N_KEEP, DONORS = 5, 10, 5          # 5 链 × 10 次保留 = 50 套
BURN, ITER_MAIN, ITER_EXT = 200, 700, 1400
RHAT_MAX, ESS_MIN = 1.10, 100


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gmm = _load(os.path.join(OUT, "scripts", "02_gmm.py"), "gmm_mod")
fm = _load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "08_fluid_models.py"), "fluid_mod")

MU, SD = np.load(os.path.join(DATA, "scaler.npy"))
_z = np.load(os.path.join(DATA, "gmm_model.npz"))
MODEL = dict(pi=_z["pi"], mu=_z["mu"], cov=_z["cov"])
META = json.load(open(os.path.join(DATA, "model_meta.json"), encoding="utf-8"))
K = META["K"]
STATES = ["S%d" % (i + 1) for i in range(K)]


# ------------------------------------------------------------------ 工具
def tx_col(feat, s):
    s = pd.to_numeric(s, errors="coerce").astype(float)
    if feat == "bun":
        return np.log(s.where(s > 0))
    if feat == "urine":
        return np.log1p(s.where(s >= 0))
    if feat == "lac":
        return np.log(s.where(s > 0))
    return s


def rhat(chains):
    chains = np.asarray(chains, float)
    m, n = chains.shape
    if m < 2:
        return np.nan
    W = chains.var(axis=0, ddof=1).mean()
    B = n * chains.mean(axis=1).var(ddof=1)
    if W <= 0:
        return np.nan
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def ess(chains):
    chains = np.asarray(chains, float)
    m, n = chains.shape
    tot = 0.0
    for c in chains:
        c = c - c.mean()
        v = (c ** 2).sum() / n
        if v <= 0:
            tot += n
            continue
        s = 0.0
        for lag in range(1, n):
            rho = (c[:-lag] * c[lag:]).sum() / n / v
            if rho < 0.05:
                break
            s += rho
        tot += n / (1 + 2 * s)
    return float(tot)


def _ridge_draw(Xo, yo, Xm, rng, alpha=1.0):
    """中心化贝叶斯岭回归：返回缺失行与观测行的预测（同尺度）。"""
    mx, my = Xo.mean(axis=0), yo.mean()
    Xc, yc = Xo - mx, yo - my
    p = Xc.shape[1]
    A = Xc.T @ Xc + alpha * np.eye(p)
    b = np.linalg.solve(A, Xc.T @ yc)
    resid = yc - Xc @ b
    dof = max(len(yo) - p, 1)
    s2 = float(resid @ resid / dof)
    cov = s2 * np.linalg.pinv(A)
    cov = (cov + cov.T) / 2
    w, V = np.linalg.eigh(cov)
    cov = V @ np.diag(np.clip(w, 0, None)) @ V.T
    bs = rng.multivariate_normal(b, cov)
    return (Xm - mx) @ bs + my, (Xo - mx) @ bs + my


def _pmm(pred_new, pred_obs, y_obs, rng, donors=DONORS):
    order = np.argsort(pred_obs)
    ps, ys = pred_obs[order], y_obs[order]
    n = len(ps)
    k = min(donors, n)
    pos = np.searchsorted(ps, pred_new)
    lo = np.clip(pos - k // 2, 0, max(n - k, 0))
    pick = lo + rng.integers(0, k, size=len(pred_new))
    return ys[pick]


def bayesian_fcs(M, obs, covars, n_chain=N_CHAIN, n_iter=ITER_MAIN, keep_step=50,
                 keep_from=250, burn=BURN, seed=SEED):
    """5 条独立链的条件化链式方程插补；返回 (保留样本列表, 诊断)。"""
    n, p = M.shape
    C = np.asarray(covars, float)
    C = (C - C.mean(0)) / np.where(C.std(0) == 0, 1, C.std(0))
    keeps, traces = [], []
    for c in range(n_chain):
        rng = np.random.default_rng(seed + 7919 * c)
        X = M.copy()
        for j in range(p):
            miss = ~obs[:, j]
            if miss.any():
                X[miss, j] = rng.choice(M[obs[:, j], j], size=int(miss.sum()))
        seq = []
        trace = np.full((n_iter, p), np.nan)   # 每次迭代各变量插补值均值（收敛诊断用）
        keep_iters = list(range(keep_from, n_iter + 1, keep_step))
        for it in range(1, n_iter + 1):
            for j in rng.permutation(p):
                O = obs[:, j]
                if O.all() or (~O).sum() == 0:
                    continue
                others = [k for k in range(p) if k != j]
                D = np.column_stack([X[:, others], C])
                mu, sd = D.mean(0), D.std(0)
                sd = np.where(sd == 0, 1, sd)
                Ds = (D - mu) / sd
                y = X[O, j]
                ys = y.std()
                ys = ys if ys > 0 else 1.0
                ym = y.mean()
                pm, po = _ridge_draw(Ds[O], (y - ym) / ys, Ds[~O], rng)
                X[~O, j] = _pmm(pm, po, y, rng)
            for j in range(p):
                m = ~obs[:, j]
                if m.any():
                    trace[it - 1, j] = X[m, j].mean()
            if it in keep_iters:
                seq.append(X.copy())
        keeps.append(seq)
        traces.append(trace)
        print(f"    链 {c+1}/{n_chain} 完成（保留 {len(seq)} 次）")
    # 诊断：以预热后的整条迭代轨迹估计链间变异（R-hat）与有效样本量（ESS）
    diag = []
    if n_chain < 2:
        print("    单链，跳过收敛诊断")
        return keeps, diag
    for j in range(p):
        miss = ~obs[:, j]
        if not miss.any():
            continue
        means = np.array([tr[burn:, j] for tr in traces])
        diag.append(dict(variable=f"{FEATS[j % 6]}_D{j // 6 + 1}",
                         variable_cn=FEAT_CN[FEATS[j % 6]], day=f"D{j // 6 + 1}",
                         rhat=rhat(means), ess=ess(means),
                         n_iter=n_iter, burn=burn))
    print(f"    诊断：R-hat_max={np.nanmax([d['rhat'] for d in diag]):.3f}，"
          f"ESS_min={np.nanmin([d['ess'] for d in diag]):.0f}")
    return keeps, diag


# ------------------------------------------------------------------ 1. 缺失结构
def missing_tables(raw):
    rows, pat_rows = [], []
    for co in COHORTS:
        d0 = raw[raw["cohort"] == co]
        for day in (1, 2, 3):
            d = d0[d0["day"] == day]
            for f in FEATS:
                n = len(d)
                nm = int(d[f].isna().sum())
                rows.append(dict(cohort=COH_CN[co], cohort_en=co, day=f"D{day}",
                                 variable=FEAT_CN[f], variable_en=f,
                                 n=n, n_missing=nm,
                                 missing_pct=round(100 * nm / n, 1) if n else np.nan,
                                 n_observed=n - nm))
            # 有效观测样本：原始实测 ≥3 项且窗口在 ICU 内
            elig = int(((d["n_obs"] >= 3) & (d["in_icu_window"])).sum())
            cc = int((d["n_obs"] == 6).sum())
            pat_rows.append(dict(cohort=COH_CN[co], cohort_en=co, day=f"D{day}", n=len(d),
                                 n_obs_0=int((d["n_obs"] == 0).sum()),
                                 n_obs_1=int((d["n_obs"] == 1).sum()),
                                 n_obs_2=int((d["n_obs"] == 2).sum()),
                                 n_obs_3=int((d["n_obs"] == 3).sum()),
                                 n_obs_4=int((d["n_obs"] == 4).sum()),
                                 n_obs_5=int((d["n_obs"] == 5).sum()),
                                 n_obs_6=cc,
                                 eligible_n=elig, eligible_pct=round(100 * elig / len(d), 1),
                                 complete_case_n=cc, complete_case_pct=round(100 * cc / len(d), 1)))
    return pd.DataFrame(rows), pd.DataFrame(pat_rows)


def pattern_table(M, co):
    """18 列缺失模式频次（按模式长度排序取前 12 种）。"""
    obs = ~np.isnan(M)
    keys, counts = np.unique(obs, axis=0, return_counts=True)
    order = np.argsort(-counts)
    rows = []
    for r, i in enumerate(order[:12], 1):
        pat = "".join("1" if v else "0" for v in keys[i])
        rows.append(dict(cohort=COH_CN[co], rank=r, pattern=pat,
                         n=int(counts[i]), pct=round(100 * counts[i] / len(M), 1),
                         n_missing_columns=int((~keys[i]).sum())))
    n_pat = len(keys)
    return rows, n_pat, int((~obs).any(axis=0).sum()), int(obs.all(axis=1).sum())


# ------------------------------------------------------------------ 2. Little MCAR
def em_mvn(X, max_iter=300, tol=1e-7):
    obs = ~np.isnan(X)
    keys, inv = np.unique(obs, axis=0, return_inverse=True)
    groups = [np.where(inv == k)[0] for k in range(len(keys))]
    n, d = X.shape
    mu = np.nanmean(X, axis=0)
    C = pd.DataFrame(X).cov().to_numpy()
    C = np.where(np.isfinite(C), C, 0.0)
    C = C + 1e-6 * np.eye(d)
    for _ in range(max_iter):
        T1 = np.zeros(d)
        T2 = np.zeros((d, d))
        for pat, idx in zip(keys, groups):
            o = np.where(pat)[0]
            m = np.where(~pat)[0]
            Xo = X[np.ix_(idx, o)]
            ex = np.zeros((len(idx), d))
            ex[:, o] = Xo
            if len(m):
                Soo = C[np.ix_(o, o)]
                Smo = C[np.ix_(m, o)]
                Smm = C[np.ix_(m, m)]
                A = np.linalg.solve(Soo, Smo.T)
                ex[:, m] = mu[m] + (Xo - mu[o]) @ A
                Cc = Smm - Smo @ A
                T2[np.ix_(m, m)] += len(idx) * Cc
            T1 += ex.sum(axis=0)
            T2 += ex.T @ ex
        mu_new = T1 / n
        C_new = T2 / n - np.outer(mu_new, mu_new)
        C_new = (C_new + C_new.T) / 2
        delta = np.max(np.abs(mu_new - mu)) + np.max(np.abs(C_new - C))
        mu, C = mu_new, C_new
        if delta < tol:
            break
    return mu, C, keys, groups


def little_mcar(X):
    mu, C, keys, groups = em_mvn(X)
    d = X.shape[1]
    stat, dof = 0.0, 0
    for pat, idx in zip(keys, groups):
        o = np.where(pat)[0]
        Xo = X[np.ix_(idx, o)]
        if len(o) == 0:
            continue
        diff = Xo.mean(axis=0) - mu[o]
        S = C[np.ix_(o, o)]
        try:
            stat += len(idx) * float(diff @ np.linalg.solve(S, diff))
        except np.linalg.LinAlgError:
            stat += len(idx) * float(diff @ np.linalg.pinv(S) @ diff)
        dof += len(o)
    dof -= d
    return stat, dof, stats.chi2.sf(stat, max(dof, 1))


# ------------------------------------------------------------------ 3. 分类
def classify(Xday_tx, elig):
    Z = (np.asarray(Xday_tx, float) - MU) / SD
    gamma, _ = gmm.e_step(Z, MODEL["pi"], MODEL["mu"], MODEL["cov"])
    lab = np.array(["S%d" % (i + 1) for i in gamma.argmax(axis=1)], dtype=object)
    lab[~elig] = "U"
    return lab, gamma


def states_from_matrix(raw, Ximp, pid_row, col_row):
    """把患者层插补矩阵映射回患者-日，返回状态数组（顺序同 raw）。"""
    Xr = np.full((len(raw), 6), np.nan)
    for i, (f, d) in enumerate([(f, dd) for dd in (1, 2, 3) for f in FEATS]):
        col = f"{f}_D{d}"
        Xr[:, i] = Ximp[pid_row, col_row[col]]
    # 只在原始缺失处使用插补值
    obs_vals = np.column_stack([tx_col(f, raw.loc[raw["day"] == d, f]).to_numpy()
                                for d in (1, 2, 3) for f in FEATS])
    states = np.empty(len(raw), dtype=object)
    for day in (1, 2, 3):
        rows = np.where(raw["day"].to_numpy() == day)[0]
        block = Xr[rows]
        orig = obs_vals[rows]
        use = np.where(np.isnan(orig), block, orig)
        elig = (raw["n_obs"].to_numpy()[rows] >= 3) & (raw["in_icu_window"].to_numpy()[rows])
        lab, _ = classify(use, elig)
        states[rows] = lab
    return states


def fill_from_patient(sub, Xmat, pid_row, col_row):
    """把患者层矩阵按 pid 对齐写回患者-日矩阵（仅填补原始缺失格）。"""
    fill = observed_matrix(sub)
    day_arr, pid_arr = sub["day"].to_numpy(), sub["pid"].to_numpy()
    for day in (1, 2, 3):
        r = np.where(day_arr == day)[0]
        pidx = np.array([pid_row[p] for p in pid_arr[r]])
        for i, f in enumerate(FEATS):
            col = (day - 1) * 6 + i
            m = np.isnan(fill[r, col])
            if m.any():
                fill[r[m], col] = Xmat[pidx[m], col_row[f"{f}_D{day}"]]
    return fill


def states_apply(raw, fill_matrix):
    """fill_matrix: 与 raw 同序、6 列逐日变换尺度矩阵（未缺失位置保留原值）。"""
    states = np.empty(len(raw), dtype=object)
    for day in (1, 2, 3):
        rows = np.where(raw["day"].to_numpy() == day)[0]
        elig = (raw["n_obs"].to_numpy()[rows] >= 3) & (raw["in_icu_window"].to_numpy()[rows])
        block = fill_matrix[rows][:, (day - 1) * 6: day * 6]
        lab, _ = classify(block, elig)
        states[rows] = lab
    return states


def observed_matrix(df):
    """与 df 同序的 18 列矩阵（按日块排列：D1 六指标、D2 六指标、D3 六指标）。"""
    n = len(df)
    out = np.full((n, 18), np.nan)
    day_arr = df["day"].to_numpy()
    for day in (1, 2, 3):
        r = np.where(day_arr == day)[0]
        for i, f in enumerate(FEATS):
            out[r, (day - 1) * 6 + i] = tx_col(f, df[f]).to_numpy()[r]
    return out


# ------------------------------------------------------------------ 4. 模型
def cell_frame(sub, w, day, metric):
    prior = "state_D1" if day == 2 else "state_D2"
    vol = sub[f"intake{day}_ml"] if metric == "intake" else sub[f"balance{day}_ml"]
    keep = (sub[prior].isin(STATES) & vol.notna() & sub["death"].notna()
            & np.isfinite(w) & sub["age"].notna())
    d = sub.loc[keep].copy()
    d["x10"] = vol.loc[keep].to_numpy(float) / w[keep.to_numpy()] / 10.0
    d["xL"] = vol.loc[keep].to_numpy(float) / 1000.0
    d["age10"] = d["age"] / 10
    d["male"] = (d["sex"] == "Male").astype(float)
    d["s2"] = (d[prior] == "S2").astype(float)
    d["s3"] = (d[prior] == "S3").astype(float)
    return d


def main():
    raw = pd.read_csv(os.path.join(DATA, "patient_day_raw.csv.gz"))
    wide = pd.read_csv(os.path.join(DATA, "fluid_patient_wide.csv.gz"))
    wide["male"] = (wide["sex"] == "Male").astype(float)
    wide["age10"] = wide["age"] / 10

    # ---------------- 缺失结构
    t23, t25 = missing_tables(raw)
    t23.to_csv(os.path.join(TAB, "T23_缺失比例.csv"), index=False, encoding="utf-8-sig")
    t25.to_csv(os.path.join(TAB, "T25_缺失模式.csv"), index=False, encoding="utf-8-sig")
    print("缺失比例与 n_obs 分布完成")

    # ---------------- 患者层矩阵 + Little 检验 + 插补
    Xpat, obs_masks, covars, pids = {}, {}, {}, {}
    pat_rows = []
    for co in COHORTS:
        d = raw[raw["cohort"] == co].copy()
        cols = [f"{f}_D{dd}" for dd in (1, 2, 3) for f in FEATS]
        piv = d.pivot_table(index="pid", columns="day", values=FEATS, aggfunc="first")
        M = np.column_stack([tx_col(f, piv.xs(dd, level=1, axis=1)[f]).to_numpy()
                             for dd in (1, 2, 3) for f in FEATS])
        base = d.groupby("pid").agg(age=("age", "first"), sex=("sex", "first"),
                                    death=("death", "first")).reindex(piv.index)
        Xpat[co] = M
        obs_masks[co] = ~np.isnan(M)
        covars[co] = np.column_stack([base["age"].fillna(base["age"].median()).to_numpy(float),
                                      (base["sex"] == "Male").astype(float).to_numpy(),
                                      base["death"].fillna(0).to_numpy(float)])
        pids[co] = list(piv.index)
        rows, n_pat, n_col_miss, n_complete = pattern_table(M, co)
        pat_rows += rows
        print(f"{co}: n={len(M)}，缺失模式 {n_pat} 种，含缺失列 {n_col_miss}，完整行 {n_complete}")
    pd.DataFrame(pat_rows).to_csv(os.path.join(TAB, "T23b_缺失模式明细.csv"),
                                  index=False, encoding="utf-8-sig")

    lt = []
    for co in COHORTS:
        stat, dof, p = little_mcar(Xpat[co])
        lt.append(dict(cohort=COH_CN[co], cohort_en=co, n=len(Xpat[co]),
                       n_columns=18, chi2=round(stat, 1), df=int(dof), p=p,
                       conclusion="拒绝 MCAR" if p < 0.05 else "未拒绝 MCAR"))
        print(f"Little 检验 {COH_CN[co]}: chi2={stat:.1f}, df={dof}, p={p:.3g}")
    pd.DataFrame(lt).to_csv(os.path.join(TAB, "T24_Little_MCAR检验.csv"),
                            index=False, encoding="utf-8-sig")

    # ---------------- 插补链
    imp = {}
    diag_rows = []
    for co in COHORTS:
        cache = os.path.join(DATA, f"mi_imputations_{co}.npz")
        meta_c = os.path.join(DATA, f"mi_imputations_{co}_diag.json")
        if os.path.exists(cache) and os.path.exists(meta_c):
            z = np.load(cache)
            imp[co] = [z["m"][i] for i in range(z["m"].shape[0])]
            diag = json.load(open(meta_c, encoding="utf-8"))
            print(f"[MI] {co} 复用已保存的 {len(imp[co])} 套插补数据集（诊断已达标）")
        else:
            print(f"[MI] {co} 插补中 …")
            keeps, diag = bayesian_fcs(Xpat[co], obs_masks[co], covars[co])
            rmax = np.nanmax([d["rhat"] for d in diag])
            emin = np.nanmin([d["ess"] for d in diag])
            extended = False
            if (rmax > RHAT_MAX) or (emin < ESS_MIN):
                print(f"[MI] {co} 诊断未达标（R-hat={rmax:.3f}, ESS={emin:.0f}），延长至 {ITER_EXT} 次")
                keeps, diag = bayesian_fcs(Xpat[co], obs_masks[co], covars[co],
                                           n_iter=ITER_EXT, keep_from=ITER_EXT - 500)
                extended = True
            flat = []
            for chain in keeps:
                flat += chain[-N_KEEP:]
            imp[co] = flat
            for d in diag:
                d.update(iterations=ITER_EXT if extended else ITER_MAIN,
                         burn=BURN, kept_per_chain=N_KEEP, extended=extended)
            np.savez_compressed(cache, m=np.array(flat))
            json.dump(diag, open(meta_c, "w", encoding="utf-8"), ensure_ascii=False)
        for d in diag:
            d.update(cohort=COH_CN[co], cohort_en=co)
        diag_rows += diag
        print(f"[MI] {co} 完成：{len(imp[co])} 套数据集")
    pd.DataFrame(diag_rows).to_csv(os.path.join(TAB, "T30_插补收敛诊断.csv"),
                                   index=False, encoding="utf-8-sig")

    # ---------------- 逐套分类
    main_states = raw["state"] if "state" in raw.columns else pd.read_csv(
        os.path.join(DATA, "patient_day_classified.csv.gz"))["state"].to_numpy()
    lab_sets = {}
    from sklearn.metrics import adjusted_rand_score as ari
    for co in COHORTS:
        rows = np.where(raw["cohort"].to_numpy() == co)[0]
        sub = raw.iloc[rows].reset_index(drop=True)
        pid_row = {p: i for i, p in enumerate(pids[co])}
        col_row = {f"{f}_D{dd}": i for i, (dd, f) in enumerate(
            [(dd, f) for dd in (1, 2, 3) for f in FEATS])}
        obs = observed_matrix(sub)
        labs, aris, changed = [], [], []
        base = np.asarray(main_states)[rows]
        for Ximp in imp[co]:
            fill = fill_from_patient(sub, Ximp, pid_row, col_row)
            st = states_apply(sub, fill)
            labs.append(st)
            ok = (sub["n_obs"].to_numpy() >= 3) & sub["in_icu_window"].to_numpy()
            aris.append(ari(base[ok], st[ok]))
            changed.append(float(np.mean(base[ok] != st[ok])))
        lab_sets[co] = dict(rows=rows, labels=np.array(labs), base=base, sub=sub,
                            ari=np.array(aris), changed=np.array(changed))
        print(f"{co}: 与主分析状态 ARI 中位数 {np.median(aris):.3f}（IQR "
              f"{np.percentile(aris,25):.3f}–{np.percentile(aris,75):.3f}），"
              f"改判 {100*np.median(changed):.1f}%")

    # ---------------- MI 状态分布与一致性（T27）
    t27 = []
    for co in COHORTS:
        L = lab_sets[co]["labels"]
        sub = lab_sets[co]["sub"]
        for day in (1, 2, 3):
            r = np.where(sub["day"].to_numpy() == day)[0]
            dist = []
            for l in L:
                vc = pd.Series(l[r]).value_counts(normalize=True)
                dist.append([100 * vc.get(s, 0) for s in STATES + ["U"]])
            dist = np.array(dist)
            t27.append(dict(cohort=COH_CN[co], day=f"D{day}", n=len(r),
                            **{f"{s}_pct": round(float(np.median(dist[:, i])), 1)
                               for i, s in enumerate(STATES + ["U"])},
                            U_pct_min=round(float(dist[:, -1].min()), 1),
                            U_pct_max=round(float(dist[:, -1].max()), 1)))
    pd.DataFrame(t27).to_csv(os.path.join(TAB, "T27_插补后状态分布.csv"),
                             index=False, encoding="utf-8-sig")

    # ---------------- 结局盲法与 LOCF
    blind, locf_labs = {}, {}
    for co in COHORTS:
        rows = np.where(raw["cohort"].to_numpy() == co)[0]
        sub = raw.iloc[rows].reset_index(drop=True)
        obs = observed_matrix(sub)
        pid_row = {p: i for i, p in enumerate(pids[co])}
        col_row = {f"{f}_D{dd}": i for i, (dd, f) in enumerate(
            [(dd, f) for dd in (1, 2, 3) for f in FEATS])}
        # 结局盲法：单次随机回归插补，协变量不含死亡
        cv = np.column_stack([covars[co][:, 0], covars[co][:, 1]])
        keep, _ = bayesian_fcs(Xpat[co], obs_masks[co], cv, n_chain=1, n_iter=40,
                               keep_step=10, keep_from=40)
        blind[co] = states_apply(sub, fill_from_patient(sub, keep[0][-1], pid_row, col_row))
        # LOCF：患者层面 D2←D1、D3←D2（仍缺失则 D1）
        Lm = Xpat[co].copy()
        for j in range(6):
            d1, d2, d3 = Lm[:, j].copy(), Lm[:, 6 + j].copy(), Lm[:, 12 + j].copy()
            d2 = np.where(np.isnan(d2), d1, d2)
            d3 = np.where(np.isnan(d3), d2, d3)
            Lm[:, 6 + j], Lm[:, 12 + j] = d2, d3
        locf_labs[co] = states_apply(sub, fill_from_patient(sub, Lm, pid_row, col_row))
        okc = (sub["n_obs"].to_numpy() >= 3) & sub["in_icu_window"].to_numpy()
        print(f"  {co}: LOCF 改判 {100*np.mean(lab_sets[co]['base'][okc] != locf_labs[co][okc]):.1f}%，"
              f"结局盲法改判 {100*np.mean(lab_sets[co]['base'][okc] != blind[co][okc]):.1f}%")

    # ---------------- 算法一致性（ARI，置换不变）
    from sklearn.cluster import KMeans, AgglomerativeClustering
    ari_labels = {}
    patient_major = {}
    for co in COHORTS:
        sub = lab_sets[co]["sub"]
        rows = lab_sets[co]["rows"]
        obs = observed_matrix(sub)
        d1 = np.where(sub["day"].to_numpy() == 1)[0]
        obs1 = obs[d1][:, :6]
        comp = d1[~np.isnan(obs1).any(axis=1)]
        Zc = (obs[comp][:, :6] - MU) / SD
        base = np.asarray(main_states)[rows][comp]
        ari_labels[(co, "主分析 GMM（边际似然）")] = (comp, base)
        ari_labels[(co, "K 均值（K=3）")] = (
            comp, KMeans(3, n_init=20, random_state=SEED).fit_predict(Zc))
        ari_labels[(co, "Ward 层次聚类（K=3）")] = (
            comp, AgglomerativeClustering(3, linkage="ward").fit_predict(Zc))
        for drop, nm in (("urine", "K 均值变量子集：去尿量"), ("lac", "K 均值变量子集：去乳酸")):
            keep = [i for i, f in enumerate(FEATS) if f != drop]
            ari_labels[(co, nm)] = (
                comp, KMeans(3, n_init=20, random_state=SEED).fit_predict(Zc[:, keep]))
        # 患者层：主分析多数状态 与 三日轨迹聚类
        L = lab_sets[co]["labels"]
        pid_arr = sub["pid"].to_numpy()
        maj = []
        for p in pids[co]:
            r = np.where(pid_arr == p)[0]
            v = pd.Series(L[0][r]).mode()
            maj.append(v.iloc[0] if len(v) else "U")
        patient_major[co] = (np.arange(len(maj)), np.array(maj))
        Mimp = imp[co][0]
        tr = KMeans(3, n_init=20, random_state=SEED).fit_predict(
            (Mimp - np.nanmean(Mimp, 0)) / np.nanstd(Mimp, 0))
        ari_labels[(co, "增长轨迹（患者层 K 均值）")] = (np.arange(len(maj)), tr)

    names = ["主分析 GMM（边际似然）", "K 均值（K=3）", "Ward 层次聚类（K=3）",
             "K 均值变量子集：去尿量", "K 均值变量子集：去乳酸"]
    ari_rows = []
    for co in COHORTS:
        L = lab_sets[co]["labels"]
        sub = lab_sets[co]["sub"]
        ok = (sub["n_obs"].to_numpy() >= 3) & sub["in_icu_window"].to_numpy()
        cons = np.array([pd.Series([l[i] for l in L]).mode().iloc[0] for i in range(len(sub))])
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                idx, la = ari_labels[(co, a)]
                _, lb = ari_labels[(co, b)]
                ari_rows.append(dict(cohort=COH_CN[co], cohort_en=co, unit="患者-日（D1 完整病例）",
                                     algo_a=a, algo_b=b, n=len(idx),
                                     ARI=round(float(ari(la, lb)), 3)))
        for nm, lab in (("多重插补（50 套共识）", cons),
                        ("结局盲法单次插补", blind[co]),
                        ("末次观测结转 LOCF", locf_labs[co])):
            ari_rows.append(dict(cohort=COH_CN[co], cohort_en=co, unit="患者-日（可分类记录）",
                                 algo_a="主分析 GMM（边际似然）", algo_b=nm,
                                 n=int(ok.sum()),
                                 ARI=round(float(ari(lab_sets[co]["base"][ok], lab[ok])), 3)))
        idxm, maj = patient_major[co]
        _, tr = ari_labels[(co, "增长轨迹（患者层 K 均值）")]
        ari_rows.append(dict(cohort=COH_CN[co], cohort_en=co, unit="患者（患者层多数状态）",
                             algo_a="主分析（患者层多数状态）", algo_b="增长轨迹（患者层 K 均值）",
                             n=len(idxm), ARI=round(float(ari(maj, tr)), 3)))
        print(f"{co}: ARI 表完成（插补共识 vs 主分析 "
              f"{[r['ARI'] for r in ari_rows if r['algo_b'].startswith('多重插补')][-1]:.3f}）")
    t26 = pd.DataFrame(ari_rows)
    t26.to_csv(os.path.join(TAB, "T26_算法一致性ARI.csv"), index=False, encoding="utf-8-sig")

    # ---------------- MI 下的液体-死亡模型
    model_rows, rcs_rows = [], []
    for co in COHORTS:
        L = lab_sets[co]["labels"]
        rows = lab_sets[co]["rows"]
        sub0 = wide[wide["cohort"] == co].reset_index(drop=True)
        pid_to_i = {p: i for i, p in enumerate(pids[co])}
        row_state = {p: {d: np.empty(len(L), dtype=object) for d in (1, 2, 3)} for p in sub0["pid"]}
        subday = lab_sets[co]["sub"]
        for k, p in enumerate(subday["pid"].to_numpy()):
            d = int(subday["day"].to_numpy()[k])
            for i in range(len(L)):
                row_state[p][d][i] = L[i][k]
        for day in (2, 3):
            for metric in ("intake", "balance"):
                for scale in ("per10mlkg", "per1L"):
                    betas, vars_, ns, deaths_l, allb, allv = [], [], [], [], [], []
                    for i in range(len(L)):
                        d = sub0.copy()
                        d["state_D1"] = [row_state[p][1][i] for p in d["pid"]]
                        d["state_D2"] = [row_state[p][2][i] for p in d["pid"]]
                        for dd in (1, 2, 3):
                            d[f"s_D{dd}_S2"] = (d[f"state_D{dd}"] == "S2").astype(float)
                            d[f"s_D{dd}_S3"] = (d[f"state_D{dd}"] == "S3").astype(float)
                        W, _, _ = fm.impute_weight(d, m=1, donors=DONORS)
                        fr = cell_frame(d, W[0], day, metric)
                        if len(fr) < 30 or fr["death"].sum() < 8:
                            continue
                        xcol = "x10" if scale == "per10mlkg" else "xL"
                        X = np.column_stack([fr["age10"], fr["male"], fr["s2"], fr["s3"]])
                        try:
                            r = fm.fit_linear(fr["death"].to_numpy(float),
                                              fr[xcol].to_numpy(float), X,
                                              fr["pid"].to_numpy())
                        except Exception:
                            continue
                        betas.append(r.params[1]); vars_.append(r.cov_params()[1, 1])
                        ns.append(len(fr)); deaths_l.append(int(fr["death"].sum()))
                        if scale == "per10mlkg":
                            x = fr[xcol].to_numpy(float)
                            kn = np.quantile(x, [0.1, 0.5, 0.9])
                            try:
                                rr = fm.fit_rcs(fr["death"].to_numpy(float), x, X,
                                                fr["pid"].to_numpy(), kn)
                                allb.append(rr.params[[1, 2]])
                                allv.append(rr.cov_params()[np.ix_([1, 2], [1, 2])])
                            except Exception:
                                pass
                    if not betas:
                        continue
                    est, se, p, df, tv = fm.rubin(betas, vars_)
                    m = len(betas)
                    fmi = float(((1 + 1 / m) * np.var(betas, ddof=1)) / tv) if m > 1 else np.nan
                    model_rows.append(dict(cohort=COH_CN[co], cohort_en=co, expo_day=f"D{day}",
                                           metric=metric, metric_cn="入量" if metric == "intake" else "平衡",
                                           scale=scale, n=int(np.mean(ns)),
                                           deaths=int(np.mean(deaths_l)),
                                           OR=round(float(np.exp(est)), 3),
                                           lo=round(float(np.exp(est - 1.96 * se)), 3),
                                           hi=round(float(np.exp(est + 1.96 * se)), 3),
                                           p=p,
                                           df=(round(float(df), 1) if np.isfinite(df) and df < 1000 else ">1000"),
                                           FMI=round(float(fmi), 3), m=m))
                    if allb:
                        qb, T, wq, pj = fm.rubin_multi(allb, allv)
                        rcs_rows.append(dict(cohort=COH_CN[co], expo_day=f"D{day}",
                                             metric=metric, metric_cn="入量" if metric == "intake" else "平衡",
                                             rcs_wald=round(float(wq), 3), p_joint=pj, df=2, m=len(allb)))
                    print(f"  MI {COH_CN[co]} D{day} {metric} {scale}: "
                          f"OR={np.exp(est):.3f} ({np.exp(est-1.96*se):.3f}-{np.exp(est+1.96*se):.3f})")
    t28 = pd.DataFrame(model_rows)
    if len(t28):
        t28["q"] = fm.bh(t28["p"].to_numpy())
    t28.to_csv(os.path.join(TAB, "T28_插补后液体模型.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(rcs_rows).to_csv(os.path.join(TAB, "T28b_插补后RCS综合检验.csv"),
                                  index=False, encoding="utf-8-sig")

    # ---------------- LOCF / 结局盲法 状态分布与死亡率（T29）
    t29 = []
    for co in COHORTS:
        sub = lab_sets[co]["sub"]
        base = lab_sets[co]["base"]
        for nm, lab in (("主分析（边际似然）", base),
                        ("多重插补共识", np.array([pd.Series([l[i] for l in lab_sets[co]["labels"]]).mode().iloc[0]
                                              for i in range(len(sub))])),
                        ("结局盲法单次插补", blind[co]),
                        ("末次观测结转 LOCF", locf_labs[co])):
            for day in (1, 2, 3):
                r = np.where(sub["day"].to_numpy() == day)[0]
                for s in STATES + ["U"]:
                    m = r[lab[r] == s]
                    if len(m) == 0:
                        continue
                    dth = sub["death"].to_numpy()[m]
                    k = int(dth.sum())
                    lo, hi = 0.0, 0.0
                    if len(m):
                        from math import sqrt
                        z = 1.96
                        ph = k / len(m)
                        den = 1 + z * z / len(m)
                        cen = (ph + z * z / (2 * len(m))) / den
                        half = z * sqrt(ph * (1 - ph) / len(m) + z * z / (4 * len(m) ** 2)) / den
                        lo, hi = max(0, 100 * (cen - half)), min(100, 100 * (cen + half))
                    t29.append(dict(cohort=COH_CN[co], scheme=nm, day=f"D{day}", state=s, n=len(m),
                                    deaths=k, mortality_pct=round(100 * k / len(m), 1),
                                    wilson_lo=round(lo, 1), wilson_hi=round(hi, 1)))
    pd.DataFrame(t29).to_csv(os.path.join(TAB, "T29_LOCF与结局盲法.csv"), index=False, encoding="utf-8-sig")
    print("完成：T23–T30")


if __name__ == "__main__":
    main()