#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_fluid_models.py
液体暴露（入量 / 平衡，按 10 mL/kg 与 1 L 两种尺度）与院内死亡的关联。

方法要点
  · 每个住院记录取入院体重；体重缺失在对数尺度以 5 个观测供体、50 次预测均值匹配（PMM）插补；
    插补模型协变量含年龄、性别、身高、前一日六项生理指标、两日液体量、本地入院年份与结局。
  · 每套插补数据集内将体积除以体重，分别拟合 logistic 模型，鲁宾规则合并系数与方差。
  · 校正年龄（每 10 岁）、性别、前一日分类生理容量状态（S1 为参照）；个体聚类稳健标准误。
  · 每个暴露指标单独拟合；线性模型假定观测暴露范围内 log-风险线性。
  · 三节点 RCS（节点取插补数据集 10/50/90 分位数的均值），2 自由度综合检验。
  · BH-FDR：线性关联按“每个度量尺度 12 次检验”校正；样条综合检验、状态-暴露交互各为独立检验族。
  · 敏感性：仅实测体重、体重 ±10% 偏移、共同支持域（三队列暴露重叠区间）。
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")

OUT = os.environ.get("AP_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA, TAB = os.path.join(OUT, "data"), os.path.join(OUT, "tables")
ROOT = os.environ.get("AP_RAW_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw"))
M_IMP, DONORS, SEED = 50, 5, 20261206
rng = np.random.default_rng(SEED)

COHORTS = ["Local", "MIMIC"]
COHORT_CN = {"Local": "本地ICU", "MIMIC": "MIMIC-IV"}


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        val = min(prev, p[i] * n / (rank + 1))
        q[i] = val
        prev = val
    return q


def rubin(betas, variances):
    """鲁宾规则合并：返回估计、标准误、t 分布自由度与双侧 P。"""
    m = len(betas)
    qbar = float(np.mean(betas))
    ubar = float(np.mean(variances))
    b = float(np.var(betas, ddof=1)) if m > 1 else 0.0
    tv = ubar + (1 + 1 / m) * b
    if tv <= 0:
        return qbar, np.nan, np.nan, np.nan, np.nan
    df = (m - 1) * (1 + ubar / ((1 + 1 / m) * b)) ** 2 if b > 0 else np.inf
    se = np.sqrt(tv)
    t = qbar / se
    p = 2 * stats.t.sf(abs(t), df) if np.isfinite(df) else 2 * stats.norm.sf(abs(t))
    return qbar, se, p, df, tv


def rubin_multi(betas, covs):
    """多元鲁宾规则：返回合并向量、总协方差与 2 自由度 Wald 检验 P。"""
    m = len(betas)
    Q = np.mean(np.array(betas), axis=0)
    U = np.mean(np.array(covs), axis=0)
    if m > 1:
        B = np.cov(np.array(betas), rowvar=False, ddof=1)
    else:
        B = np.zeros_like(U)
    T = U + (1 + 1 / m) * B
    wald = float(Q @ np.linalg.pinv(T) @ Q)
    return Q, T, wald, stats.chi2.sf(wald, len(Q))


def rcs_basis(x, knots):
    k1, k2, k3 = knots
    h = (np.maximum(x - k1, 0) ** 3
         - (k3 - k1) / (k3 - k2) * np.maximum(x - k2, 0) ** 3
         + (k2 - k1) / (k3 - k2) * np.maximum(x - k3, 0) ** 3) / (k3 - k1) ** 2
    return h


# ---------------------------------------------------------------- 体重多重插补
def impute_weight(df, m=M_IMP, donors=DONORS):
    """对数尺度 PMM：5 个供体、50 次插补；返回 m×(n,) 的体重矩阵（kg）。"""
    d = df.copy()
    h_med = d["height"].median()
    d["height_f"] = d["height"].fillna(h_med)
    d["height_miss"] = d["height"].isna().astype(float)
    preds = ["age", "male", "height_f", "height_miss",
             "s_D1_S2", "s_D1_S3", "s_D2_S2", "s_D2_S3", "s_D3_S2", "s_D3_S3",
             "hr_D1", "map_D1", "hct_D1", "log_bun_D1", "log_lac_D1", "log_urine_D1",
             "intake2_ml", "balance2_ml", "intake3_ml", "balance3_ml", "death"]
    if d["year"].notna().any():
        d["year_c"] = (d["year"] - d["year"].median()).fillna(0.0)
        preds = preds + ["year_c"]
    X = d[preds].astype(float).copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    # 预测变量内部的缺失用中位数补齐（仅作插补预测，不进入分析）；
    # 整列缺失或零方差的预测项直接剔除
    X = X.drop(columns=[c for c in X.columns if X[c].notna().sum() < 10 or X[c].nunique(dropna=True) < 2])
    X = X.fillna(X.median()).fillna(0.0)
    X.insert(0, "const", 1.0)
    preds = [c for c in X.columns if c != "const"]
    y = np.log(d["weight"].to_numpy(float))
    obs = np.isfinite(y)
    Xo, yo = X.to_numpy()[obs], y[obs]
    Xm = X.to_numpy()[~obs]
    XtX_inv = np.linalg.pinv(Xo.T @ Xo)
    beta = XtX_inv @ Xo.T @ yo
    resid = yo - Xo @ beta
    sigma2 = float(resid @ resid / max(len(yo) - Xo.shape[1], 1))
    cov_b = sigma2 * XtX_inv
    base = d["weight"].to_numpy(float)
    out = np.full((m, len(d)), np.nan)
    for i in range(m):
        bstar = rng.multivariate_normal(beta, cov_b)
        po = Xo @ bstar
        pm = Xm @ bstar
        draw = np.empty(len(pm))
        order = np.argsort(po)
        po_sorted, yo_sorted = po[order], yo[order]
        for j, val in enumerate(pm):
            pos = np.searchsorted(po_sorted, val)
            lo = max(0, pos - donors // 2)
            hi = min(len(po_sorted), lo + donors)
            lo = max(0, hi - donors)
            draw[j] = rng.choice(yo_sorted[lo:hi])
        w = base.copy()
        w[~obs] = np.exp(draw)
        out[i] = w
    return out, X.columns.tolist(), int((~obs).sum())


# ---------------------------------------------------------------- 单次拟合
def fit_linear(y, x, X, groups):
    Xd = np.column_stack([np.ones(len(y)), x, X])
    res = sm.Logit(y, Xd).fit(disp=0, method="newton", maxiter=200,
                              cov_type="cluster", cov_kwds={"groups": groups})
    return res


def fit_rcs(y, x, X, groups, knots):
    h = rcs_basis(x, knots)
    Xd = np.column_stack([np.ones(len(y)), x, h, X])
    res = sm.Logit(y, Xd).fit(disp=0, method="newton", maxiter=200,
                              cov_type="cluster", cov_kwds={"groups": groups})
    return res


def fit_interaction(y, x, X, groups, s3):
    Xd = np.column_stack([np.ones(len(y)), x, x * s3, s3, X])
    res = sm.Logit(y, Xd).fit(disp=0, method="newton", maxiter=200,
                              cov_type="cluster", cov_kwds={"groups": groups})
    return res


def main():
    wide = pd.read_csv(os.path.join(DATA, "fluid_patient_wide.csv.gz"))
    wide["male"] = (wide["sex"] == "Male").astype(float)
    for d in (1, 2, 3):
        wide[f"s_D{d}_S2"] = (wide[f"state_D{d}"] == "S2").astype(float)
        wide[f"s_D{d}_S3"] = (wide[f"state_D{d}"] == "S3").astype(float)
    wide["age10"] = wide["age"] / 10

    imps, diag = {}, {}
    for co in COHORTS:
        sub = wide[wide["cohort"] == co].reset_index(drop=True)
        W, preds, nmiss = impute_weight(sub)
        imps[co] = (sub, W)
        diag[co] = dict(n=len(sub), weight_missing=nmiss, n_imputations=M_IMP,
                        donors=DONORS, predictors=preds,
                        observed_weight_n=int(sub["weight"].notna().sum()))
        print(f"{co}: 体重缺失 {nmiss}，插补完成 {M_IMP} 套")

    rows_lin, rows_rcs, rows_int, rows_sens, rows_supp = [], [], [], [], []
    curves = []

    def _frame(sub, w, prior, vol):
        keep = (sub[prior].isin(["S1", "S2", "S3"]) & vol.notna()
                & sub["death"].notna() & np.isfinite(w) & sub["age"].notna())
        d = sub.loc[keep].copy()
        v = vol.loc[keep].to_numpy(float)
        ww = w[keep.to_numpy()]
        d["x10"] = v / ww / 10.0          # 每 10 mL/kg
        d["xL"] = v / 1000.0              # 每 1 L
        d["w"] = ww
        return d

    def analysis_frame(sub, w, day, metric):
        prior = "state_D1" if day == 2 else "state_D2"
        vol = sub[f"intake{day}_ml"] if metric == "intake" else sub[f"balance{day}_ml"]
        return _frame(sub, w, prior, vol)

    def cum_frame(sub, w, window, metric):
        vol = sub[f"{metric}_{window}_ml"]
        return _frame(sub, w, "state_D1", vol)

    def covars(d, prior_col):
        return np.column_stack([
            d["age10"].to_numpy(float),
            d["male"].to_numpy(float),
            (d[prior_col] == "S2").astype(float),
            (d[prior_col] == "S3").astype(float),
        ])

    # ---------------- 主分析：线性 + RCS + 交互
    for co in COHORTS:
        sub, W = imps[co]
        for day in (2, 3):
            prior_col = "state_D1" if day == 2 else "state_D2"
            for metric in ("intake", "balance"):
                for scale, xcol in (("per10mlkg", "x10"), ("per1L", "xL")):
                    betas, vars_, ns, deaths = [], [], [], []
                    frames, knots_all = [], []
                    for i in range(M_IMP):
                        d = analysis_frame(sub, W[i], day, metric)
                        if len(d) < 30 or d["death"].sum() < 8:
                            continue
                        y = d["death"].to_numpy(float)
                        x = d[xcol].to_numpy(float)
                        X = covars(d, prior_col)
                        try:
                            r = fit_linear(y, x, X, d["pid"].to_numpy())
                        except Exception:
                            continue
                        betas.append(r.params[1]); vars_.append(r.cov_params()[1, 1])
                        ns.append(len(d)); deaths.append(int(y.sum()))
                        frames.append((d, x))
                        knots_all.append(np.quantile(x, [0.1, 0.5, 0.9]))
                    if not betas:
                        continue
                    knots_mean = np.mean(np.array(knots_all), axis=0)
                    rcs_b, rcs_v, int_b, int_v = [], [], [], []
                    for d, x in frames:
                        y = d["death"].to_numpy(float); X = covars(d, prior_col)
                        g = d["pid"].to_numpy()
                        try:
                            rr = fit_rcs(y, x, X, g, knots_mean)
                            idx = [1, 2]
                            rcs_b.append(rr.params[idx])
                            rcs_v.append(rr.cov_params()[np.ix_(idx, idx)])
                            s3 = (d[prior_col] == "S3").to_numpy(float)
                            # 交互模型单独给出 s3 主效应，故协变量矩阵须去掉 S3 列，避免完全共线
                            ri = fit_interaction(y, x, X[:, [0, 1, 2]], g, s3)
                            int_b.append(ri.params[2]); int_v.append(ri.cov_params()[2, 2])
                        except Exception:
                            continue
                    est, se, p, df, _ = rubin(betas, vars_)
                    rows_lin.append(dict(cohort=COHORT_CN[co], cohort_en=co, expo_day=f"D{day}",
                                         metric=metric, metric_cn="入量" if metric == "intake" else "平衡",
                                         scale=scale, n=int(np.mean(ns)), deaths=int(np.mean(deaths)),
                                         OR=np.exp(est), lo=np.exp(est - 1.96 * se),
                                         hi=np.exp(est + 1.96 * se), p=p))
                    qb, tb, wq, pj = rubin_multi(rcs_b, rcs_v)
                    rows_rcs.append(dict(cohort=COHORT_CN[co], cohort_en=co, expo_day=f"D{day}",
                                         metric=metric, metric_cn="入量" if metric == "intake" else "平衡",
                                         scale=scale, n=int(np.mean(ns)),
                                         knots="; ".join(f"{k:.1f}" for k in knots_mean),
                                         rcs_wald=wq, p_joint=pj, df=2))
                    if int_b:
                        ie, ise, ip, _, _ = rubin(int_b, int_v)
                        rows_int.append(dict(cohort=COHORT_CN[co], cohort_en=co, expo_day=f"D{day}",
                                             metric=metric, metric_cn="入量" if metric == "intake" else "平衡",
                                             scale=scale, n=int(np.mean(ns)),
                                             OR_interaction=np.exp(ie),
                                             lo=np.exp(ie - 1.96 * ise), hi=np.exp(ie + 1.96 * ise), p=ip))
                    # ---- RCS 曲线数据（每 10 mL/kg 尺度，以 10 分位为参照，按前一日状态分层）
                    if scale == "per10mlkg":
                        for strat, sname in ((None, "整体"), ("S3", "S3"), ("S1", "非S3")):
                            gx = np.linspace(np.quantile(frames[0][1], .05),
                                             np.quantile(frames[0][1], .95), 41)
                            x0 = np.quantile(frames[0][1], .10)
                            Ls, Vs = [], []
                            for d, x in frames:
                                y = d["death"].to_numpy(float); X = covars(d, prior_col)
                                try:
                                    rr = fit_rcs(y, x, X, d["pid"].to_numpy(), knots_mean)
                                except Exception:
                                    continue
                                b = rr.params; V = rr.cov_params()
                                base = np.array([1.0, x0, rcs_basis(np.array([x0]), knots_mean)[0],
                                                 d["age10"].median(), d["male"].mean(),
                                                 (d[prior_col] == "S2").astype(float).mean(),
                                                 (d[prior_col] == "S3").astype(float).mean()])
                                if strat == "S3":
                                    base[5], base[6] = 0.0, 1.0
                                elif strat == "S1":
                                    base[5], base[6] = 0.0, 0.0
                                Zg = np.column_stack([np.ones(len(gx)), gx,
                                                      rcs_basis(gx, knots_mean), np.tile(base[3:], (len(gx), 1))])
                                Z0 = base[None, :]
                                Lg = Zg @ b; L0 = (Z0 @ b)[0]
                                Dm = Zg - Z0
                                v = np.einsum("ij,jk,ik->i", Dm, V, Dm)
                                Ls.append(Lg - L0); Vs.append(v)
                            if Ls:
                                curves.append(dict(cohort=COHORT_CN[co], cohort_en=co, expo_day=f"D{day}",
                                                   metric=metric, strata=sname,
                                                   grid=[float(v) for v in gx],
                                                   logor=[float(v) for v in np.mean(Ls, axis=0)],
                                                   lo=[float(v) for v in np.mean(Ls, axis=0) - 1.96 * np.sqrt(np.mean(Vs, axis=0) + np.var(Ls, axis=0, ddof=1))],
                                                   hi=[float(v) for v in np.mean(Ls, axis=0) + 1.96 * np.sqrt(np.mean(Vs, axis=0) + np.var(Ls, axis=0, ddof=1))],
                                                   ref=float(x0),
                                                   knots=[float(k) for k in knots_mean]))
                    print(f"  {COHORT_CN[co]} D{day} {metric} {scale}: n={int(np.mean(ns))} "
                          f"OR={np.exp(est):.2f} ({np.exp(est-1.96*se):.2f}-{np.exp(est+1.96*se):.2f}) p={p:.3g}")

    # ---------------- 累计暴露：0–48 h（D1+D2）与 0–72 h（D1+D2+D3），校正 D1 状态
    rows_cum = []
    for co in COHORTS:
        sub, W = imps[co]
        for window, wlabel in (("cum48", "D1+D2（0–48h）"), ("cum72", "D1+D2+D3（0–72h）")):
            for metric in ("intake", "balance"):
                for scale, xcol in (("per10mlkg", "x10"), ("per1L", "xL")):
                    betas, vars_, ns, deaths = [], [], [], []
                    for i in range(M_IMP):
                        d = cum_frame(sub, W[i], window, metric)
                        if len(d) < 30 or d["death"].sum() < 8:
                            continue
                        y = d["death"].to_numpy(float); x = d[xcol].to_numpy(float)
                        X = covars(d, "state_D1")
                        try:
                            r = fit_linear(y, x, X, d["pid"].to_numpy())
                        except Exception:
                            continue
                        betas.append(r.params[1]); vars_.append(r.cov_params()[1, 1])
                        ns.append(len(d)); deaths.append(int(y.sum()))
                    if not betas:
                        continue
                    est, se, p, df, _ = rubin(betas, vars_)
                    rows_cum.append(dict(cohort=COHORT_CN[co], cohort_en=co, window=wlabel,
                                         metric=metric, metric_cn="入量" if metric == "intake" else "平衡",
                                         scale=scale, n=int(np.mean(ns)), deaths=int(np.mean(deaths)),
                                         OR=np.exp(est), lo=np.exp(est - 1.96 * se),
                                         hi=np.exp(est + 1.96 * se), p=p))
                    print(f"  [累计] {COHORT_CN[co]} {wlabel} {metric} {scale}: n={int(np.mean(ns))} "
                          f"OR={np.exp(est):.2f} ({np.exp(est-1.96*se):.2f}-{np.exp(est+1.96*se):.2f}) p={p:.3g}")
    cum = pd.DataFrame(rows_cum)
    cum["q"] = np.nan
    for scale, g in cum.groupby("scale"):
        est = g["p"].notna()
        cum.loc[g.index[est], "q"] = bh(g.loc[est, "p"])
    cum.to_csv(os.path.join(TAB, "T14b_累计液体暴露模型.csv"), index=False, encoding="utf-8-sig")

    # ---------------- 前序液体校正：D2 加 D1、D3 加 D1+D2（按同一尺度）
    for co in COHORTS:
        sub, W = imps[co]
        for day in (2, 3):
            prior_col = "state_D1" if day == 2 else "state_D2"
            for metric in ("intake", "balance"):
                betas, vars_, ns = [], [], []
                for i in range(M_IMP):
                    d = analysis_frame(sub, W[i], day, metric)
                    if len(d) < 30 or d["death"].sum() < 8:
                        continue
                    if day == 2:
                        zraw = pd.to_numeric(sub[f"{metric}1_ml"], errors="coerce")
                    else:
                        zraw = (pd.to_numeric(sub[f"{metric}1_ml"], errors="coerce")
                                + pd.to_numeric(sub[f"{metric}2_ml"], errors="coerce"))
                    z = zraw.loc[d.index].to_numpy(float) / d["w"].to_numpy(float) / 10.0
                    ok = np.isfinite(z)
                    if ok.sum() < len(d) - 3:
                        pass
                    dd = d.loc[ok]
                    if len(dd) < 30 or dd["death"].sum() < 8:
                        continue
                    y = dd["death"].to_numpy(float); x = dd["x10"].to_numpy(float)
                    X = np.column_stack([covars(dd, prior_col), z[ok]])
                    try:
                        r = fit_linear(y, x, X, dd["pid"].to_numpy())
                    except Exception:
                        continue
                    betas.append(r.params[1]); vars_.append(r.cov_params()[1, 1]); ns.append(len(dd))
                if not betas:
                    continue
                est, se, p, df, _ = rubin(betas, vars_)
                rows_sens.append(dict(scenario="前序液体校正", cohort=COHORT_CN[co], cohort_en=co,
                                      expo_day=f"D{day}", metric=metric,
                                      metric_cn="入量" if metric == "intake" else "平衡",
                                      n=int(np.mean(ns)), OR=np.exp(est),
                                      lo=np.exp(est - 1.96 * se), hi=np.exp(est + 1.96 * se), p=p))

    lin = pd.DataFrame(rows_lin)
    # BH：每个度量尺度 12 次检验（3 队列 × 2 暴露日 × 2 液体指标）
    lin["q"] = np.nan
    for scale, g in lin.groupby("scale"):
        est = g["p"].notna()
        lin.loc[g.index[est], "q"] = bh(g.loc[est, "p"])
    rcs = pd.DataFrame(rows_rcs)
    rcs["q"] = np.nan
    g = rcs["p_joint"].notna()
    rcs.loc[g, "q"] = bh(rcs.loc[g, "p_joint"])
    inter = pd.DataFrame(rows_int)
    inter["q"] = np.nan
    g = inter["p"].notna()
    inter.loc[g, "q"] = bh(inter.loc[g, "p"])

    # ---------------- 敏感性：实测体重 / ±10% / 共同支持域
    for co in COHORTS:
        sub, W = imps[co]
        for day in (2, 3):
            prior_col = "state_D1" if day == 2 else "state_D2"
            for metric in ("intake", "balance"):
                for scen, factor, use_obs in (("实测体重", 1.0, True), ("体重-10%", 0.9, False),
                                              ("体重+10%", 1.1, False)):
                    betas, vars_, ns = [], [], []
                    for i in range(M_IMP):
                        d = analysis_frame(sub, W[i], day, metric)
                        if use_obs:
                            d = d[d["weight"].notna()]
                        if len(d) < 30 or d["death"].sum() < 8:
                            continue
                        v = (sub[f"intake{day}_ml"] if metric == "intake" else sub[f"balance{day}_ml"]).loc[d.index].to_numpy(float)
                        x = v / (d["w"].to_numpy(float) * factor) / 10.0
                        y = d["death"].to_numpy(float)
                        X = covars(d, prior_col)
                        try:
                            r = fit_linear(y, x, X, d["pid"].to_numpy())
                        except Exception:
                            continue
                        betas.append(r.params[1]); vars_.append(r.cov_params()[1, 1]); ns.append(len(d))
                        if use_obs and i > 0:
                            break  # 实测体重为单一分析集，无需重复插补
                    if betas:
                        est, se, p, _, _ = rubin(betas, vars_)
                        rows_sens.append(dict(scenario=scen, cohort=COHORT_CN[co], cohort_en=co,
                                              expo_day=f"D{day}", metric=metric,
                                              metric_cn="入量" if metric == "intake" else "平衡",
                                              n=int(np.mean(ns)), OR=np.exp(est),
                                              lo=np.exp(est - 1.96 * se), hi=np.exp(est + 1.96 * se), p=p))

    # ---------------- 共同支持域（暴露 10 mL/kg 尺度，三队列 5–95 分位重叠区间）
    bounds = {}
    for day in (2, 3):
        for metric in ("intake", "balance"):
            los, his = [], []
            for co in COHORTS:
                sub, W = imps[co]
                d = analysis_frame(sub, W[0], day, metric)
                if len(d) > 20:
                    los.append(d["x10"].quantile(.05)); his.append(d["x10"].quantile(.95))
            if los:
                bounds[(day, metric)] = (max(los), min(his))
    for co in COHORTS:
        sub, W = imps[co]
        for day in (2, 3):
            prior_col = "state_D1" if day == 2 else "state_D2"
            for metric in ("intake", "balance"):
                lo_b, hi_b = bounds[(day, metric)]
                betas, vars_, ns = [], [], []
                for i in range(M_IMP):
                    d = analysis_frame(sub, W[i], day, metric)
                    d = d[(d["x10"] >= lo_b) & (d["x10"] <= hi_b)]
                    if len(d) < 30 or d["death"].sum() < 8:
                        continue
                    try:
                        r = fit_linear(d["death"].to_numpy(float), d["x10"].to_numpy(float),
                                       covars(d, prior_col), d["pid"].to_numpy())
                    except Exception:
                        continue
                    betas.append(r.params[1]); vars_.append(r.cov_params()[1, 1]); ns.append(len(d))
                if betas:
                    est, se, p, _, _ = rubin(betas, vars_)
                    rows_supp.append(dict(scenario="共同支持域", cohort=COHORT_CN[co], cohort_en=co,
                                          expo_day=f"D{day}", metric=metric,
                                          metric_cn="入量" if metric == "intake" else "平衡",
                                          support=f"{lo_b:.1f}–{hi_b:.1f} mL/kg/10", n=int(np.mean(ns)),
                                          OR=np.exp(est), lo=np.exp(est - 1.96 * se),
                                          hi=np.exp(est + 1.96 * se), p=p))

    sens = pd.DataFrame(rows_sens)
    supp = pd.DataFrame(rows_supp)

    # ---------------- 入量组分分析：eICU-CRD 已整体剔除，本节不再生成

    # ---------------- 尿量屏蔽后的 D3 状态重分类
    z = np.load(os.path.join(DATA, "gmm_model.npz"))
    pi, mu, cov = z["pi"], z["mu"], z["cov"]
    sc = np.load(os.path.join(DATA, "scaler.npy"))
    raw = pd.read_csv(os.path.join(DATA, "patient_day_raw.csv.gz"))
    d3 = raw[raw["day"] == 3].copy()
    feats = ["hr", "map", "hct", "bun", "urine", "lac"]
    X = d3[feats].to_numpy(float)
    X[:, 3] = np.log(np.clip(X[:, 3], 1e-6, None))
    X[:, 4] = np.log1p(np.clip(X[:, 4], 0, None))
    X[:, 5] = np.log(np.clip(X[:, 5], 1e-6, None))
    X = (X - sc[0]) / sc[1]
    keep_idx = [0, 1, 2, 3, 5]          # 屏蔽尿量
    Xm = X[:, keep_idx]
    mu_m, cov_m = mu[:, keep_idx], cov[:, keep_idx][:, :, keep_idx]
    n = len(Xm)
    lls = np.full((n, len(pi)), -np.inf)
    for k in range(len(pi)):
        ok = np.isfinite(Xm).all(axis=1)
        S = cov_m[k]
        Sinv = np.linalg.pinv(S)
        sign, logdet = np.linalg.slogdet(S)
        diff = Xm - mu_m[k]
        maha = np.einsum("ij,jk,ik->i", diff, Sinv, diff)
        lls[ok, k] = np.log(pi[k]) - 0.5 * (5 * np.log(2 * np.pi) + logdet + maha[ok])
    nobs_m = np.isfinite(Xm).sum(axis=1)
    Z = np.exp(lls - lls.max(axis=1, keepdims=True))
    post = Z / Z.sum(axis=1, keepdims=True)
    lab = np.array(["S1", "S2", "S3"])[post.argmax(axis=1)]
    d3["state_no_urine"] = np.where(nobs_m >= 3, lab, "U")
    d3["masked"] = nobs_m >= 3
    cl = pd.read_csv(os.path.join(DATA, "patient_day_classified.csv.gz"))
    cl3 = cl[cl["day"] == 3][["pid", "state"]].rename(columns={"state": "state_orig"})
    cmp = d3[["pid", "cohort", "state_no_urine", "masked"]].merge(cl3, on="pid", how="left")
    both = cmp[cmp["masked"] & cmp["state_orig"].isin(["S1", "S2", "S3"])]
    agree = float((both["state_no_urine"] == both["state_orig"]).mean())
    s3o = (both["state_orig"] == "S3").astype(int)
    s3n = (both["state_no_urine"] == "S3").astype(int)
    kappa = float(( (s3o == s3n).mean() - (s3o.mean() * s3n.mean() + (1 - s3o.mean()) * (1 - s3n.mean())) )
                  / (1 - (s3o.mean() * s3n.mean() + (1 - s3o.mean()) * (1 - s3n.mean()))))
    urine_void = dict(n_pair=int(len(both)), state_agreement=agree, kappa_s3=kappa,
                      s3_both=int(((s3o == 1) & (s3n == 1)).sum()),
                      s3_lost=int(((s3o == 1) & (s3n == 0)).sum()),
                      s3_gained=int(((s3o == 0) & (s3n == 1)).sum()),
                      new_U=int((cmp["state_no_urine"] == "U").sum()))
    cmp.to_csv(os.path.join(DATA, "d3_state_no_urine.csv.gz"), index=False, compression="gzip")

    # ---------------- 本地入量相对变化
    loc = wide[wide["cohort"] == "Local"].copy()
    lraw = pd.read_excel(os.path.join(ROOT, "2012-2025本地ICU.xlsx"))
    d1 = pd.to_numeric(lraw["infusion volume01"], errors="coerce")
    d2 = pd.to_numeric(lraw["infusion volume02"], errors="coerce")
    loc["rel_change"] = ((d2 - d1) / d1).to_numpy()
    lc = loc[loc["rel_change"].notna() & loc["death"].notna() & loc["rel_change"].between(-0.9, 3)]
    rel = dict(n=len(lc), median=float(lc["rel_change"].median()),
               p25=float(lc["rel_change"].quantile(.25)), p75=float(lc["rel_change"].quantile(.75)),
               death_by_tertile=lc.assign(tert=pd.qcut(lc["rel_change"], 3, labels=["下降", "稳定", "上升"]))
               .groupby("tert", observed=True)["death"].agg(["size", "sum"]).to_dict())
    lc.to_csv(os.path.join(DATA, "local_intake_change.csv.gz"), index=False, compression="gzip")

    # ---------------- 输出
    lin.to_csv(os.path.join(TAB, "T14_液体暴露线性模型.csv"), index=False, encoding="utf-8-sig")
    rcs.to_csv(os.path.join(TAB, "T15_RCS综合检验.csv"), index=False, encoding="utf-8-sig")
    inter.to_csv(os.path.join(TAB, "T16_状态交互检验.csv"), index=False, encoding="utf-8-sig")
    pd.concat([sens, supp], ignore_index=True).to_csv(
        os.path.join(TAB, "T17_敏感性分析.csv"), index=False, encoding="utf-8-sig")
    json.dump(curves, open(os.path.join(DATA, "rcs_curves.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(dict(imputation=diag, urine_masked=urine_void, local_rel_change=rel,
                   support_bounds={f"{k[0]}_{k[1]}": v for k, v in bounds.items()}),
              open(os.path.join(DATA, "fluid_models_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=float)
    print("\n线性模型：")
    print(lin[["cohort", "expo_day", "metric", "scale", "n", "deaths", "OR", "lo", "hi", "p", "q"]]
          .round(3).to_string(index=False))
    print("\n尿量屏蔽 D3 重分类：", urine_void)
    print("本地入量相对变化：", {k: v for k, v in rel.items() if k != "death_by_tertile"})


if __name__ == "__main__":
    main()