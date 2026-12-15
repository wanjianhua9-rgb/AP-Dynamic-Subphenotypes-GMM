#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_gmm.py
完整协方差高斯混合模型（允许缺失维度：按观测维度取边际似然，不做首要插补）

- 标准化：本地队列 D1 观测均值 + 总体标准差（ddof=0），冻结用于全部队列与全部日
- 变换：log(尿素)、log(乳酸)、log(1+尿量)；心率、MAP、HCT 保持线性
- 拟合：本地队列 D1
- 分类：每行按实际观测维度计算边际后验；有效观测 <3 项 → U
- 置信：最大后验概率 ≥0.70 记为高置信，不改变入组资格
"""
import os, json, itertools
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

OUT = os.environ.get("AP_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(OUT, "data")
FEATS = ["hr", "map", "hct", "bun", "urine", "lac"]
LABELS = {"hr": "心率", "map": "平均动脉压", "hct": "血细胞比容",
          "bun": "尿素", "urine": "尿量", "lac": "乳酸"}
RNG = np.random.default_rng(20261206)


# --------------------------------------------------------------- 变换与标准化
def transform(df):
    X = pd.DataFrame(index=df.index)
    X["hr"] = df["hr"]
    X["map"] = df["map"]
    X["hct"] = df["hct"]
    X["bun"] = np.log(df["bun"].where(df["bun"] > 0))
    X["urine"] = np.log1p(df["urine"].where(df["urine"] >= 0))
    X["lac"] = np.log(df["lac"].where(df["lac"] > 0))
    return X[FEATS].to_numpy(float)


def fit_scaler(X):
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0, ddof=0)
    sd = np.where((sd == 0) | ~np.isfinite(sd), 1.0, sd)
    return mu, sd


# --------------------------------------------------------------- 缺失 GMM
def _patterns(X):
    obs = ~np.isnan(X)
    keys, inv = np.unique(obs, axis=0, return_inverse=True)
    groups = [np.where(inv == k)[0] for k in range(len(keys))]
    return keys, groups


def _log_gauss_obs(X, mu, cov, reg=1e-6):
    """每行在各自观测维度上的对数密度矩阵 n×K"""
    n, d = X.shape
    K = mu.shape[0]
    out = np.full((n, K), -np.inf)
    keys, groups = _patterns(X)
    for pat, idx in zip(keys, groups):
        o = np.where(pat)[0]
        if len(o) == 0:
            continue
        Xo = X[np.ix_(idx, o)]
        for k in range(K):
            S = cov[k][np.ix_(o, o)] + reg * np.eye(len(o))
            try:
                L = np.linalg.cholesky(S)
            except np.linalg.LinAlgError:
                S = S + 1e-4 * np.eye(len(o))
                L = np.linalg.cholesky(S)
            diff = Xo - mu[k][o]
            sol = np.linalg.solve(L, diff.T)
            maha = np.sum(sol ** 2, axis=0)
            logdet = 2 * np.sum(np.log(np.diag(L)))
            out[idx, k] = -0.5 * (len(o) * np.log(2 * np.pi) + logdet + maha)
    return out


def e_step(X, pi, mu, cov):
    lp = _log_gauss_obs(X, mu, cov) + np.log(pi + 1e-300)
    ll = logsumexp(lp, axis=1)
    gamma = np.exp(lp - ll[:, None])
    bad = ~np.isfinite(ll)
    if bad.any():                      # 全维度缺失：均匀后验，不参与参数估计贡献
        gamma[bad, :] = 1.0 / gamma.shape[1]
        ll = np.where(bad, 0.0, ll)
    return gamma, ll


def _cond_expect(Xo, mu_o, mu_m, S_oo, S_mo, S_mm):
    """返回 E[x_m|x_o] (n×m) 与 Cov[x_m|x_o] (m×m)"""
    if S_mo.shape[0] == 0:
        return np.zeros((Xo.shape[0], 0)), np.zeros((0, 0))
    A = np.linalg.solve(S_oo, S_mo.T)          # d_o × d_m
    xm = mu_m + (Xo - mu_o) @ A
    C = S_mm - S_mo @ A
    return xm, C


def m_step(X, gamma):
    n, d = X.shape
    Nk = gamma.sum(axis=0) + 1e-10
    pi = Nk / n
    K = gamma.shape[1]
    mu = np.zeros((K, d))
    cov = np.zeros((K, d, d))
    keys, groups = _patterns(X)
    for k in range(K):
        s1 = np.zeros(d)
        s2 = np.zeros((d, d))
        for pat, idx in zip(keys, groups):
            o = np.where(pat)[0]
            m = np.where(~pat)[0]
            g = gamma[idx, k]
            Xo = X[np.ix_(idx, o)]
            S = cov[k]  # 占位，实际用上一步 cov
            # 用上一轮参数做条件期望
            Soo = _prev_cov[k][np.ix_(o, o)] + 1e-6 * np.eye(len(o))
            Smo = _prev_cov[k][np.ix_(m, o)] if len(m) else np.zeros((0, len(o)))
            Smm = _prev_cov[k][np.ix_(m, m)] if len(m) else np.zeros((0, 0))
            xm, C = _cond_expect(Xo, _prev_mu[k][o], _prev_mu[k][m], Soo, Smo, Smm)
            n_i = len(idx)
            ex = np.zeros((n_i, d))
            ex[:, o] = Xo
            ex[:, m] = xm
            s1 += g @ ex
            exx = np.einsum("ni,nj->nij", ex, ex)
            if len(m):
                inner = C[None, :, :] + np.einsum("ni,nj->nij", xm, xm)
                exx[np.ix_(np.arange(n_i), m, m)] = inner
            s2 += np.einsum("n,nij->ij", g, exx)
        mu[k] = s1 / Nk[k]
        Ck = s2 / Nk[k] - np.outer(mu[k], mu[k])
        Ck = (Ck + Ck.T) / 2
        w, V = np.linalg.eigh(Ck)
        w = np.clip(w, 1e-6, None)
        cov[k] = V @ np.diag(w) @ V.T
    return pi, mu, cov


_prev_mu = None
_prev_cov = None


def fit_gmm(X, K, n_init=8, max_iter=800, tol=1e-7, seed=0):
    global _prev_mu, _prev_cov
    n, d = X.shape
    complete = ~np.isnan(X).any(axis=1)
    Xc = X[complete]
    if len(Xc) < K * 5:
        Xc = np.where(np.isnan(X), np.nanmean(X, axis=0), X)  # 仅用于初始化的临时填补
        init_pool_is_imputed = True
    else:
        init_pool_is_imputed = False

    best = None
    for it in range(n_init):
        rng = np.random.default_rng(seed + 1000 * it)
        km = KMeans(n_clusters=K, n_init=3, random_state=int(rng.integers(1e6))).fit(
            Xc if not init_pool_is_imputed else np.where(np.isnan(X), np.nanmean(X, axis=0), X))
        centers = km.cluster_centers_
        mu = centers.copy()
        cov = np.array([np.cov(Xc.T) if len(Xc) > d else np.eye(d) for _ in range(K)])
        cov = cov + 1e-4 * np.eye(d)
        pi = np.full(K, 1 / K)
        _prev_mu, _prev_cov = mu.copy(), cov.copy()
        prev_ll = -np.inf
        for r in range(max_iter):
            gamma, ll = e_step(X, pi, mu, cov)
            cur = ll.sum()
            _prev_mu, _prev_cov = mu.copy(), cov.copy()
            pi, mu, cov = m_step(X, gamma)
            if np.isfinite(prev_ll) and abs(cur - prev_ll) < tol * max(1, abs(prev_ll)):
                break
            prev_ll = cur
        gamma, ll = e_step(X, pi, mu, cov)
        total = ll.sum()
        if best is None or total > best["ll"]:
            best = dict(ll=total, pi=pi, mu=mu, cov=cov, gamma=gamma, iters=r + 1)
    # 标签按 D1 原始尿素后验加权均值升序排列
    return best


def order_labels(model, X_raw_bun):
    mu_bun = model["mu"][:, 3]           # 标准化后 log 尿素
    order = np.argsort(mu_bun)
    return order


def permute(model, order):
    return dict(ll=model["ll"], pi=model["pi"][order], mu=model["mu"][order],
                cov=model["cov"][order], gamma=model["gamma"][:, order],
                iters=model["iters"], order=order)


def n_params(K, d=6):
    return (K - 1) + K * d + K * d * (d + 1) / 2


def predict(X, model):
    gamma, ll = e_step(X, model["pi"], model["mu"], model["cov"])
    return gamma, ll


def main():
    df = pd.read_csv(os.path.join(DATA, "patient_day_raw.csv.gz"))
    Xt = transform(df)
    loc1 = (df["cohort"] == "Local") & (df["day"] == 1)
    scaler_path = os.path.join(DATA, "scaler.npy")
    if os.path.exists(scaler_path):
        sc = np.load(scaler_path); mu_s, sd_s = sc[0], sc[1]
    else:
        mu_s, sd_s = fit_scaler(Xt[loc1.to_numpy()])
        np.save(scaler_path, np.vstack([mu_s, sd_s]))
    Z = (Xt - mu_s) / sd_s
    Xfit = Z[loc1.to_numpy()]

    sel_path = os.path.join(DATA, "model_selection.csv")
    model_path = os.path.join(DATA, "gmm_model.npz")
    meta_path = os.path.join(DATA, "model_meta.json")

    if os.path.exists(model_path) and os.path.exists(sel_path) and os.path.exists(meta_path):
        meta = json.load(open(meta_path, encoding="utf-8"))
        K, K_best, K_icl = meta["K"], meta["K_bic"], meta["K_icl"]
        z = np.load(model_path)
        model = dict(pi=z["pi"], mu=z["mu"], cov=z["cov"], ll=np.nan, iters=np.nan)
        sel_df = pd.read_csv(sel_path)
        print("载入已拟合模型：K=%d（BIC 选择 %d，ICL 选择 %d）" % (K, K_best, K_icl))
    else:
        sel, models = [], {}
        for K_ in range(1, 7):
            m = fit_gmm(Xfit, K_, n_init=10 if K_ > 1 else 1, seed=100 * K_)
            m = permute(m, order_labels(m, None))
            models[K_] = m
            n = len(Xfit)
            bic = -2 * m["ll"] + n_params(K_) * np.log(n)
            ent = -np.sum(m["gamma"] * np.log(m["gamma"] + 1e-12)) / n
            sel.append(dict(K=K_, loglik=m["ll"], BIC=bic, AIC=-2 * m["ll"] + 2 * n_params(K_),
                            entropy=ent, min_weight=float(m["pi"].min()),
                            min_size=int(gamma_size := (gamma_n := len(Xfit)) * m["pi"].min()),
                            iters=m["iters"]))
        sel_df = pd.DataFrame(sel)
        K_best = int(sel_df.loc[sel_df["BIC"].idxmin(), "K"])
        sel_df["ICL"] = sel_df["BIC"] + 2 * sel_df["entropy"] * len(Xfit)
        K_icl = int(sel_df.loc[sel_df["ICL"].idxmin(), "K"])
        sel_df.to_csv(sel_path, index=False, encoding="utf-8-sig")
        K = K_best
        model = models[K]
        np.savez(model_path, pi=model["pi"], mu=model["mu"], cov=model["cov"])
        json.dump(dict(K=K, K_bic=K_best, K_icl=K_icl, scaler_mean=mu_s.tolist(),
                       scaler_sd=sd_s.tolist(), features=FEATS, n_train=int(len(Xfit)),
                       n_complete=int((~np.isnan(Xfit).any(axis=1)).sum())),
                  open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("BIC 选择 K=%d；ICL 选择 K=%d" % (K_best, K_icl))

    # ---- 分类
    gamma_all, ll_all = predict(Z, model)
    df["state"] = ["S%d" % (i + 1) for i in gamma_all.argmax(axis=1)]
    df["maxp"] = gamma_all.max(axis=1)
    df["entropy"] = -np.sum(gamma_all * np.log(gamma_all + 1e-12), axis=1) / np.log(K)
    for k in range(K):
        df["p_S%d" % (k + 1)] = gamma_all[:, k]
    df["eligible"] = (df["n_obs"] >= 3) & df["in_icu_window"]
    df.loc[~df["eligible"], "state"] = "U"
    df["confident_flag"] = df["eligible"] & (df["maxp"] >= 0.70)
    df["confident_state"] = np.where(df["confident_flag"], df["state"], "U")

    # ---- 拟合质量
    g_train, _ = predict(Xfit, model)
    comp = ~np.isnan(Xfit).any(axis=1)
    lab = g_train.argmax(axis=1)
    sil = float(silhouette_score(Xfit[comp], lab[comp])) if comp.sum() > 10 else np.nan
    qual = dict(K=K, silhouette_local_D1=sil,
                mean_maxp_local_D1=float(g_train.max(axis=1).mean()),
                pct_confident_local_D1=float((g_train.max(axis=1) >= .70).mean()),
                complete_cases=int(comp.sum()),
                n_train=int(len(Xfit)))
    print("质量：", qual)

    sens_path = os.path.join(DATA, "sensitivity_model.json")
    if os.path.exists(sens_path):
        sens = json.load(open(sens_path, encoding="utf-8"))
        sens["quality"] = qual
    else:
        base_lab = df.loc[loc1, "state"].to_numpy()
        idx_all = np.where(loc1.to_numpy())[0]
        boot = []
        for b in range(20):
            idx = RNG.choice(idx_all, size=len(idx_all), replace=True)
            mb = fit_gmm(Z[idx], K, n_init=2, max_iter=300, seed=5000 + b)
            gb, _ = predict(Z[idx_all], mb)
            boot.append(adjusted_rand_score(base_lab, gb.argmax(axis=1)))
        boot = np.array(boot)

        d1 = (df["day"] == 1).to_numpy() & df["in_icu_window"].to_numpy()
        mp = fit_gmm(Z[d1], K, n_init=4, max_iter=400, seed=777)
        gp, _ = predict(Z[d1], mp)
        ari_pooled = adjusted_rand_score(df.loc[d1, "state"].to_numpy(), gp.argmax(axis=1))

        cc = loc1.to_numpy() & (~np.isnan(Xt).any(axis=1))
        mc = fit_gmm(Z[cc], K, n_init=4, max_iter=400, seed=999)
        gc, _ = predict(Z[cc], mc)
        ari_cc = adjusted_rand_score(df.loc[cc, "state"].to_numpy(), gc.argmax(axis=1))

        ari_k = {}
        for kk in [K - 1, K + 1]:
            if kk < 2:
                continue
            mk = fit_gmm(Xfit, kk, n_init=3, max_iter=400, seed=300 + kk)
            gk, _ = predict(Z[loc1.to_numpy()], mk)
            ari_k[kk] = float(adjusted_rand_score(base_lab, gk.argmax(axis=1)))

        sens = dict(bootstrap_ari_median=float(np.median(boot)),
                    bootstrap_ari_q1=float(np.percentile(boot, 25)),
                    bootstrap_ari_q3=float(np.percentile(boot, 75)),
                    ari_pooled_fit=float(ari_pooled), ari_complete_case_fit=float(ari_cc),
                    ari_alt_K={str(k): v for k, v in ari_k.items()})
    sens["quality"] = qual
    json.dump(sens, open(sens_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    df.to_csv(os.path.join(DATA, "patient_day_classified.csv.gz"), index=False, encoding="utf-8-sig")
    print(df.groupby(["cohort", "day"]).state.value_counts().unstack(fill_value=0).to_string())
    print("\n分类与置信：")
    print(df.groupby(["cohort", "day"]).apply(
        lambda d: pd.Series({"n": len(d), "U": int((d.state == "U").sum()),
                             "U_pct": round((d.state == "U").mean() * 100, 1),
                             "confident_pct": round(d.confident_flag.mean() * 100, 1)}),
        include_groups=False).to_string())


if __name__ == "__main__":
    main()
