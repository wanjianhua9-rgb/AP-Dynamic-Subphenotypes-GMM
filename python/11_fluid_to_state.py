#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11_fluid_to_state.py
反向配对框架：前一日液体暴露 → 次日容量状态。

配对：
  D1 液体（0–24h）  → D2 状态（24–48h）
  D2 液体（24–48h） → D3 状态（48–72h）

结局：次日是否属于 S3（对 S1/S2 为参照）；次日不可分类（U）不计入分母，单独计数。
暴露：当日入量 / 当日平衡，按入院体重标准化（每 10 mL/kg）或绝对体积（每 1 L）。
校正：年龄（每 10 岁）、性别、暴露当日分类状态（S1 参照）。
体重：与主分析完全一致的对数尺度 PMM（5 供体、50 套），每套内除以体重后拟合，鲁宾规则合并。
标准误：个体聚类稳健（pid）。BH-FDR：每个度量尺度 12 次检验（3 队列 × 2 配对 × 2 指标）。
"""
import importlib.util
import json
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUT = os.environ.get("AP_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA, TAB, FIG = os.path.join(OUT, "data"), os.path.join(OUT, "tables"), os.path.join(OUT, "figures")

spec = importlib.util.spec_from_file_location("m08", os.path.join(os.path.dirname(os.path.abspath(__file__)), "08_fluid_models.py"))
m08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m08)

COHORTS = ["Local", "MIMIC"]
CN = {"Local": "本地ICU", "MIMIC": "MIMIC-IV"}


def prep():
    wide = pd.read_csv(os.path.join(DATA, "fluid_patient_wide.csv.gz"))
    wide["male"] = (wide["sex"] == "Male").astype(float)
    for d in (1, 2, 3):
        wide[f"s_D{d}_S2"] = (wide[f"state_D{d}"] == "S2").astype(float)
        wide[f"s_D{d}_S3"] = (wide[f"state_D{d}"] == "S3").astype(float)
    wide["age10"] = wide["age"] / 10
    return wide


def main():
    wide = prep()
    imps = {}
    for co in COHORTS:
        sub = wide[wide["cohort"] == co].reset_index(drop=True)
        W, _, nmiss = m08.impute_weight(sub)
        imps[co] = (sub, W)
        print(f"{co}: 体重缺失 {nmiss}，50 套插补完成")

    TRANS = [(1, "D2", "state_D1", "D1 液体→D2 状态"), (2, "D3", "state_D2", "D2 液体→D3 状态")]

    # ---------------------------------------------------------------- T20 分母
    rows20 = []
    for co in COHORTS:
        sub, W = imps[co]
        for exp, nxt, prior, label in TRANS:
            vol = sub[f"intake{exp}_ml"]
            nxt_st = sub[f"state_{nxt}"]
            has_exp = vol.notna()
            cls = has_exp & nxt_st.isin(["S1", "S2", "S3"])
            ok = cls & sub["death"].notna() & sub[prior].isin(["S1", "S2", "S3"])
            rows20.append(dict(队列=CN[co], 配对=label,
                               暴露可用n=int(has_exp.sum()),
                               暴露且次日可分类n=int(cls.sum()),
                               其中S3=int((cls & (nxt_st == "S3")).sum()),
                               其中非S3=int((cls & nxt_st.isin(["S1", "S2"])).sum()),
                               暴露且次日U=int((has_exp & (nxt_st == "U")).sum()),
                               次日U死亡=int(sub.loc[has_exp & (nxt_st == "U"), "death"].sum()),
                               进入模型n=int(ok.sum()),
                               模型内死亡=int(sub.loc[ok, "death"].sum())))
    t20 = pd.DataFrame(rows20)
    t20.to_csv(os.path.join(TAB, "T20_反向配对人群与分母.csv"), index=False, encoding="utf-8-sig")
    print(t20.to_string(index=False))

    # ---------------------------------------------------------------- 线性模型
    def frame(sub, w, exp, nxt, prior, metric):
        vol = sub[f"{metric}{exp}_ml"]
        st = sub[f"state_{nxt}"]
        keep = (vol.notna() & st.isin(["S1", "S2", "S3"]) & sub["death"].notna()
                & np.isfinite(w) & sub["age"].notna() & sub[prior].isin(["S1", "S2", "S3"]))
        d = sub.loc[keep].copy()
        v = vol.loc[keep].to_numpy(float)
        ww = w[keep.to_numpy()]
        d["x10"] = v / ww / 10.0
        d["xL"] = v / 1000.0
        d["w"] = ww
        d["y"] = (st.loc[keep] == "S3").astype(int).to_numpy()
        return d

    def X_of(d, prior):
        return np.column_stack([d["age10"].to_numpy(float), d["male"].to_numpy(float),
                                (d[prior] == "S2").astype(float), (d[prior] == "S3").astype(float)])

    rows21, rows22, curves = [], [], []
    for co in COHORTS:
        sub, W = imps[co]
        for exp, nxt, prior, label in TRANS:
            for metric in ("intake", "balance"):
                for scale, xc in (("per10mlkg", "x10"), ("per1L", "xL")):
                    betas, vrs, ns, nev, frames, knots_all = [], [], [], [], [], []
                    for i in range(m08.M_IMP):
                        d = frame(sub, W[i], exp, nxt, prior, metric)
                        if len(d) < 30 or d["y"].sum() < 8:
                            continue
                        r = m08.fit_linear(d["y"].to_numpy(float), d[xc].to_numpy(float),
                                           X_of(d, prior), d["pid"].to_numpy())
                        betas.append(r.params[1]); vrs.append(r.cov_params()[1, 1])
                        ns.append(len(d)); nev.append(int(d["y"].sum()))
                        frames.append((d, d[xc].to_numpy(float)))
                        knots_all.append(np.quantile(d[xc].to_numpy(float), [.1, .5, .9]))
                    if not betas:
                        continue
                    est, se, p, _, _ = m08.rubin(betas, vrs)
                    rows21.append(dict(cohort=CN[co], cohort_en=co, transition=label,
                                       metric=metric, metric_cn="入量" if metric == "intake" else "平衡",
                                       scale=scale, n=int(np.mean(ns)), n_S3=int(np.mean(nev)),
                                       OR=np.exp(est), lo=np.exp(est - 1.96 * se),
                                       hi=np.exp(est + 1.96 * se), p=p))
                    # 样条
                    knots = np.mean(np.array(knots_all), axis=0)
                    rb, rv = [], []
                    for d, x in frames:
                        try:
                            rr = m08.fit_rcs(d["y"].to_numpy(float), x, X_of(d, prior),
                                             d["pid"].to_numpy(), knots)
                            rb.append(rr.params[[1, 2]]); rv.append(rr.cov_params()[np.ix_([1, 2], [1, 2])])
                        except Exception:
                            continue
                    if rb:
                        _, _, _, pj = m08.rubin_multi(rb, rv)
                        rows22.append(dict(cohort=CN[co], cohort_en=co, transition=label,
                                           metric=metric, metric_cn="入量" if metric == "intake" else "平衡",
                                           scale=scale, n=int(np.mean(ns)),
                                           knots="; ".join(f"{k:.1f}" for k in knots),
                                           rcs_wald=m08.rubin_multi(rb, rv)[2], p_joint=pj))
                    # 曲线（每 10 mL/kg）
                    if scale == "per10mlkg" and rb:
                        gx = np.linspace(np.quantile(frames[0][1], .05), np.quantile(frames[0][1], .95), 41)
                        x0 = np.quantile(frames[0][1], .10)
                        Ls, Vs = [], []
                        for d, x in frames:
                            try:
                                rr = m08.fit_rcs(d["y"].to_numpy(float), x, X_of(d, prior),
                                                 d["pid"].to_numpy(), knots)
                            except Exception:
                                continue
                            b = rr.params; V = rr.cov_params()
                            base = np.array([1.0, x0, m08.rcs_basis(np.array([x0]), knots)[0],
                                             d["age10"].median(), d["male"].mean(),
                                             (d[prior] == "S2").astype(float).mean(),
                                             (d[prior] == "S3").astype(float).mean()])
                            Zg = np.column_stack([np.ones(len(gx)), gx, m08.rcs_basis(gx, knots),
                                                  np.tile(base[3:], (len(gx), 1))])
                            Dm = Zg - base[None, :]
                            Ls.append((Zg - base[None, :]) @ b + 0)
                            Vs.append(np.einsum("ij,jk,ik->i", Dm, V, Dm))
                        if Ls:
                            m_ = np.mean(Ls, axis=0)
                            curves.append(dict(cohort=CN[co], cohort_en=co, transition=label,
                                               metric=metric, grid=[float(v) for v in gx],
                                               logor=[float(v) for v in m_],
                                               lo=[float(v) for v in m_ - 1.96 * np.sqrt(np.mean(Vs, axis=0) + np.var(Ls, axis=0, ddof=1))],
                                               hi=[float(v) for v in m_ + 1.96 * np.sqrt(np.mean(Vs, axis=0) + np.var(Ls, axis=0, ddof=1))],
                                               ref=float(x0), knots=[float(k) for k in knots]))
                    print(f"  {CN[co]} {label} {metric} {scale}: n={int(np.mean(ns))} S3={int(np.mean(nev))} "
                          f"OR={np.exp(est):.2f} p={p:.3g}")

    lin = pd.DataFrame(rows21)
    lin["q"] = np.nan
    for scale, g in lin.groupby("scale"):
        ok = g["p"].notna()
        lin.loc[g.index[ok], "q"] = m08.bh(g.loc[ok, "p"])
    # eICU-CRD 已整体剔除，不再补记其 D2→D3 分母
    lin.to_csv(os.path.join(TAB, "T21_液体到次日S3模型.csv"), index=False, encoding="utf-8-sig")

    rc = pd.DataFrame(rows22)
    rc["q"] = np.nan
    ok = rc["p_joint"].notna()
    rc.loc[ok, "q"] = m08.bh(rc.loc[ok, "p_joint"])
    rc.to_csv(os.path.join(TAB, "T22_液体到次日S3样条.csv"), index=False, encoding="utf-8-sig")

    json.dump(curves, open(os.path.join(DATA, "rcs_curves_reverse.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    print("\n线性（液体→次日 S3）：")
    print(lin[["cohort", "transition", "metric", "scale", "n", "n_S3", "OR", "lo", "hi", "p", "q"]]
          .round(3).to_string(index=False))
    print("\n样条：")
    print(rc[["cohort", "transition", "metric", "scale", "n", "rcs_wald", "p_joint", "q"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()