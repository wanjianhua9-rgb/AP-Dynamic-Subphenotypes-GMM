#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_tables.py —— 统计分析与结果表
输出 tables/*.csv 及 结果表.xlsx（多工作表、格式化）
"""
import os, json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import logit

OUT = os.environ.get("AP_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA, TAB = os.path.join(OUT, "data"), os.path.join(OUT, "tables")
os.makedirs(TAB, exist_ok=True)
COH = ["Local", "MIMIC"]
COH_CN = {"Local": "本地ICU", "MIMIC": "MIMIC-IV"}
VARS = ["hr", "map", "hct", "bun", "urine", "lac"]
VAR_CN = {"hr": "心率(bpm)", "map": "MAP(mmHg)", "hct": "血细胞比容(%)",
          "bun": "尿素(mmol/L)", "urine": "尿量(mL/24h)", "lac": "乳酸(mmol/L)"}

df = pd.read_csv(os.path.join(DATA, "patient_day_classified.csv.gz"))
meta = json.load(open(os.path.join(DATA, "model_meta.json"), encoding="utf-8"))
sens = json.load(open(os.path.join(DATA, "sensitivity_model.json"), encoding="utf-8"))
K = meta["K"]
STATES = ["S%d" % (i + 1) for i in range(K)]
results = {}


def bh(p):
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    q = np.full_like(p, np.nan)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    q[ok] = out
    return q


# ---------------------------------------------------------------- T1 基线
def t1_baseline():
    rows = []
    for c in COH:
        p = df[(df.cohort == c) & (df.day == 1)]
        n = len(p)
        male = (p.sex == "Male").sum()
        rows.append({
            "队列": COH_CN[c], "例数": n,
            "年龄(岁)": f"{p.age.median():.0f} ({p.age.quantile(.25):.0f}–{p.age.quantile(.75):.0f})",
            "男性 n(%)": f"{male} ({male / n * 100:.1f})",
            "ICU住院日": f"{p.los_icu_day.median():.2f} ({p.los_icu_day.quantile(.25):.2f}–{p.los_icu_day.quantile(.75):.2f})",
            "住院日": f"{p.los_hosp_day.median():.2f} ({p.los_hosp_day.quantile(.25):.2f}–{p.los_hosp_day.quantile(.75):.2f})",
            "APACHE II/APS III 中位": f"{p.apache.median():.0f}" if p.apache.notna().any() else "—",
            "SOFA 中位": f"{p.sofa.median():.0f}" if p.sofa.notna().any() else "—",
            "院内死亡 n(%)": f"{int(p.death.sum())} ({p.death.mean() * 100:.1f})",
        })
    t = pd.DataFrame(rows)
    results["t1"] = t
    return t


# ---------------------------------------------------------------- T2 指标可用性
def t2_availability():
    rows = []
    for c in COH:
        for d in [1, 2, 3]:
            s = df[(df.cohort == c) & (df.day == d)]
            r = {"队列": COH_CN[c], "时间窗": f"D{d}", "记录数": len(s),
                 "ICU内记录": int(s.in_icu_window.sum())}
            for v in VARS:
                r[VAR_CN[v]] = f"{s[v].notna().sum()} ({s[v].notna().mean() * 100:.0f}%)"
            r["六项完整 n(%)"] = f"{int((s.n_obs == 6).sum())} ({(s.n_obs == 6).mean() * 100:.0f}%)"
            r["≥3项 n(%)"] = f"{int((s.n_obs >= 3).sum())} ({(s.n_obs >= 3).mean() * 100:.0f}%)"
            rows.append(r)
    t = pd.DataFrame(rows)
    results["t2"] = t
    return t


# ---------------------------------------------------------------- T3 模型选择
def t3_model_selection():
    t = pd.read_csv(os.path.join(DATA, "model_selection.csv"))
    t = t[["K", "loglik", "AIC", "BIC", "ICL", "entropy", "min_size", "iters"]].copy()
    t.columns = ["成分数 K", "对数似然", "AIC", "BIC", "ICL", "归一化熵", "最小组样本量", "迭代次数"]
    t["对数似然"] = t["对数似然"].round(2)
    for c in ["AIC", "BIC", "ICL"]:
        t[c] = t[c].round(1)
    t["归一化熵"] = t["归一化熵"].round(3)
    t["选择"] = np.where(t["成分数 K"] == meta["K_bic"], "BIC 最优", "")
    t.loc[t["成分数 K"] == meta["K_icl"], "选择"] = (t.loc[t["成分数 K"] == meta["K_icl"], "选择"] + " / ICL 最优").str.strip()
    results["t3"] = t
    return t


# ---------------------------------------------------------------- T4 亚型画像
def t4_profiles():
    rows = []
    for c in COH:
        for d in [1, 2, 3]:
            s = df[(df.cohort == c) & (df.day == d) & df.state.isin(STATES)]
            for st in STATES:
                x = s[s.state == st]
                if len(x) == 0:
                    continue
                r = {"队列": COH_CN[c], "时间窗": f"D{d}", "亚型": st, "n": len(x)}
                for v in VARS:
                    ser = x[v].dropna()
                    if len(ser):
                        r[VAR_CN[v]] = f"{ser.median():.1f} ({ser.quantile(.25):.1f}–{ser.quantile(.75):.1f})"
                    else:
                        r[VAR_CN[v]] = "—"
                r["平均最大后验"] = round(x.maxp.mean(), 3)
                r["院内死亡率%"] = round(x.death.mean() * 100, 1)
                rows.append(r)
    t = pd.DataFrame(rows)
    results["t4"] = t
    return t


# ---------------------------------------------------------------- T5 分类分布与置信
def t5_distribution():
    rows = []
    for c in COH:
        for d in [1, 2, 3]:
            s = df[(df.cohort == c) & (df.day == d)]
            n = len(s)
            r = {"队列": COH_CN[c], "时间窗": f"D{d}", "记录数": n}
            for st in STATES:
                r[f"{st} n(%)"] = f"{int((s.state == st).sum())} ({(s.state == st).mean() * 100:.1f})"
            r["U n(%)"] = f"{int((s.state == 'U').sum())} ({(s.state == 'U').mean() * 100:.1f})"
            r["高置信 n(%)"] = f"{int(s.confident_flag.sum())} ({s.confident_flag.mean() * 100:.1f})"
            r["平均最大后验"] = round(s.maxp.mean(), 3) if s.maxp.notna().any() else np.nan
            r["平均归一化熵"] = round(s.entropy.mean(), 3)
            rows.append(r)
    t = pd.DataFrame(rows)
    results["t5"] = t
    return t


# ---------------------------------------------------------------- T6 转换矩阵
def t6_transitions():
    cats = STATES + ["U"]
    rows = []
    for c in COH:
        for a, b in [(1, 2), (2, 3)]:
            p = df[(df.cohort == c) & df.day.isin([a, b])].pivot_table(
                index="pid", columns="day", values="state", aggfunc="first")
            p = p.dropna(subset=[a, b])
            p = p[p[a].isin(cats) & p[b].isin(cats)]
            ct = pd.crosstab(p[a], p[b]).reindex(index=cats, columns=cats, fill_value=0)
            for i in cats:
                tot = ct.loc[i].sum()
                if tot == 0:
                    continue
                r = {"队列": COH_CN[c], "转换": f"D{a}→D{b}", "起始状态": i, "n": tot}
                for j in cats:
                    r[f"→{j} %"] = round(ct.loc[i, j] / tot * 100, 1)
                r["保持原状态%"] = round(ct.loc[i, i] / tot * 100, 1)
                rows.append(r)
    t = pd.DataFrame(rows)
    results["t6"] = t
    return t


# ---------------------------------------------------------------- 回归
def fit_or(d, formula, term_prefix):
    d = d.dropna(subset=["death"]).copy()
    out = []
    try:
        m = logit(formula, data=d).fit(disp=0, maxiter=200)
        for term in m.params.index:
            if term.startswith(term_prefix):
                b, se = m.params[term], m.bse[term]
                out.append(dict(term=term, OR=float(np.exp(b)),
                                lo=float(np.exp(b - 1.96 * se)), hi=float(np.exp(b + 1.96 * se)),
                                p=float(m.pvalues[term]), n=int(m.nobs)))
    except Exception as e:
        out.append(dict(term="ERR:" + str(e), OR=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=len(d)))
    return out


def t7_outcomes():
    rows, tests = [], []
    for c in COH:
        for d in [1, 2, 3]:
            s = df[(df.cohort == c) & (df.day == d) & df.state.isin(STATES)]
            if len(s) == 0:
                continue
            tab = pd.crosstab(s.state, s.death)
            for st in STATES:
                x = s[s.state == st]
                if len(x) == 0:
                    continue
                k, n = int(x.death.sum()), len(x)
                lo, hi = stats.beta.ppf([.025, .975], k + .5, n - k + .5) if n else (np.nan, np.nan)
                rows.append({"队列": COH_CN[c], "时间窗": f"D{d}", "亚型": st, "n": n,
                             "死亡 n": k, "死亡率%": round(k / n * 100, 1),
                             "95%CI": f"{lo * 100:.1f}–{hi * 100:.1f}"})
            if tab.shape[1] == 2 and tab.shape[0] >= 2 and tab.values.min() >= 0:
                chi2, p, _, _ = stats.chi2_contingency(tab)
                tests.append({"队列": COH_CN[c], "时间窗": f"D{d}", "检验": "χ² 三组死亡率比较",
                              "统计量": round(chi2, 2), "P": p})

    # 未校正 / 校正 OR（D1 为索引时点）
    ors = []
    for c in COH:
        s = df[(df.cohort == c) & (df.day == 1) & df.state.isin(STATES)].copy()
        s["state"] = pd.Categorical(s.state, categories=STATES)
        s["male"] = (s.sex == "Male").astype(float)
        for lbl, formula in [("未校正", "death ~ C(state, Treatment('S1'))"),
                             ("校正年龄性别", "death ~ C(state, Treatment('S1')) + age + male")]:
            for r in fit_or(s, formula, "C(state"):
                r.update({"队列": COH_CN[c], "模型": lbl})
                ors.append(r)
        # 校正严重度（队列可得评分）
        if c == "Local":
            f = "death ~ C(state, Treatment('S1')) + age + male + apache + sofa"
        elif c == "MIMIC":
            f = "death ~ C(state, Treatment('S1')) + age + male + sofa + apache"
        else:
            f = "death ~ C(state, Treatment('S1')) + age + male + apache"
        for r in fit_or(s, f, "C(state"):
            r.update({"队列": COH_CN[c], "模型": "校正年龄性别+严重度"})
            ors.append(r)

    ors = pd.DataFrame(ors)
    ors["状态"] = ors["term"].str.extract(r"\[T\.(S\d)\]")[0]
    ors["OR (95%CI)"] = ors.apply(lambda r: f"{r.OR:.2f} ({r.lo:.2f}–{r.hi:.2f})", axis=1)
    ors["P"] = ors["p"].map(lambda v: f"{v:.4f}" if pd.notna(v) else "")
    ors_out = ors[["队列", "模型", "状态", "n", "OR", "lo", "hi", "OR (95%CI)", "P"]]
    t_tests = pd.DataFrame(tests)
    t_tests["P_FDR"] = bh(t_tests["P"].values)
    results["t7"] = pd.DataFrame(rows)
    results["t7b"] = ors_out
    results["t7c"] = t_tests
    return pd.DataFrame(rows), ors_out, t_tests


# ---------------------------------------------------------------- T8 敏感性
def t8_sensitivity():
    q = sens["quality"]
    rows = [
        {"项目": "模型选择", "结果": f"BIC 最优 K={meta['K_bic']}；ICL 最优 K={meta['K_icl']}；主分析采用 K={K}"},
        {"项目": "训练样本", "结果": f"本地 D1 n={q['n_train']}，六项完整 n={q['complete_cases']}"},
        {"项目": "平均最大后验 (本地D1)", "结果": f"{q['mean_maxp_local_D1']:.3f}"},
        {"项目": "高置信比例 (本地D1)", "结果": f"{q['pct_confident_local_D1'] * 100:.1f}%"},
        {"项目": "轮廓系数 (本地D1 完整病例)", "结果": f"{q['silhouette_local_D1']:.3f}"},
        {"项目": "Bootstrap 重抽样稳定性 (20 次, ARI 中位数)", "结果": f"{sens['bootstrap_ari_median']:.3f} (IQR {sens['bootstrap_ari_q1']:.3f}–{sens['bootstrap_ari_q3']:.3f})"},
        {"项目": "合并两库 D1 重新拟合 vs 主模型 (ARI)", "结果": f"{sens['ari_pooled_fit']:.3f}"},
        {"项目": "仅完整病例拟合 vs 主模型 (ARI)", "结果": f"{sens['ari_complete_case_fit']:.3f}"},
    ]
    for k, v in sens["ari_alt_K"].items():
        rows.append({"项目": f"K={k} 重新拟合 vs 主模型 (ARI)", "结果": f"{v:.3f}"})
    rows += [
        {"项目": "MIMIC MAP", "结果": "由逐日收缩压 CBP01—03 与舒张压（源表“SBP”列，均值 73.5 mmHg）按 MAP=DBP+(SBP−DBP)/3 计算，并要求 SBP>DBP；得到 D1/D2/D3 覆盖率 92.9%/63.0%/41.2%"},
        {"项目": "异常值", "结果": "按生理边界剔除超界单元格（不填补），明细见 qc_out_of_range.csv"},
        {"项目": "U 的含义", "结果": "窗口内有效观测 <3 项或该窗口不在 ICU 住院期内；仅代表信息不足，不等同死亡或转出"},
    ]
    t = pd.DataFrame(rows)
    results["t8"] = t
    return t


# ---------------------------------------------------------------- T9 模型参数
def t9_parameters():
    z = np.load(os.path.join(DATA, "gmm_model.npz"))
    mu, cov, pi = z["mu"], z["cov"], z["pi"]
    rows = []
    for k in range(K):
        r = {"亚型": f"S{k + 1}", "先验权重 π": round(float(pi[k]), 3)}
        for j, v in enumerate(VAR_CN.values()):
            r[v + " μ"] = round(float(mu[k, j]), 2)
        for j, v in enumerate(VAR_CN.values()):
            r[v + " σ"] = round(float(np.sqrt(cov[k, j, j])), 2)
        rows.append(r)
    t = pd.DataFrame(rows)
    results["t9"] = t
    results["t9_full_cov"] = pd.DataFrame(
        np.round(cov[0], 2), index=list(VAR_CN.values()), columns=list(VAR_CN.values()))
    results["t9_full_cov"].insert(0, "S1 协方差", results["t9_full_cov"].index)
    return t


def main():
    for fn in [t1_baseline, t2_availability, t3_model_selection, t4_profiles,
               t5_distribution, t6_transitions, t7_outcomes, t8_sensitivity, t9_parameters]:
        fn()
        print("done", fn.__name__)

    # 额外：状态一致性（相邻日）
    cons = []
    for c in COH:
        for a, b in [(1, 2), (2, 3), (1, 3)]:
            p = df[(df.cohort == c) & df.day.isin([a, b])].pivot_table(
                index="pid", columns="day", values="state", aggfunc="first").dropna()
            p = p[p[a].isin(STATES) & p[b].isin(STATES)]
            if len(p):
                cons.append({"队列": COH_CN[c], "配对": f"D{a}-D{b}", "可配对例数": len(p),
                             "状态一致%": round((p[a] == p[b]).mean() * 100, 1)})
    results["t6b"] = pd.DataFrame(cons)

    # 导出 CSV
    names = {"t1": "T1_基线特征", "t2": "T2_指标可用性", "t3": "T3_模型选择",
             "t4": "T4_亚型画像", "t5": "T5_分类分布与置信度", "t6": "T6_状态转换矩阵",
             "t6b": "T6b_相邻日一致性", "t7": "T7_死亡率", "t7b": "T7b_比值比",
             "t7c": "T7c_死亡率检验", "t8": "T8_敏感性与质量控制", "t9": "T9_模型参数",
             "t9_full_cov": "T9b_S1协方差矩阵"}
    for k, v in results.items():
        v.to_csv(os.path.join(TAB, names.get(k, k) + ".csv"), index=False, encoding="utf-8-sig")
    json.dump({k: v.to_dict(orient="records") for k, v in results.items()},
              open(os.path.join(DATA, "tables.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=str)
    print("表格导出完成：", len(results), "张")


if __name__ == "__main__":
    main()