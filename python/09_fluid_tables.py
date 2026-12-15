#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_fluid_tables.py
分析人群分母、S3 分组、27 种三日状态路径、液体暴露可用性与尿量屏蔽重分类的结果表。
所有比例均报告 Wilson 95% 置信区间；不可分类与失去评估资格病例单独计数。
"""
import json
import os

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

OUT = os.environ.get("AP_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA, TAB = os.path.join(OUT, "data"), os.path.join(OUT, "tables")
CN = {"Local": "本地ICU", "MIMIC": "MIMIC-IV"}
ORDER = ["Local", "MIMIC"]



def _caliber(co, day, metric):
    """液体暴露口径标签（与主文方法学一一对应）。"""
    if co == "Local":
        return "每日输液总量" if metric == "intake_ml" else "入量−完整 24h 尿量（不含非尿丢失）"
    if co == "MIMIC":
        return ("recorded input_ml（记录的全身输入，按给药时间分配）" if metric == "intake_ml"
                else "input−total_output（扣除全部记录出量，含 RRT 净移除）")
    return "intaketotal（全部途径入量）" if metric == "intake_ml" else "nettotal（ICU 层面出入量对账）"


def wilson(k, n):
    if n == 0 or pd.isna(k):
        return (np.nan, np.nan)
    lo, hi = proportion_confint(int(k), int(n), method="wilson")
    return (lo * 100, hi * 100)


def main():
    cl = pd.read_csv(os.path.join(DATA, "patient_day_classified.csv.gz"))
    wide = pd.read_csv(os.path.join(DATA, "fluid_patient_wide.csv.gz"))
    long = pd.read_csv(os.path.join(DATA, "fluid_exposure_long.csv.gz"))
    meta = json.load(open(os.path.join(DATA, "fluid_models_meta.json"), encoding="utf-8"))

    # ------------------------------------------------ T10 分母
    rows = []
    for co in ORDER:
        sub = wide[wide["cohort"] == co]
        s1, s2, s3 = sub["state_D1"], sub["state_D2"], sub["state_D3"]
        cls3 = s1.isin(["S1", "S2", "S3"]) & s2.isin(["S1", "S2", "S3"]) & s3.isin(["S1", "S2", "S3"])
        d13 = s1.isin(["S1", "S2", "S3"]) & s3.isin(["S1", "S2", "S3"])
        exp2 = long[(long["cohort"] == co) & (long["expo_day"] == 2)]
        exp3 = long[(long["cohort"] == co) & (long["expo_day"] == 3)]
        an2 = exp2[exp2["prior_state"].isin(["S1", "S2", "S3"]) & exp2["intake_ml"].notna()]
        an3 = exp3[exp3["prior_state"].isin(["S1", "S2", "S3"]) & exp3["intake_ml"].notna()]
        rows.append(dict(队列=CN[co], 人口="全部患者", 患者数=len(sub), 死亡=int(sub["death"].sum()),
                         死亡比例=round(sub["death"].mean() * 100, 1),
                         三日均可分类=int(cls3.sum()), D1与D3可分类=int(d13.sum()),
                         D1不可分类U=int((s1 == "U").sum()), D2不可分类U=int((s2 == "U").sum()),
                         D3不可分类U=int((s3 == "U").sum()),
                         体重缺失=int(sub["weight"].isna().sum()),
                         D2暴露可分析=int(an2["pid"].nunique()),
                         D3暴露可分析=int(an3["pid"].nunique()),
                         备注=""))
    rows.append(dict(队列="合计", 人口="全部患者", 患者数=int(wide["death"].notna().sum()),
                     死亡=int(wide["death"].sum()),
                     死亡比例=round(wide["death"].mean() * 100, 1),
                     三日均可分类=int((wide["state_D1"].isin(["S1", "S2", "S3"]) &
                                  wide["state_D2"].isin(["S1", "S2", "S3"]) &
                                  wide["state_D3"].isin(["S1", "S2", "S3"])).sum()),
                     D1与D3可分类=int((wide["state_D1"].isin(["S1", "S2", "S3"]) &
                                  wide["state_D3"].isin(["S1", "S2", "S3"])).sum()),
                     D1不可分类U=int((wide["state_D1"] == "U").sum()),
                     D2不可分类U=int((wide["state_D2"] == "U").sum()),
                     D3不可分类U=int((wide["state_D3"] == "U").sum()),
                     体重缺失=int(wide["weight"].isna().sum()),
                     D2暴露可分析=int(long[(long["expo_day"] == 2) & long["prior_state"].isin(["S1", "S2", "S3"])
                                         & long["intake_ml"].notna()]["pid"].nunique()),
                     D3暴露可分析=int(long[(long["expo_day"] == 3) & long["prior_state"].isin(["S1", "S2", "S3"])
                                         & long["intake_ml"].notna()]["pid"].nunique()),
                     备注="MIMIC-IV 三日液体均由 1111 次 ICU 住院重新提取（0–24/24–48/48–72 h 半开窗）"))
    t10 = pd.DataFrame(rows)
    t10.to_csv(os.path.join(TAB, "T10_分析人群与分母.csv"), index=False, encoding="utf-8-sig")

    # ------------------------------------------------ T11 D1/D3 的 S3 分组
    rows = []
    for co in ORDER + ["合计"]:
        sub = wide if co == "合计" else wide[wide["cohort"] == co]
        s1, s3 = sub["state_D1"], sub["state_D3"]
        ok = s1.isin(["S1", "S2", "S3"]) & s3.isin(["S1", "S2", "S3"])
        d = sub[ok]
        s3a = (d["state_D1"] == "S3").astype(int)
        s3b = (d["state_D3"] == "S3").astype(int)
        for a, b, name in [(1, 1, "S3→S3"), (1, 0, "S3→非S3"), (0, 1, "非S3→S3"), (0, 0, "非S3→非S3")]:
            g = d[(s3a == a) & (s3b == b)]
            lo, hi = wilson(g["death"].sum(), len(g))
            rows.append(dict(队列=CN.get(co, co), 分组=name, n=len(g), 死亡=int(g["death"].sum()),
                             死亡率=round(g["death"].mean() * 100, 1) if len(g) else np.nan,
                             CI下限=round(lo, 1), CI上限=round(hi, 1),
                             占比=round(len(g) / len(d) * 100, 1) if len(d) else np.nan))
        rows.append(dict(队列=CN.get(co, co), 分组="小计（D1、D3 可分类）", n=len(d), 死亡=int(d["death"].sum()),
                         死亡率=round(d["death"].mean() * 100, 1), CI下限=np.nan, CI上限=np.nan,
                         占比=100.0))
    t11 = pd.DataFrame(rows)
    t11.to_csv(os.path.join(TAB, "T11_S3分组死亡率.csv"), index=False, encoding="utf-8-sig")

    # ------------------------------------------------ T12 27 种三日路径
    rows = []
    for co in ORDER + ["合计"]:
        sub = wide if co == "合计" else wide[wide["cohort"] == co]
        ok = (sub["state_D1"].isin(["S1", "S2", "S3"]) & sub["state_D2"].isin(["S1", "S2", "S3"])
              & sub["state_D3"].isin(["S1", "S2", "S3"]))
        d = sub[ok].copy()
        d["path"] = d["state_D1"] + "-" + d["state_D2"] + "-" + d["state_D3"]
        for p in [f"{a}-{b}-{c}" for a in ["S1", "S2", "S3"] for b in ["S1", "S2", "S3"] for c in ["S1", "S2", "S3"]]:
            g = d[d["path"] == p]
            lo, hi = wilson(g["death"].sum(), len(g))
            rows.append(dict(队列=CN.get(co, co), 路径=p, n=len(g), 死亡=int(g["death"].sum()),
                             死亡率=round(g["death"].mean() * 100, 1) if len(g) else np.nan,
                             CI下限=round(lo, 1) if len(g) else np.nan,
                             CI上限=round(hi, 1) if len(g) else np.nan,
                             小样本=bool(len(g) < 20)))
    t12 = pd.DataFrame(rows)
    t12.to_csv(os.path.join(TAB, "T12_27种三日路径.csv"), index=False, encoding="utf-8-sig")

    # ------------------------------------------------ T13 液体暴露可用性与分布
    rows = []
    for co in ORDER:
        sub = long[long["cohort"] == co]
        w = wide.set_index("pid")["weight"]
        for day in (1, 2, 3):
            g = sub[sub["expo_day"] == day]
            for metric, label in (("intake_ml", "入量"), ("balance_ml", "平衡")):
                v = g[metric]
                per_kg = v / g["pid"].map(w)
                rows.append(dict(队列=CN[co], 时间窗=f"D{day}（{24*(day-1)}–{24*day}h）", 指标=label,
                                 n=g[metric].notna().sum(), 缺失=int(g[metric].isna().sum()),
                                 缺失率=round(g[metric].isna().mean() * 100, 1),
                                 中位ml=round(v.median(), 0) if v.notna().any() else np.nan,
                                 p10=round(v.quantile(.1), 0) if v.notna().any() else np.nan,
                                 p90=round(v.quantile(.9), 0) if v.notna().any() else np.nan,
                                 中位ml每kg=round(per_kg.median(), 1) if per_kg.notna().any() else np.nan,
                                 口径=_caliber(co, day, metric)))
    t13 = pd.DataFrame(rows)
    t13.to_csv(os.path.join(TAB, "T13_液体暴露可用性与分布.csv"), index=False, encoding="utf-8-sig")

    # ------------------------------------------------ T19 尿量屏蔽与本地相对变化
    uv = meta["urine_masked"]
    rel = meta["local_rel_change"]
    lc = pd.read_csv(os.path.join(DATA, "local_intake_change.csv.gz"))
    lc["tert"] = pd.qcut(lc["rel_change"], 3, labels=["下降", "稳定", "上升"])
    rows = [dict(模块="尿量屏蔽的 D3 重分类", 项目="可比较患者-日", 数值=uv["n_pair"], 说明="屏蔽尿量后仍≥3 项观测"),
            dict(模块="尿量屏蔽的 D3 重分类", 项目="状态完全一致率(%)", 数值=round(uv["state_agreement"] * 100, 1),
                 说明="5 项指标重分类 vs 原 6 项分类"),
            dict(模块="尿量屏蔽的 D3 重分类", 项目="S3 一致 kappa", 数值=round(uv["kappa_s3"], 3),
                 说明="仅 S3 vs 非 S3 二分"),
            dict(模块="尿量屏蔽的 D3 重分类", 项目="S3→S3", 数值=uv["s3_both"], 说明="原 S3 被判为 S3"),
            dict(模块="尿量屏蔽的 D3 重分类", 项目="S3→非S3", 数值=uv["s3_lost"], 说明="原 S3 失去 S3 判定"),
            dict(模块="尿量屏蔽的 D3 重分类", 项目="非S3→S3", 数值=uv["s3_gained"], 说明="新增 S3"),
            dict(模块="尿量屏蔽的 D3 重分类", 项目="重分类后 U", 数值=uv["new_U"], 说明="5 项中不足 3 项")]

    g = lc.dropna(subset=["rel_change"])
    rows.append(dict(模块="本地入量相对变化", 项目="可计算例数", 数值=len(g), 说明="(D2-D1)/D1"))
    rows.append(dict(模块="本地入量相对变化", 项目="中位相对变化", 数值=round(rel["median"] * 100, 1), 说明="%"))
    rows.append(dict(模块="本地入量相对变化", 项目="P25/P75", 数值=f"{rel['p25']*100:.1f} / {rel['p75']*100:.1f}", 说明="%"))
    for t in ["下降", "稳定", "上升"]:
        gg = lc[lc["tert"] == t]
        lo, hi = wilson(gg["death"].sum(), len(gg))
        rows.append(dict(模块="本地入量相对变化", 项目=f"{t}三分位死亡率(%)",
                         数值=f"{gg['death'].mean()*100:.1f} ({lo:.1f}–{hi:.1f})",
                         说明=f"n={len(gg)}，死亡 {int(gg['death'].sum())}"))
    t19 = pd.DataFrame(rows)
    t19.to_csv(os.path.join(TAB, "T19_尿量屏蔽与相对变化.csv"), index=False, encoding="utf-8-sig")

    print(t10.to_string(index=False))
    print("\n", t11.head(9).to_string(index=False))
    print("\n", t13.to_string(index=False))
    print("\n", t19.to_string(index=False))


if __name__ == "__main__":
    main()