#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_fluid_exposure.py
构建“当日生理容量状态 → 次日液体暴露”配对数据集。

配对规则：
  D1 状态（0–24h） 配 D2 液体（24–48h）
  D2 状态（24–48h）配 D3 液体（48–72h）

各队列液体口径：
  本地   入量 = infusion volume01/02/03（报告的每日输液总量）
         平衡 = 入量 - 完整 24h 尿量（Urinevolume1/2/3），不含非尿途径丢失
  MIMIC  入量 = 重建的 recorded systemic input（按给药时长与 ICU 日窗重叠比例分摊）
         平衡 = input - total_output（扣除全部记录出量，含 RRT 主版净移除）
         来源：fluid_balance_20261107 对 1111 次 ICU 住院重新提取的逐日出入量表，D1/D2/D3 齐备
  eICU   入量 = 逐日 intaketotal（全部途径，ICU 层面出入量对账）
         平衡 = nettotal（数据库原始约定，透析记录见 dialysistotal）
"""
import os
import numpy as np
import pandas as pd

ROOT = os.environ.get("AP_RAW_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw"))
OUT = os.environ.get("AP_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(OUT, "data")


def num(s):
    return pd.to_numeric(s, errors="coerce")


# ---------------------------------------------------------------- 人口学
def demographics():
    loc = pd.read_excel(os.path.join(ROOT, "2012-2025本地ICU.xlsx"))
    serial = num(loc["Admited date"])
    loc_year = pd.to_datetime(serial, unit="D", origin="1899-12-30", errors="coerce").dt.year
    L = pd.DataFrame({
        "pid": ["L" + str(i + 1).zfill(5) for i in range(len(loc))],
        "cohort": "Local",
        "age": num(loc["Age"]),
        "sex": loc["Sex"].map({1: "Male", 0: "Female"}),
        "height": num(loc["Height"]),
        "weight": num(loc["Weight"]),
        "death": num(loc["Death"]),
        "year": loc_year,
    })

    mim = pd.read_excel(os.path.join(ROOT, "MIMIC数据库汇总最新26.2.24.xlsx"), sheet_name="汇总")
    M = pd.DataFrame({
        "pid": "M" + mim["stay_id"].astype(str),
        "cohort": "MIMIC",
        "age": num(mim["age"]),
        "sex": mim["gender"].map({"M": "Male", "F": "Female", "male": "Male", "female": "Female"}),
        "height": num(mim["height"]),
        "weight": num(mim["weight"]),
        "death": num(mim["is_hosp_dead"]),
        "year": np.nan,
    })

    demo = pd.concat([L, M], ignore_index=True)
    # 本地身高以米记录（源表 1.30–1.88），统一换算为厘米
    m_scale = demo["height"] < 3
    demo.loc[m_scale, "height"] = demo.loc[m_scale, "height"] * 100
    # 生理边界处理：体重 25–250 kg、身高 130–210 cm、年龄 14–110 岁
    demo["weight_raw"] = demo["weight"].copy()
    demo["weight"] = demo["weight"].where(demo["weight"].between(25, 250))
    demo["height"] = demo["height"].where(demo["height"].between(130, 210))
    demo["age"] = demo["age"].where(demo["age"].between(14, 110))
    return demo


# ---------------------------------------------------------------- 液体暴露
def fluid_local():
    loc = pd.read_excel(os.path.join(ROOT, "2012-2025本地ICU.xlsx"))
    pid = ["L" + str(i + 1).zfill(5) for i in range(len(loc))]
    rows = []
    for day, (ci, cu) in {1: ("infusion volume01", "Urinevolume1"),
                          2: ("infusion volume02", "Urinevolume2"),
                          3: ("infusion volume03", "Urinevolume3")}.items():
        intake = num(loc[ci])
        urine = num(loc[cu])
        intake = intake.where(intake.between(0, 30000))
        urine = urine.where(urine.between(0, 20000))
        rows.append(pd.DataFrame({
            "pid": pid, "expo_day": day,
            "intake_ml": intake,
            "urine_ml": urine,
            "balance_ml": intake - urine,
            "intake_source": "每日输液总量",
            "balance_source": "入量-24h尿量",
        }))
    return pd.concat(rows, ignore_index=True)


def fluid_mimic():
    """MIMIC-IV：使用重新提取的逐日记录性全身出入量（0–24/24–48/48–72h 三个半开窗口）。"""
    src = ("./"
           "fluid_balance_20261107/analysis/mimic_balance/controlled/"
           "MIMIC1111_daily_recorded_systemic_IO_balance_PRIVATE.csv.gz")
    m = pd.read_csv(src)
    m = m[m["variant"] == "recorded"].copy()          # 主口径：按事件时间归窗
    rows = []
    for day in (1, 2, 3):
        d = m[m["day"] == day].copy()
        intake = num(d["input_ml"]).where(d["input_observed"].astype(str).eq("True"))
        balance = num(d["computed_balance_ml"]).where(d["balance_observed"].astype(str).eq("True"))
        rows.append(pd.DataFrame({
            "pid": "M" + d["stay_id"].astype("Int64").astype(str),
            "expo_day": day,
            "intake_ml": intake,
            "urine_ml": num(d["canonical_urine_ml"]),
            "balance_ml": balance,
            "intake_source": "重建input_ml(记录全身输入,按给药时间分配)",
            "balance_source": "重建computed_balance(扣除全部记录出量,含RRT净移除)",
        }))
    return pd.concat(rows, ignore_index=True)


def fluid_eicu():
    files = [
        os.path.join(ROOT, "2026-10-21_22_10_13-EICU液体平衡数据.csv"),
        os.path.join(ROOT, "2026-10-21_22_11_24-EICU液体平衡数据.csv"),
        os.path.join(ROOT, "2026-10-21_22_12_17-EICU液体平衡数据.csv"),
    ]
    out = []
    for day, f in zip([1, 2, 3], files):
        d = pd.read_csv(f)
        d = d.rename(columns={"patientunitstayid": "uid"})
        intake = num(d["intaketotal"])
        # eICU 质控：0 视为未记录（ICU 内零入量不可能）；>12 L/24h 视为聚合导致的重复累计
        intake = intake.where(intake.gt(0) & intake.le(12000))
        net = num(d["nettotal"]).where(intake.notna())
        out.append(pd.DataFrame({
            "uid": num(d["uid"]),
            "expo_day": day,
            "intake_ml": intake,
            "urine_ml": np.nan,
            "balance_ml": net.where(net.between(-8000, 12000)),
            "dial_ml": num(d["dialysistotal"]),
            "intake_source": "intaketotal(全部途径)",
            "balance_source": "nettotal(原始约定)",
        }))
    f = pd.concat(out, ignore_index=True)
    f["pid"] = "E" + f["uid"].astype("Int64").astype(str)
    return f.drop(columns=["uid"])


# ---------------------------------------------------------------- 状态
def states():
    c = pd.read_csv(os.path.join(DATA, "patient_day_classified.csv.gz"))
    keep = c[["pid", "day", "state", "eligible", "n_obs", "maxp", "p_S1", "p_S2", "p_S3"]]
    wide_state = keep.pivot(index="pid", columns="day", values="state").add_prefix("state_D")
    wide_n = keep.pivot(index="pid", columns="day", values="n_obs").add_prefix("nobs_D")
    wide_elig = keep.pivot(index="pid", columns="day", values="eligible").add_prefix("elig_D")
    wide_p = keep.pivot(index="pid", columns="day", values="p_S3").add_prefix("pS3_D")
    for d in (1, 2, 3):
        wide_elig[f"elig_D{d}"] = wide_elig[f"elig_D{d}"].astype("boolean").astype(bool)
    return pd.concat([wide_state, wide_n, wide_elig, wide_p], axis=1).reset_index()


def main():
    demo = demographics()
    st = states()
    fl = pd.concat([fluid_local(), fluid_mimic()], ignore_index=True)  # eICU-CRD 已整体剔除
    # 生理边界：入量 0–40 L/24h，平衡 -20–30 L
    fl["intake_ml"] = fl["intake_ml"].where(fl["intake_ml"].between(0, 40000))
    fl["balance_ml"] = fl["balance_ml"].where(fl["balance_ml"].between(-20000, 30000))

    long = fl.merge(st, on="pid", how="left").merge(demo.drop(columns=["weight"]), on="pid", how="left")
    _prior = {1: None, 2: "state_D1", 3: "state_D2"}
    long["prior_state"] = [(_prior[d] and row[_prior[d]]) if _prior[d] else np.nan
                           for d, (_, row) in zip(long["expo_day"], long.iterrows())]
    _pel = {1: None, 2: "elig_D1", 3: "elig_D2"}
    long["prior_eligible"] = [(_pel[d] and row[_pel[d]]) if _pel[d] else False
                              for d, (_, row) in zip(long["expo_day"], long.iterrows())]
    long["intake_l"] = long["intake_ml"] / 1000
    long["balance_l"] = long["balance_ml"] / 1000
    long = long.sort_values(["cohort", "pid", "expo_day"]).reset_index(drop=True)
    long.to_csv(os.path.join(DATA, "fluid_exposure_long.csv.gz"), index=False, compression="gzip")

    # 患者层面宽表（供体重插补使用）：取两个暴露日的液体量
    wide = demo.merge(st, on="pid", how="left")
    for d in (1, 2, 3):
        sub = fl[fl["expo_day"] == d].set_index("pid")
        wide[f"intake{d}_ml"] = wide["pid"].map(sub["intake_ml"])
        wide[f"balance{d}_ml"] = wide["pid"].map(sub["balance_ml"])
    # 累计窗口：两天窗口要求两日均观测，三天窗口要求三日均观测
    for metric in ("intake", "balance"):
        w48 = wide[f"{metric}1_ml"] + wide[f"{metric}2_ml"]
        w48 = w48.where(wide[f"{metric}1_ml"].notna() & wide[f"{metric}2_ml"].notna())
        w72 = w48 + wide[f"{metric}3_ml"]
        w72 = w72.where(w48.notna() & wide[f"{metric}3_ml"].notna())
        wide[f"{metric}_cum48_ml"] = w48
        wide[f"{metric}_cum72_ml"] = w72
    # 前一日六项指标（供体重插补的生理项）
    raw = pd.read_csv(os.path.join(DATA, "patient_day_raw.csv.gz"))
    for ind in ["hr", "map", "hct", "bun", "urine", "lac"]:
        for d in (1, 2):
            sub = raw[raw["day"] == d].set_index("pid")[ind]
            wide[f"{ind}_D{d}"] = wide["pid"].map(sub)
    wide["log_bun_D1"] = np.log(wide["bun_D1"].where(wide["bun_D1"] > 0))
    wide["log_lac_D1"] = np.log(wide["lac_D1"].where(wide["lac_D1"] > 0))
    wide["log_urine_D1"] = np.log1p(wide["urine_D1"].where(wide["urine_D1"] >= 0))
    wide.to_csv(os.path.join(DATA, "fluid_patient_wide.csv.gz"), index=False, compression="gzip")

    print("患者层面宽表", wide.shape)
    print(wide.groupby("cohort").agg(n=("pid", "size"),
                                     weight_miss=("weight", lambda s: s.isna().sum()),
                                     height_miss=("height", lambda s: s.isna().sum()),
                                     death=("death", "sum")).to_string())
    tabs = []
    for (co, d), g in long.groupby(["cohort", "expo_day"]):
        tabs.append(dict(cohort=co, expo_day=d, n=len(g),
                         intake_n=g["intake_ml"].notna().sum(),
                         intake_med=g["intake_ml"].median(),
                         intake_p10=g["intake_ml"].quantile(.1),
                         intake_p90=g["intake_ml"].quantile(.9),
                         balance_n=g["balance_ml"].notna().sum(),
                         balance_med=g["balance_ml"].median(),
                         prior_classified=(g["prior_state"].isin(["S1", "S2", "S3"])).sum(),
                         dead_known=g["death"].notna().sum()))
    print(pd.DataFrame(tabs).to_string(index=False))


if __name__ == "__main__":
    main()