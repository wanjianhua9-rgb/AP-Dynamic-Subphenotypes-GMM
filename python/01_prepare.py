#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_prepare.py
三个数据库（本地ICU 2012-2025、MIMIC-IV、eICU-CRD）统一患者-日数据集构建。
D1=0-24h, D2=24-48h, D3=48-72h（左闭右开），以 ICU 入科时刻为起点。
六项核心指标：心率、平均动脉压(MAP)、血细胞比容(HCT)、尿素、尿量、乳酸。
"""
import os, glob
import numpy as np
import pandas as pd

ROOT = os.environ.get("AP_RAW_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw"))
OUT = os.environ.get("AP_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(OUT, "data")
os.makedirs(DATA, exist_ok=True)

def num(s):
    return pd.to_numeric(s, errors="coerce")

def clamp(s, lo, hi):
    s = num(s)
    return s.where((s >= lo) & (s <= hi))

# ---------------------------------------------------------------- 本地队列
def build_local():
    df = pd.read_excel(os.path.join(ROOT, "2012-2025本地ICU.xlsx"))
    base = pd.DataFrame({
        "pid": ["L" + str(i + 1).zfill(5) for i in range(len(df))],
        "age": num(df["Age"]),
        "sex": df["Sex"].map({1: "Male", 0: "Female"}),
        "death": num(df["Death"]),
        "los_icu_day": num(df["ICUdays"]),
        "los_hosp_day": num(df["Totalhospitalstay"]),
        "apache": num(df["APACHEII1"]),
        "sofa": num(df["SOFA01"]),
        "charlson": np.nan,
        "year": np.nan,
    })
    mapping = {
        1: dict(hr="pulse01", map="MeanArterialPressure01", hct="HCT01", bun="BUN01", urine="Urinevolume1", lac="Lac"),
        2: dict(hr="pulse02", map="meanarterialpressure02", hct="HCT02", bun="BUN02", urine="Urinevolume2", lac="Lac1"),
        3: dict(hr="pulse03", map="MeanArterialPressure03", hct="HCT03", bun="BUN03", urine="Urinevolume3", lac="Lac3"),
    }
    rows = []
    for day, mp in mapping.items():
        d = base.copy()
        d["day"] = day
        d["hr"] = num(df[mp["hr"]])
        d["map"] = num(df[mp["map"]])
        d["hct"] = num(df[mp["hct"]])
        d["bun"] = num(df[mp["bun"]])
        d["urine"] = num(df[mp["urine"]])
        d["lac"] = num(df[mp["lac"]])
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    out["cohort"] = "Local"
    return out

# ---------------------------------------------------------------- MIMIC-IV
def build_mimic():
    df = pd.read_excel(os.path.join(ROOT, "MIMIC数据库汇总最新26.2.24.xlsx"), sheet_name="汇总")
    base = pd.DataFrame({
        "pid": "M" + df["stay_id"].astype(str),
        "age": num(df["age"]),
        "sex": df["gender"].map({"M": "Male", "F": "Female", "male": "Male", "female": "Female"}),
        "death": num(df["is_hosp_dead"]),
        "los_icu_day": num(df["icu_day"]),
        "los_hosp_day": num(df["hosp_day"]),
        "apache": num(df["apsiii"]),
        "sofa": num(df["sofa"]),
        "charlson": num(df["charlson"]) if "charlson" in df.columns else np.nan,
        "year": np.nan,
    })
    mapping = {
        1: dict(hr="HR01", sbp="CBP01", hct="HCT01...27", bun="BUN01", urine="尿量01", lac="Lac01"),
        2: dict(hr="HR02", sbp="CBP02", hct="HCT02...72", bun="BUN02...91", urine="尿量02", lac="Lac02"),
        3: dict(hr="HR03", sbp="CBP03", hct="HCT03...102", bun="BUN03...121", urine="尿量03", lac="Lac03"),
    }
    # 源表 "SBP" 列均值 73.5 mmHg、与 CBP01 相关 0.486，实为舒张压（DBP）；
    # CBP01—CBP07 为逐日均收缩压。按 MAP = DBP + (SBP - DBP)/3 = (SBP + 2*DBP)/3 计算。
    dbp = num(df["SBP"])
    rows = []
    for day, mp in mapping.items():
        d = base.copy()
        d["day"] = day
        d["hr"] = num(df[mp["hr"]])
        sbp = num(df[mp["sbp"]])
        d["map"] = pd.Series(np.where((sbp > dbp) & (dbp > 0) & sbp.notna() & dbp.notna(),
                                      (sbp + 2 * dbp) / 3, np.nan), index=df.index)
        d["hct"] = num(df[mp["hct"]])
        d["bun"] = num(df[mp["bun"]])
        d["urine"] = num(df[mp["urine"]])
        d["lac"] = num(df[mp["lac"]])
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    out["cohort"] = "MIMIC"
    return out

# ---------------------------------------------------------------- eICU-CRD
def build_eicu():
    df = pd.read_excel(os.path.join(ROOT, "EICU数据库4.19.xlsx"))
    base = pd.DataFrame({
        "pid": "E" + df["patientunitstayid"].astype(str),
        "age": num(df["age"]),
        "sex": df["gender"].map({1: "Male", 0: "Female", "Male": "Male", "Female": "Female"}),
        "death": num(df["is_hosp_dead"]),
        "los_icu_day": num(df["unitlosday"]),
        "los_hosp_day": num(df["hosp_day"]),
        "apache": num(df["apache_score"]),
        "sofa": np.nan,
        "charlson": np.nan,
        "year": np.nan,
    })
    base["_uid"] = df["patientunitstayid"].astype(int)
    mapping = {
        1: dict(hr="HR1", map="mean pressure1", hct="HCT01", bun="BUN01", lac="Lac01"),
        2: dict(hr="HR2", map="mean pressure2", hct="HCT02", bun="BUN02", lac="Lac02"),
        3: dict(hr="HR3", map="mean pressure3", hct="HCT03", bun="BUN03", lac="Lac03"),
    }
    rows = []
    for day, mp in mapping.items():
        d = base.copy()
        d["day"] = day
        d["hr"] = num(df[mp["hr"]])
        d["map"] = num(df[mp["map"]])
        d["hct"] = num(df[mp["hct"]])
        d["bun"] = num(df[mp["bun"]])
        d["urine"] = np.nan
        d["lac"] = num(df[mp["lac"]])
        rows.append(d)

    # 尿量为单独导出的 D1/D2/D3 三个文件（第4个文件与第3个完全重复）
    files = sorted(glob.glob(os.path.join(ROOT, "2026-10-19_16_4*-EICU尿液指标数据.csv")))
    urine_by_day = {}
    for day, f in zip([1, 2, 3], files[:3]):
        u = pd.read_csv(f)
        u = u.rename(columns={"patientunitstayid": "_uid", "urineoutput": "urine"})
        u["_uid"] = pd.to_numeric(u["_uid"], errors="coerce")
        urine_by_day[day] = u[["_uid", "urine"]].drop_duplicates("_uid")

    out = []
    for d in rows:
        d = d.merge(urine_by_day[d["day"].iloc[0]], on="_uid", how="left", suffixes=("", "_u"))
        d["urine"] = num(d["urine_u"]) if "urine_u" in d.columns else d["urine"]
        out.append(d.drop(columns=[c for c in ["urine_u"] if c in d.columns]))
    out = pd.concat(out, ignore_index=True).drop(columns=["_uid"])
    out["cohort"] = "eICU"
    return out

def main():
    df = pd.concat([build_local(), build_mimic()], ignore_index=True)  # eICU-CRD 已按要求整体剔除

    # 生理边界清洗（超界视为缺失，不插补）
    bounds = {"hr": (20, 250), "map": (25, 180), "hct": (5, 70),
              "bun": (0.3, 80), "urine": (0, 15000), "lac": (0.1, 40)}
    qc_rows = []
    for k, (lo, hi) in bounds.items():
        raw = df[k].copy()
        df[k] = clamp(raw, lo, hi)
        qc_rows.append({"variable": k, "lower": lo, "upper": hi,
                        "n_before": int(raw.notna().sum()),
                        "n_out_of_range": int((raw.notna() & df[k].isna()).sum()),
                        "n_after": int(df[k].notna().sum())})
    pd.DataFrame(qc_rows).to_csv(os.path.join(DATA, "qc_out_of_range.csv"), index=False, encoding="utf-8-sig")

    # 窗口是否落在 ICU 住院期内（窗起点 < 出科时间）
    df["in_icu_window"] = np.where(df["los_icu_day"].notna(),
                                   df["los_icu_day"] * 24 > (df["day"] - 1) * 24, True)

    df["n_obs"] = df[["hr", "map", "hct", "bun", "urine", "lac"]].notna().sum(axis=1)
    df.to_csv(os.path.join(DATA, "patient_day_raw.csv.gz"), index=False, encoding="utf-8-sig")

    # 概览
    print("行数:", df.shape)
    print(df.groupby(["cohort", "day"]).agg(n=("pid", "size"), n_icu=("in_icu_window", "sum"),
                                            hr=("hr", "count"), map=("map", "count"),
                                            hct=("hct", "count"), bun=("bun", "count"),
                                            urine=("urine", "count"), lac=("lac", "count")).to_string())
    print("\n每队列患者数:", df.groupby("cohort").pid.nunique().to_dict())
    print("院内死亡:", df.groupby("cohort").death.mean().round(4).to_dict())

if __name__ == "__main__":
    main()