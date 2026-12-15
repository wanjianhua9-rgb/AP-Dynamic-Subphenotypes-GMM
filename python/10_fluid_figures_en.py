#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""10_fluid_figures_en.py — fluid exposure figures F13–F20 (English, Times New Roman, PDF + PNG)."""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

OUT = os.environ.get("AP_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA, TAB, FIG = os.path.join(OUT, "data"), os.path.join(OUT, "tables"), os.path.join(OUT, "figures")

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 120, "savefig.dpi": 330, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
COH_ZH = {"Local": "本地ICU", "MIMIC": "MIMIC-IV"}
COH_EN = {"Local": "Local ICU", "MIMIC": "MIMIC-IV"}
COH_COL = {"Local ICU": "#3D6E8F", "MIMIC-IV": "#7F9E76"}
COH2COL = {"本地ICU": "#3D6E8F", "MIMIC-IV": "#7F9E76"}
DAY_COL = {"D1": "#8A9A5B", "D2": "#2A6F8E", "D3": "#C1443C"}
COHORTS = ["Local", "MIMIC"]


def save(fig, stem):
    fig.savefig(os.path.join(FIG, stem + ".pdf"), facecolor="white")
    fig.savefig(os.path.join(FIG, stem + ".png"), facecolor="white")
    plt.close(fig)
    print("saved", stem)


long = pd.read_csv(os.path.join(DATA, "fluid_exposure_long.csv.gz"))
wide = pd.read_csv(os.path.join(DATA, "fluid_patient_wide.csv.gz"))
wmap = wide.set_index("pid")["weight"]
long["intake_kg"] = long["intake_ml"] / long["pid"].map(wmap)
long["balance_kg"] = long["balance_ml"] / long["pid"].map(wmap)
lin = pd.read_csv(os.path.join(TAB, "T14_液体暴露线性模型.csv"))
t11 = pd.read_csv(os.path.join(TAB, "T11_S3分组死亡率.csv"))
t12 = pd.read_csv(os.path.join(TAB, "T12_27种三日路径.csv"))
sens = pd.read_csv(os.path.join(TAB, "T17_敏感性分析.csv"))
curves = json.load(open(os.path.join(DATA, "rcs_curves.json"), encoding="utf-8"))
meta = json.load(open(os.path.join(DATA, "fluid_models_meta.json"), encoding="utf-8"))

# ------------------------------------------------------------------ F13
fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.6))
fig.subplots_adjust(hspace=.52, wspace=.28)
for r, (mlabel, men, kcol) in enumerate([("入量", "Intake", "intake_kg"), ("平衡", "Balance", "balance_kg")]):
    for c, co in enumerate(COHORTS):
        ax = axes[r, c]
        sub = long[long["cohort"] == co]
        data, cols = [], []
        for day in [1, 2, 3]:
            v = sub[sub["expo_day"] == day][kcol].dropna()
            v = v[(v >= v.quantile(.01)) & (v <= v.quantile(.99))]
            data.append(v.to_numpy()); cols.append(DAY_COL[f"D{day}"])
        bp = ax.boxplot(data, positions=[0, 1, 2], widths=.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", lw=1.2),
                        whiskerprops=dict(color="#666"), capprops=dict(color="#666"))
        for patch, col in zip(bp["boxes"], cols):
            patch.set_facecolor(col); patch.set_alpha(.9); patch.set_edgecolor("none")
        ax.set_xlim(-.6, 2.6)
        tick = [("D1\n0–24 h", data[0]), ("D2\n24–48 h", data[1]), ("D3\n48–72 h", data[2])]
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([f"{t}\nn={len(d)}" if len(d) else f"{t}\nno record" for t, d in tick], fontsize=8)
        ax.set_title(f"{COH_EN[co]}: {men.lower()}", fontsize=9.5)
        ax.set_ylabel(f"{men} (mL/kg per 24 h)", fontsize=8.6)
        ax.grid(axis="y", alpha=.25, linestyle=":")
fig.suptitle("Figure 13  Daily fluid exposure by cohort (normalised to admission body weight; box = IQR, whiskers = 1st–99th percentile)",
             fontsize=10.2, y=1.0)
save(fig, "F13_fluid_exposure_distribution")

# ------------------------------------------------------------------ F14
fig, ax = plt.subplots(figsize=(7.4, 4.4))
groups = ["S3→S3", "S3→非S3", "非S3→S3", "非S3→非S3"]
glabels = ["S3→S3", "S3→non-S3", "non-S3→S3", "non-S3→non-S3"]
x = np.arange(len(groups))
for i, (co_zh, co_en) in enumerate([("本地ICU", "Local ICU"), ("MIMIC-IV", "MIMIC-IV")]):
    g = t11[(t11["队列"] == co_zh) & (t11["分组"].isin(groups))].set_index("分组").reindex(groups)
    off = (i - .5) * 0.2
    ax.errorbar(x + off, g["死亡率"], yerr=[g["死亡率"] - g["CI下限"], g["CI上限"] - g["死亡率"]],
                fmt="o", ms=6, capsize=3, color=COH_COL[co_en], label=co_en, lw=1.2)
    for xi, n in enumerate(g["n"]):
        ax.text(xi + off, 2.2, f"{int(n)}", ha="center", va="bottom", fontsize=6.3, color=COH_COL[co_en])
ax.set_xticks(x)
ax.set_xticklabels([g.replace("→", "\n→") for g in glabels], fontsize=8.4)
ax.set_ylabel("In-hospital mortality (%, Wilson 95% CI)")
ax.set_ylim(0, 74)
ax.set_title("Figure 14  Mortality by D1 and D3 S3 status\n(D2 unrestricted, including unclassifiable; numbers below = n)",
             fontsize=9.6)
ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
ax.grid(axis="y", alpha=.25, linestyle=":")
save(fig, "F14_mortality_by_S3_group")

# ------------------------------------------------------------------ F15
labs = ["S1", "S2", "S3"]
cols = [(a, c) for a in labs for c in labs]
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharey=True)
vmax = np.nanpercentile(pd.to_numeric(t12["死亡率"], errors="coerce").dropna(), 95)
for ax, co_zh in zip(axes, ["本地ICU", "MIMIC-IV"]):
    g = t12[t12["队列"] == co_zh].set_index("路径")
    M = np.full((3, 9), np.nan); N = np.zeros((3, 9))
    for i, b in enumerate(labs):
        for j, (a, c) in enumerate(cols):
            p = f"{a}-{b}-{c}"
            if p in g.index:
                M[i, j] = pd.to_numeric(g.loc[p, "死亡率"], errors="coerce")
                N[i, j] = g.loc[p, "n"]
    im = ax.pcolormesh(np.arange(10) - .5, np.arange(4) - .5, M, cmap="YlOrRd", vmin=0, vmax=vmax,
                       edgecolors="white", linewidth=.6)
    for i in range(3):
        for j in range(9):
            v, n = M[i, j], N[i, j]
            if n == 0:
                ax.text(j, i, "–", ha="center", va="center", fontsize=8, color="#999")
            else:
                ax.text(j, i, f"{v:.0f}%\n{int(n)}", ha="center", va="center", fontsize=6.2,
                        color="white" if v > vmax * .55 else "#333")
    ax.set_xlim(-.5, 8.5); ax.set_ylim(2.5, -.5)
    ax.set_xticks(range(9)); ax.set_xticklabels([f"{a}→{c}" for a, c in cols], rotation=90, fontsize=6.6)
    ax.set_yticks(range(3)); ax.set_yticklabels(["D2=S1", "D2=S2", "D2=S3"], fontsize=7.5)
    ax.set_title(co_zh if co_zh == "MIMIC-IV" else "Local ICU", fontsize=9)
    ax.set_xlabel("D1→D3", fontsize=7.5)
cb = fig.colorbar(im, ax=axes, fraction=.018, pad=.012)
cb.set_label("In-hospital mortality (%)", fontsize=8)
fig.suptitle("Figure 15  Mortality across the 27 three-day state paths (cell = mortality / n; patients classifiable on all three days)",
             y=1.02, fontsize=10.2)
save(fig, "F15_path_heatmap")

# ------------------------------------------------------------------ F16
def forest(ax, tax, scale, title):
    g = lin[lin["scale"] == scale].copy()
    g["key"] = g["cohort"] + "|" + g["expo_day"] + g["metric_cn"]
    rows, ypos, y = [], [], 0
    for co in ["本地ICU", "MIMIC-IV"]:
        for d in ["D2", "D3"]:
            for m in ["入量", "平衡"]:
                lab = f"{d} " + ("intake" if m == "入量" else "balance")
                rows.append((co, lab, g[g["key"] == f"{co}|{d}{m}"])); ypos.append(y); y -= 1
        y -= .9
    for yi, (co, lab, r) in zip(ypos, rows):
        if len(r) and np.isfinite(r.iloc[0]["OR"]):
            r = r.iloc[0]
            ax.plot([r["lo"], r["hi"]], [yi, yi], color=COH2COL[co], lw=1.5)
            ax.plot(r["OR"], yi, "o", color=COH2COL[co], ms=5.5)
            tax.text(0, yi, f"{r['OR']:.2f} ({r['lo']:.2f}–{r['hi']:.2f})", fontsize=6.8, va="center")
            tax.text(.52, yi, f"q={r['q']:.3f}" if np.isfinite(r["q"]) else "q=–",
                     fontsize=6.8, va="center", color="#555")
            tax.text(.80, yi, f"{int(r['n'])}", fontsize=6.4, va="center", color="#777")
        else:
            ax.text(1.0, yi, " – ", ha="center", color="#999")
            tax.text(0, yi, "not estimable", fontsize=6.8, va="center", color="#999")
    ax.axvline(1, color="#666", lw=.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(.80, 1.85)
    ax.xaxis.set_major_locator(FixedLocator([.85, 1.0, 1.2, 1.5]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["0.85", "1.0", "1.2", "1.5"])
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[1] for r in rows], fontsize=7.2)
    prev = None
    for yi, (co, lab, r) in zip(ypos, rows):
        if co != prev:
            ax.annotate(COH_EN["Local"] if co == "本地ICU" else co, xy=(0, yi),
                        xycoords=("axes fraction", "data"),
                        xytext=(-.30, 14), textcoords="offset points", fontsize=7.6,
                        fontweight="bold", color=COH2COL[co], annotation_clip=False)
            prev = co
    ax.set_title(title, fontsize=9)
    ax.set_ylim(y + .3, 2.4)
    ax.grid(axis="x", alpha=.25, linestyle=":")
    tax.set_ylim(ax.get_ylim()); tax.axis("off")
    tax.text(0, 2.25, "OR (95% CI)", fontsize=7, fontweight="bold")
    tax.text(.52, 2.25, "q (BH)", fontsize=7, fontweight="bold")
    tax.text(.80, 2.25, "n", fontsize=7, fontweight="bold")


fig = plt.figure(figsize=(12.2, 4.8))
gs = fig.add_gridspec(1, 4, width_ratios=[2.5, 1.25, 2.5, 1.25], wspace=.05)
ax1 = fig.add_subplot(gs[0, 0]); tx1 = fig.add_subplot(gs[0, 1])
ax2 = fig.add_subplot(gs[0, 2]); tx2 = fig.add_subplot(gs[0, 3])
forest(ax1, tx1, "per10mlkg", "Per 10 mL/kg body weight")
forest(ax2, tx2, "per1L", "Per 1 L")
ax2.set_yticklabels([])
fig.suptitle("Figure 16  Adjusted odds ratios for in-hospital death (age, sex and previous-day state; cluster-robust SE)",
             y=1.0, fontsize=10.2)
fig.text(.5, .0, "q = Benjamini–Hochberg FDR across the 8 tests within each metric scale (2 cohorts × 2 exposure days × 2 metrics).",
         ha="center", fontsize=7, color="#555")
save(fig, "F16_fluid_forest")

# ------------------------------------------------------------------ F17
fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.6))
fig.subplots_adjust(hspace=.55, wspace=.26)
for r, metric in enumerate(["intake", "balance"]):
    for c, co in enumerate(COHORTS):
        ax = axes[r, c]
        for day, col in (("D2", DAY_COL["D2"]), ("D3", DAY_COL["D3"])):
            cc = [x for x in curves if x["cohort_en"] == co and x["metric"] == metric
                  and x["expo_day"] == day and x["strata"] == "整体"]
            if not cc:
                continue
            cc = cc[0]
            g = np.array(cc["grid"])
            ax.fill_between(g, np.exp(cc["lo"]), np.exp(cc["hi"]), color=col, alpha=.15, lw=0)
            ax.plot(g, np.exp(np.array(cc["logor"])), color=col, lw=1.7,
                    label=f"{day} fluid (with D{int(day[-1])-1} state)")
        ax.axhline(1, color="#666", lw=.8, ls="--")
        ax.set_yscale("log"); ax.set_ylim(.45, 4.2)
        ax.yaxis.set_major_locator(FixedLocator([.5, .7, 1, 1.5, 2, 3, 4]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels(["0.5", "0.7", "1", "1.5", "2", "3", "4"], fontsize=7)
        ax.set_xlabel("Fluid volume (per 10 mL/kg body weight)", fontsize=7.8)
        ax.set_title(f"{COH_EN[co]}: " + ("intake" if metric == "intake" else "balance"), fontsize=9)
        if c == 0:
            ax.set_ylabel("OR relative to the 10th percentile", fontsize=8)
        ax.grid(alpha=.25, linestyle=":")
axes[0, 0].legend(frameon=False, fontsize=6.8, loc="upper left")
fig.suptitle("Figure 17  Restricted cubic spline dose–response curves (three knots at the 10th, 50th and 90th percentiles; shaded = 95% CI)",
             y=1.0, fontsize=9.8)
save(fig, "F17_rcs_dose_response")

# ------------------------------------------------------------------ F18
fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.6))
fig.subplots_adjust(hspace=.55, wspace=.26)
for r, metric in enumerate(["intake", "balance"]):
    for c, co in enumerate(COHORTS):
        ax = axes[r, c]
        for sname, col, lab in [("S3", "#8C2D26", "Previous day S3"), ("非S3", "#4F6D7A", "Previous day non-S3")]:
            cc = [x for x in curves if x["cohort_en"] == co and x["metric"] == metric
                  and x["expo_day"] == "D2" and x["strata"] == sname]
            if not cc:
                continue
            cc = cc[0]
            ax.plot(cc["grid"], np.exp(np.array(cc["logor"])), color=col, lw=1.7, label=lab)
            ax.fill_between(cc["grid"], np.exp(cc["lo"]), np.exp(cc["hi"]), color=col, alpha=.10, lw=0)
        ax.axhline(1, color="#666", lw=.8, ls="--")
        ax.set_yscale("log"); ax.set_ylim(.4, 6)
        ax.yaxis.set_major_locator(FixedLocator([.5, .7, 1, 1.5, 2, 3, 5]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels(["0.5", "0.7", "1", "1.5", "2", "3", "5"], fontsize=7)
        ax.set_title(f"{COH_EN[co]}: " + ("intake" if metric == "intake" else "balance") + " (D2)", fontsize=9)
        ax.set_xlabel("Fluid volume (per 10 mL/kg body weight)", fontsize=7.8)
        if c == 0:
            ax.set_ylabel("OR relative to the 10th percentile", fontsize=8)
        ax.grid(alpha=.25, linestyle=":")
        if r == 0 and c == 0:
            ax.legend(frameon=False, fontsize=6.8, loc="upper left")
fig.suptitle("Figure 18  Interaction with volume state (dose–response curves stratified by previous-day state, D2 fluid)",
             y=1.0, fontsize=9.8)
save(fig, "F18_state_interaction")

# ------------------------------------------------------------------ F19
scen_col = {"主分析": "#333333", "实测体重": "#2A9D8F", "体重-10%": "#E9A03B", "体重+10%": "#C1443C"}
scen_en = {"主分析": "Primary (50 imputations)", "实测体重": "Observed weight",
           "体重-10%": "Weight −10%", "体重+10%": "Weight +10%"}
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), sharey=True)
labels = [f"{d} " + ("intake" if m == "入量" else "balance") for d in ["D2", "D3"] for m in ["入量", "平衡"]]
ypos = np.arange(len(labels))[::-1]
for ax, co in zip(axes, ["本地ICU", "MIMIC-IV"]):
    g = sens[(sens["cohort"] == co) & (sens["scenario"] != "共同支持域")]
    for yi, lab in zip(ypos, labels):
        d_, m_ = lab.split()
        m_zh = "入量" if m_ == "intake" else "平衡"
        main = lin[(lin["cohort"] == co) & (lin["expo_day"] == d_) & (lin["metric_cn"] == m_zh)
                   & (lin["scale"] == "per10mlkg")]
        if len(main) and np.isfinite(main.iloc[0]["OR"]):
            r = main.iloc[0]
            ax.plot([r["lo"], r["hi"]], [yi + .22, yi + .22], color=scen_col["主分析"], lw=1.3)
            ax.plot(r["OR"], yi + .22, "s", color=scen_col["主分析"], ms=5)
        for j, s in enumerate(["实测体重", "体重-10%", "体重+10%"]):
            rr = g[(g["scenario"] == s) & (g["expo_day"] == d_) & (g["metric_cn"] == m_zh)]
            if len(rr):
                ax.plot(rr.iloc[0]["OR"], yi + .04 - .16 * j, "o", color=scen_col[s], ms=4.2)
    ax.axvline(1, color="#666", lw=.8, ls="--")
    ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_xlabel("OR (per 10 mL/kg body weight)", fontsize=8)
    ax.set_title("Local ICU" if co == "本地ICU" else co, fontsize=9)
    ax.set_xlim(.85, 1.85)
    ax.grid(axis="x", alpha=.25, linestyle=":")
handles = [plt.Line2D([], [], marker="s", ls="", color=scen_col["主分析"], label=scen_en["主分析"])]
handles += [plt.Line2D([], [], marker="o", ls="", color=scen_col[s], label=scen_en[s])
            for s in ["实测体重", "体重-10%", "体重+10%"]]
fig.legend(handles=handles, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.06), fontsize=8)
fig.suptitle("Figure 19  Sensitivity to body-weight imputation and to ±10% weight shifts", y=1.0, fontsize=10)
save(fig, "F19_sensitivity")

# ------------------------------------------------------------------ F20
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
uv = meta["urine_masked"]
ax = axes[0]
bars = [("S3→S3", uv["s3_both"], "#8C2D26"), ("S3→non-S3", uv["s3_lost"], "#D08A4B"),
        ("non-S3→S3", uv["s3_gained"], "#5B8C5A")]
ax.bar([b[0] for b in bars], [b[1] for b in bars], color=[b[2] for b in bars], width=.6)
for i, b in enumerate(bars):
    ax.text(i, b[1] + 6, str(b[1]), ha="center", fontsize=8)
ax.set_ylabel("Number of patient-days")
ax.set_ylim(0, 320)
ax.set_title(f"D3 reclassification with urine masked\n(agreement {uv['state_agreement']*100:.1f}%, S3 kappa={uv['kappa_s3']:.2f})",
             fontsize=8.6)
ax.grid(axis="y", alpha=.25, linestyle=":")

ax = axes[1]
lc = pd.read_csv(os.path.join(DATA, "local_intake_change.csv.gz")).dropna(subset=["rel_change"])
ax.hist(np.clip(lc["rel_change"] * 100, -80, 250), bins=45, color="#3D6E8F", alpha=.75)
ax.axvline(0, color="#666", lw=.8, ls="--")
ax.axvline(meta["local_rel_change"]["median"] * 100, color="#C1443C", lw=1.2)
ax.set_xlabel("Change in intake from D1 to D2 (%)", fontsize=8)
ax.set_ylabel("Number of patients")
ax.set_title(f"Relative change in local intake (median {meta['local_rel_change']['median']*100:.1f}%, "
             f"n={meta['local_rel_change']['n']})", fontsize=8.6)
ax.grid(axis="y", alpha=.25, linestyle=":")
fig.suptitle("Figure 20  Contribution of urine output to the D3 state and relative change in local intake", y=1.03, fontsize=10)
save(fig, "F20_urine_masking")
print("done")