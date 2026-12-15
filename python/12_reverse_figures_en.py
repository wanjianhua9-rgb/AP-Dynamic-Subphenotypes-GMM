#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""12_reverse_figures_en.py — reverse pairing (fluid → next-day state) figures F21, F22 (English, TNR, PDF + PNG)."""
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
COH_COL = {"本地ICU": "#3D6E8F", "MIMIC-IV": "#7F9E76"}
TR_COL = {"D1 液体→D2 状态": "#8A9A5B", "D2 液体→D3 状态": "#C1443C"}
TR_LAB = {"D1 液体→D2 状态": "D1 fluid → D2 state", "D2 液体→D3 状态": "D2 fluid → D3 state"}
TR_ORDER = ["D1 液体→D2 状态", "D2 液体→D3 状态"]


def save(fig, stem):
    fig.savefig(os.path.join(FIG, stem + ".pdf"), facecolor="white")
    fig.savefig(os.path.join(FIG, stem + ".png"), facecolor="white")
    plt.close(fig)
    print("saved", stem)


lin = pd.read_csv(os.path.join(TAB, "T21_液体到次日S3模型.csv"))
rc = pd.read_csv(os.path.join(TAB, "T22_液体到次日S3样条.csv"))
curves = json.load(open(os.path.join(DATA, "rcs_curves_reverse.json"), encoding="utf-8"))

# ------------------------------------------------------------------ F21 forest
fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=True)
fig.subplots_adjust(left=.155, right=.945, wspace=.72, top=.86, bottom=.14)
for k, (scale, title) in enumerate((("per10mlkg", "Per 10 mL/kg body weight"), ("per1L", "Per 1 L"))):
    ax = axes[k]
    rows = lin[lin["scale"] == scale]
    ys, labels, groups = [], [], []
    y = 0
    for co in ["本地ICU", "MIMIC-IV"]:
        y0 = y
        for tr in TR_ORDER:
            for metric, men in (("intake", "intake"), ("balance", "balance")):
                r = rows[(rows["cohort"] == co) & (rows["transition"] == tr) & (rows["metric"] == metric)]
                if not len(r):
                    continue
                r = r.iloc[0]
                ys.append(y)
                if np.isfinite(r["OR"]):
                    ax.plot([r["lo"], r["hi"]], [y, y], color=COH_COL[co], lw=1.3, solid_capstyle="butt")
                    ax.plot(r["OR"], y, "o", ms=5.2, color=COH_COL[co])
                    txt = f"{r['OR']:.2f} ({r['lo']:.2f}–{r['hi']:.2f})"
                    q = "–" if pd.isna(r["q"]) else f"{r['q']:.2g}"
                else:
                    txt, q = "not estimable", "–"
                ax.annotate(f"{txt}   q={q}   n={int(r['n'])}/{int(r['n_S3'])}",
                            xy=(1.05, y), xycoords=("axes fraction", "data"),
                            fontsize=6.4, va="center", color="#333", annotation_clip=False)
                labels.append(("D1→D2 " if "D1" in tr else "D2→D3 ") + men)
                y += 1
        groups.append(((y0 + y - 1) / 2, co))
        y += .9
    ax.axvline(1.0, color="#555", ls="--", lw=.9)
    ax.set_xscale("log")
    ax.set_xlim(0.62, 2.1)
    ax.set_xticks([0.7, 0.85, 1.0, 1.25, 1.6, 2.0])
    ax.set_xticklabels(["0.7", "0.85", "1.0", "1.25", "1.6", "2.0"])
    ax.set_ylim(-1, y - .4)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("Odds ratio for being in S3 on the next day (log scale)")
    ax.grid(axis="x", alpha=.22, linestyle=":")
    if k == 0:
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=7.6)
        for yy, co in groups:
            ax.text(-.52, yy, "Local ICU" if co == "本地ICU" else co, transform=ax.get_yaxis_transform(),
                    fontsize=8.4, color=COH_COL[co], va="center", ha="left", weight="bold")
    else:
        ax.tick_params(labelleft=False)
fig.suptitle("Figure 21  Previous-day fluid exposure and next-day state S3 (age, sex and same-day state adjusted; cluster-robust SE)",
             y=.97, fontsize=9.8)
save(fig, "F21_fluid_to_next_state_forest")

# ------------------------------------------------------------------ F22 spline
fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.6), sharex="row")
fig.subplots_adjust(hspace=.42, wspace=.26, bottom=.16, top=.88)
for r, (metric, men) in enumerate((("intake", "Intake"), ("balance", "Balance"))):
    for c, co in enumerate(["Local", "MIMIC"]):
        ax = axes[r, c]
        for tr in TR_ORDER:
            cs = [x for x in curves if x["cohort_en"] == co and x["transition"] == tr and x["metric"] == metric]
            if not cs:
                continue
            cs = cs[0]
            g = np.array(cs["grid"])
            ax.fill_between(g, np.exp(cs["lo"]), np.exp(cs["hi"]),
                            color=TR_COL[tr], alpha=.13, lw=0)
            ax.plot(g, np.exp(cs["logor"]), color=TR_COL[tr], lw=1.6, label=TR_LAB[tr])
        ax.axhline(1.0, color="#555", ls="--", lw=.9)
        ax.set_yscale("log")
        ax.set_ylim(.5, 3.0)
        ax.yaxis.set_major_locator(FixedLocator([.5, .7, 1.0, 1.5, 2.0, 3.0]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels(["0.5", "0.7", "1.0", "1.5", "2.0", "3.0"])
        ax.set_title(f"{COH_EN[co]}: {men.lower()}", fontsize=9.2)
        ax.grid(alpha=.22, linestyle=":")
        if r == 1:
            ax.set_xlabel("Previous-day fluid volume (per 10 mL/kg body weight)")
        if c == 0:
            ax.set_ylabel("Odds ratio for S3 on the next day")
        if r == 0 and c == 0:
            ax.legend(frameon=False, fontsize=7.6, loc="upper left")
fig.text(.5, .045, "Knots at the mean 10th, 50th and 90th percentiles across imputations; shaded = 95% CI; "
                   "the vertical axis is logarithmic; a flat curve indicates no dose–response signal.",
         ha="center", fontsize=7.4, color="#444")
fig.suptitle("Figure 22  Dose–response of previous-day fluid volume with the probability of next-day S3 (relative to the 10th percentile)",
             y=.965, fontsize=9.6)
save(fig, "F22_fluid_to_next_state_spline")