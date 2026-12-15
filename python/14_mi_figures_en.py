#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""14_mi_figures_en.py — missingness / MI sensitivity figures, English labels, Times New Roman, PDF + PNG."""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = os.environ.get("AP_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB, FIG = os.path.join(OUT, "tables"), os.path.join(OUT, "figures")

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 120, "savefig.dpi": 330, "savefig.bbox": "tight",
    "axes.grid": False, "grid.alpha": .25, "grid.linestyle": ":",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
COH_EN = {"Local": "Local ICU", "MIMIC": "MIMIC-IV"}
COH_COL = {"Local ICU": "#3D6E8F", "MIMIC-IV": "#7F9E76"}
VAR_EN = {"hr": "Heart rate", "map": "MAP", "hct": "Hematocrit",
          "bun": "Urea", "urine": "Urine output", "lac": "Lactate"}
VARS = ["hr", "map", "hct", "bun", "urine", "lac"]


def save(fig, stem):
    fig.savefig(os.path.join(FIG, stem + ".pdf"))
    fig.savefig(os.path.join(FIG, stem + ".png"))
    plt.close(fig)
    print("  ->", stem)


# ---------------------------------------------------------------- F23
def fig23():
    t23 = pd.read_csv(os.path.join(TAB, "T23_缺失比例.csv"), encoding="utf-8-sig")
    t25 = pd.read_csv(os.path.join(TAB, "T25_缺失模式.csv"), encoding="utf-8-sig")
    cols = [(c, d) for c in ["本地ICU", "MIMIC-IV"] for d in ["D1", "D2", "D3"]]
    COH2EN = {"本地ICU": "Local ICU", "MIMIC-IV": "MIMIC-IV"}
    M = np.full((6, 6), np.nan)
    for i, v in enumerate(VARS):
        for j, (c, d) in enumerate(cols):
            r = t23[(t23["cohort"] == c) & (t23["day"] == d) & (t23["variable_en"] == v)]
            M[i, j] = float(r["missing_pct"].iloc[0])

    fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.3), gridspec_kw={"width_ratios": [1.05, 1]})
    im = ax[0].imshow(M, cmap="OrRd", vmin=0, vmax=60, aspect="auto")
    ax[0].set_xticks(range(6))
    ax[0].set_xticklabels([f"{COH2EN[c].split()[0]}\n{d}" for c, d in cols], fontsize=8.5)
    ax[0].set_yticks(range(6))
    ax[0].set_yticklabels([VAR_EN[v] for v in VARS], fontsize=9)
    for i in range(6):
        for j in range(6):
            ax[0].text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8.5,
                       color="white" if M[i, j] > 32 else "#333333")
    ax[0].axvline(2.5, color="#888888", lw=0.9, ls="--")
    ax[0].set_title("a  Missing values per indicator-day (%)")
    cb = fig.colorbar(im, ax=ax[0], fraction=0.035, pad=0.02)
    cb.set_label("Missing (%)", fontsize=9)

    # n_obs 分布
    bottom = np.zeros(6)
    colors = ["#B7BCC0", "#CBD3D9", "#DDE3E7", "#E9C46A", "#E9A03B", "#7F9E76", "#2A9D8F"]
    for k in range(7):
        vals = []
        for c, d in cols:
            r = t25[(t25["cohort"] == c) & (t25["day"] == d)].iloc[0]
            vals.append(100 * r[f"n_obs_{k}"] / r["n"])
        ax[1].bar(range(6), vals, bottom=bottom, color=colors[k], width=.68,
                  label=f"{k} observed", edgecolor="white", linewidth=.5)
        bottom += np.array(vals)
    for j, (c, d) in enumerate(cols):
        r = t25[(t25["cohort"] == c) & (t25["day"] == d)].iloc[0]
        ax[1].text(j, 101.5, f"{r['eligible_pct']:.0f}%", ha="center", fontsize=8, color="#1F3B63")
    ax[1].set_xticks(range(6))
    ax[1].set_xticklabels([f"{COH2EN[c].split()[0]}\n{d}" for c, d in cols], fontsize=8.5)
    ax[1].set_ylabel("Patient-days (%)")
    ax[1].set_ylim(0, 108)
    ax[1].set_title("b  Number of observed indicators per patient-day\n"
                    "(figures above bars: classifiable patient-days, %)", fontsize=10)
    ax[1].legend(ncol=4, fontsize=7.4, frameon=False, loc="lower center",
                 bbox_to_anchor=(.5, -.30))
    fig.tight_layout()
    save(fig, "F23_missingness")


# ---------------------------------------------------------------- F24
def fig24():
    t26 = pd.read_csv(os.path.join(TAB, "T26_算法一致性ARI.csv"), encoding="utf-8-sig")
    labels = [("K 均值（K=3）", "K-means (K=3)"),
              ("Ward 层次聚类（K=3）", "Ward (K=3)"),
              ("K 均值变量子集：去尿量", "K-means, urine dropped"),
              ("K 均值变量子集：去乳酸", "K-means, lactate dropped"),
              ("多重插补（50 套共识）", "MI (50 datasets, consensus)"),
              ("结局盲法单次插补", "Outcome-blind imputation"),
              ("末次观测结转 LOCF", "LOCF")]
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    y = np.arange(len(labels))[::-1]
    for co, off, mk in (("本地ICU", .18, "o"), ("MIMIC-IV", -.18, "s")):
        vals = []
        for key, _ in labels:
            r = t26[(t26["cohort"] == co) & (t26["algo_b"] == key)]
            vals.append(float(r["ARI"].iloc[0]) if len(r) else np.nan)
        ccol = COH_COL["Local ICU"] if co == "本地ICU" else COH_COL["MIMIC-IV"]
        ax.scatter(vals, y + off, s=52, marker=mk, color=ccol,
                   label=("Local ICU" if co == "本地ICU" else co), zorder=3)
        for yi, v in zip(y, vals):
            if np.isfinite(v):
                ax.annotate(f"{v:.2f}", (v, yi + off), xytext=(5, 0), textcoords="offset points",
                            fontsize=7.4, va="center", color=ccol)
    ax.set_yticks(y)
    ax.set_yticklabels([n for _, n in labels], fontsize=9)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Adjusted Rand index vs. main marginal-likelihood GMM")
    ax.axvline(1.0, color="#999999", lw=.8, ls=":")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("Agreement between labelings (permutation-invariant ARI)", pad=10)
    fig.text(0.02, -0.02,
             "Lower ARI indicates that labels depend on algorithm and missing-data handling rather than\n"
             "on a single biological partition.", fontsize=7.8, color="#555555")
    fig.tight_layout()
    save(fig, "F24_ari_agreement")


# ---------------------------------------------------------------- F25
def fig25():
    t28 = pd.read_csv(os.path.join(TAB, "T28_插补后液体模型.csv"), encoding="utf-8-sig")
    t14 = pd.read_csv(os.path.join(TAB, "T14_液体暴露线性模型.csv"), encoding="utf-8-sig")
    t28 = t28[t28["scale"] == "per10mlkg"]
    t14 = t14[t14["scale"] == "per10mlkg"] if "scale" in t14.columns else t14
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), sharey=True)
    for ax, metric, title in zip(axes, ("intake", "balance"),
                                 ("a  Intake", "b  Fluid balance")):
        rows = []
        for co in ("Local", "MIMIC"):
            for day in ("D2", "D3"):
                rows.append((co, day))
        ys = np.arange(len(rows))[::-1]
        for i, (co, day) in enumerate(rows):
            r = t28[(t28["cohort_en"] == co) & (t28["expo_day"] == day) & (t28["metric"] == metric)]
            m = t14[(t14["cohort_en"] == co) & (t14["expo_day"] == day) & (t14["metric"] == metric)]
            if len(r):
                r = r.iloc[0]
                ax.plot([r["lo"], r["hi"]], [ys[i]] * 2, color=COH_COL[COH_EN[co]], lw=1.8)
                ax.plot(r["OR"], ys[i], "o", color=COH_COL[COH_EN[co]], ms=6.5, zorder=3)
            if len(m):
                m = m.iloc[0]
                ax.plot(m["OR"], ys[i] + .22, "|", color="#555555", ms=11, mew=1.8, zorder=3)
        sm = t28[t28["metric"] == metric]
        sm2 = t14[t14["metric"] == metric]
        lo = min(sm["lo"].min(), sm2["lo"].min() if "lo" in sm2 else sm["lo"].min(), 0.99)
        hi = max(sm["hi"].max(), sm2["hi"].max() if "hi" in sm2 else sm["hi"].max(), 1.01)
        ax.set_xlim(max(0.9, lo - 0.03), hi + 0.03)
        ax.axvline(1, color="#999999", lw=.9, ls="--")
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{COH_EN[c]}  {d}" for c, d in rows], fontsize=9)
        ax.set_xlabel("OR per 10 mL/kg (95% CI)")
        ax.set_title(title)
    axes[0].plot([], [], "o", color="#3D6E8F", label="MI (50 datasets)")
    axes[0].plot([], [], "|", color="#555555", ms=11, mew=1.8, label="Main analysis")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Fluid exposure and in-hospital mortality: multiple-imputation estimates", fontsize=11.5)
    fig.tight_layout()
    save(fig, "F25_mi_fluid_forest")


# ---------------------------------------------------------------- F26
def fig26():
    t30 = pd.read_csv(os.path.join(TAB, "T30_插补收敛诊断.csv"), encoding="utf-8-sig")
    t30["label"] = t30["variable"].str.replace("_D", " D").str.replace(
        r"^(hr|map|hct|bun|urine|lac)", lambda m: {"hr": "HR", "map": "MAP", "hct": "HCT",
                                                   "bun": "Urea", "urine": "Urine",
                                                   "lac": "Lactate"}[m.group(1)], regex=True)
    order = [f"{v} {d}" for d in ("D1", "D2", "D3") for v in ("HR", "MAP", "HCT", "Urea", "Urine", "Lactate")]
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.6), gridspec_kw={"width_ratios": [1, 1]})
    y = np.arange(len(order))[::-1]
    for co, mk in (("本地ICU", "o"), ("MIMIC-IV", "s")):
        d = t30[t30["cohort"] == co].set_index("label")
        ccol = COH_COL["Local ICU"] if co == "本地ICU" else COH_COL["MIMIC-IV"]
        cname = "Local ICU" if co == "本地ICU" else co
        vals = [d.loc[o, "rhat"] if o in d.index else np.nan for o in order]
        ax[0].scatter(vals, y, s=40, marker=mk, color=ccol, label=cname)
        vals2 = [d.loc[o, "ess"] if o in d.index else np.nan for o in order]
        ax[1].scatter(vals2, y, s=40, marker=mk, color=ccol, label=cname)
    ax[0].axvline(1.10, color="#C1443C", lw=1, ls="--")
    ax[0].set_xlabel(r"$\hat{R}$ (potential scale reduction)")
    ax[0].set_title("a  Between-chain mixing")
    ax[0].set_xlim(0.985, 1.105)
    ax[1].axvline(100, color="#C1443C", lw=1, ls="--")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Effective sample size (log scale)")
    ax[1].set_title("b  Effective sample size")
    for a in ax:
        a.set_yticks(y)
        a.set_yticklabels(order, fontsize=8.2)
        a.legend(frameon=False, fontsize=8, loc="upper left" if a is ax[1] else "lower right")
        a.grid(axis="x", alpha=.25, linestyle=":")
    fig.suptitle("Convergence of the 5-chain chained-equation imputation (18 indicator-day columns)",
                 fontsize=11)
    fig.tight_layout()
    save(fig, "F26_mi_convergence")


if __name__ == "__main__":
    fig23()
    fig24()
    fig25()
    fig26()
    print("done")