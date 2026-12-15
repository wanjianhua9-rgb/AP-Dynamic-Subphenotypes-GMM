#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""04_figures_en.py — main-analysis figures, English labels, Times New Roman, PDF + PNG."""
import os, json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from scipy import stats

OUT = os.environ.get("AP_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA, FIG = os.path.join(OUT, "data"), os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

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
STATE_COL = {"S1": "#2A9D8F", "S2": "#E9A03B", "S3": "#C1443C", "U": "#B7BCC0"}
COH_COL = {"Local": "#3D6E8F", "MIMIC": "#7F9E76"}
COH_EN = {"Local": "Local ICU", "MIMIC": "MIMIC-IV"}
COH_ZH = {"Local": "本地ICU", "MIMIC": "MIMIC-IV"}
VARS = ["hr", "map", "hct", "bun", "urine", "lac"]
VAR_EN = {"hr": "Heart rate", "map": "MAP", "hct": "Hematocrit",
          "bun": "Urea", "urine": "Urine output", "lac": "Lactate"}
VAR_UNIT = {"hr": "bpm", "map": "mmHg", "hct": "%", "bun": "mmol/L", "urine": "mL/24h", "lac": "mmol/L"}

df = pd.read_csv(os.path.join(DATA, "patient_day_classified.csv.gz"))
meta = json.load(open(os.path.join(DATA, "model_meta.json"), encoding="utf-8"))
sens = json.load(open(os.path.join(DATA, "sensitivity_model.json"), encoding="utf-8"))
K = meta["K"]
STATES = ["S%d" % (i + 1) for i in range(K)]
CATS = STATES + ["U"]
MU, SD = np.array(meta["scaler_mean"]), np.array(meta["scaler_sd"])
COHORTS = ["Local", "MIMIC"]


def zscore_frame(d):
    X = pd.DataFrame(index=d.index)
    X["hr"] = d["hr"]
    X["map"] = d["map"]
    X["hct"] = d["hct"]
    X["bun"] = np.log(d["bun"].where(d["bun"] > 0))
    X["urine"] = np.log1p(d["urine"].where(d["urine"] >= 0))
    X["lac"] = np.log(d["lac"].where(d["lac"] > 0))
    return (X[VARS].to_numpy(float) - MU) / SD


def save(fig, stem):
    fig.savefig(os.path.join(FIG, stem + ".pdf"), facecolor="white")
    fig.savefig(os.path.join(FIG, stem + ".png"), facecolor="white")
    plt.close(fig)
    print("saved", stem)


# ------------------------------------------------------------------ F1 flow
def f1_flow():
    fig, ax = plt.subplots(figsize=(11.6, 5.0))
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 58)

    def box(x, y, w, h, txt, fc="#F4F6F8", ec="#8C979F", fs=9.2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.45,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.6)

    n = df.groupby("cohort").pid.nunique()
    box(1, 44, 31, 11, "Acute pancreatitis ICU cohorts\nLocal 2012–2025  |  MIMIC-IV",
        fc="#EAF1F6", bold=True, fs=9.4)
    for c, y in zip(COHORTS, [30.5, 20.0]):
        box(1, y, 31, 6.6, f"{COH_EN[c]}    n = {n[c]:,}", fc="#F7F9FA", fs=9.4)
        ax.annotate("", xy=(36, 29.5), xytext=(32.3, y + 3.3),
                    arrowprops=dict(arrowstyle="-|>", color="#A9B3BA", lw=0.9,
                                    connectionstyle="arc3,rad=0.05"))
    box(36, 8, 26, 34,
        "ICU admission as time zero\n\nD1  0–24 h\nD2  24–48 h\nD3  48–72 h\n(left-closed, right-open)\n\nSix core variables",
        fc="#EAF1F6", fs=9.4)
    box(66, 31, 33, 12,
        f"Patient-days  {len(df):,}\nAll six observed {(df.n_obs == 6).sum():,} ({(df.n_obs == 6).mean() * 100:.0f}%)\n"
        f"at least three  {(df.n_obs >= 3).sum():,} ({(df.n_obs >= 3).mean() * 100:.0f}%)", fs=9.4)
    box(66, 9, 33, 15,
        f"Classifiable {int(df.eligible.sum()):,} ({df.eligible.mean() * 100:.1f}%)\n"
        f"Posterior 0.70 or above  {int(df.confident_flag.sum()):,} ({df.confident_flag.mean() * 100:.1f}%)\n"
        f"Labelled U  {int((df.state == 'U').sum()):,} ({(df.state == 'U').mean() * 100:.1f}%)",
        fc="#FBF3EC", fs=9.4)
    for y in (37.0, 16.5):
        ax.annotate("", xy=(65.4, y), xytext=(62.4, y),
                    arrowprops=dict(arrowstyle="-|>", color="#A9B3BA", lw=0.9))
    ax.text(50, 3.2, "Gaussian mixture model: full covariance, marginal likelihood over observed dimensions (no primary imputation); "
                    "standardisation frozen from local D1 (mean / population SD)",
            ha="center", fontsize=8.4, color="#5C666D")
    ax.set_title("Figure 1  Cohort assembly, patient-day construction and latent-state classification", fontsize=11.6, pad=6)
    save(fig, "F1_study_flow")


# ------------------------------------------------------------------ F2 availability
def f2_availability():
    labs, vals = [], []
    for c in COHORTS:
        for d in [1, 2, 3]:
            s = df[(df.cohort == c) & (df.day == d)]
            labs.append(f"{COH_EN[c]}\nD{d}")
            vals.append([s[v].notna().mean() * 100 for v in VARS])
    vals = np.array(vals)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    im = ax.imshow(vals, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(6)); ax.set_xticklabels([f"{VAR_EN[v]}\n({VAR_UNIT[v]})" for v in VARS], fontsize=8.6)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=8.6)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:.0f}", ha="center", va="center", fontsize=8.6,
                    color="white" if vals[i, j] > 55 else "#2B2B2B")
    cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.03)
    cb.set_label("Observation coverage (%)")
    ax.set_title("Figure 2  Observed coverage of the six core variables by cohort and day window", fontsize=10.8, pad=8)
    ax.axhline(2.5, color="white", lw=2.4)
    save(fig, "F2_availability")


# ------------------------------------------------------------------ F3 profiles
def f3_profiles():
    rows, labs, ann = [], [], []
    for c in COHORTS:
        for st in STATES:
            s = df[(df.cohort == c) & (df.day == 1) & (df.state == st)]
            if len(s) < 5:
                continue
            Z = zscore_frame(s)
            rows.append(np.nanmean(Z, axis=0))
            labs.append(f"{COH_EN[c]} · {st}\n(n={len(s)})")
            ann.append([np.nanmedian(s[v]) for v in VARS])
    M = np.array(rows); A = np.array(ann)
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#D2D6D9")
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-1.6, vmax=1.6, aspect="auto")
    ax.set_xticks(range(6)); ax.set_xticklabels([f"{VAR_EN[v]}\n({VAR_UNIT[v]})" for v in VARS], fontsize=8.6)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=8.6)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = A[i, j]
            txt = "NA" if not np.isfinite(v) else (f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}")
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.2,
                    color="white" if abs(M[i, j]) > 1.0 else "#222")
    cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.03)
    cb.set_label("Standardised mean (local D1 reference)")
    ax.axhline(2.5, color="white", lw=2.4)
    ax.set_title("Figure 3  Six-variable profile of the three states on D1 (colour = standardised mean; text = raw median)",
                 fontsize=10.4, pad=8)
    save(fig, "F3_profiles")


# ------------------------------------------------------------------ F4 PCA
def f4_pca():
    s = df[(df.cohort == "Local") & (df.day == 1) & df.state.isin(STATES)].copy()
    Z = zscore_frame(s)
    ok = ~np.isnan(Z).any(axis=1)
    Z, s = Z[ok], s[ok]
    p = PCA(n_components=2).fit(Z)
    P = p.transform(Z)
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    for st in STATES:
        m = (s.state == st).to_numpy()
        ax.scatter(P[m, 0], P[m, 1], s=9, alpha=.42, color=STATE_COL[st], edgecolors="none",
                   label=f"{st} (n={m.sum()})")
    for st in STATES:
        m = (s.state == st).to_numpy()
        c = P[m].mean(axis=0)
        ax.scatter(*c, s=210, marker="X", color=STATE_COL[st], edgecolors="white", linewidths=1.6, zorder=5)
    scale = 3.2
    for j, v in enumerate(VARS):
        ax.annotate("", xy=(p.components_[0, j] * scale, p.components_[1, j] * scale), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="#5C666D", lw=1.1))
        ax.text(p.components_[0, j] * scale * 1.16, p.components_[1, j] * scale * 1.16,
                VAR_EN[v], fontsize=8.8, color="#3C464D", ha="center")
    ax.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1] * 100:.1f}%)")
    ax.legend(frameon=True, framealpha=.93, edgecolor="none", fontsize=8.2,
              loc="lower right", handletextpad=.4, borderpad=.5)
    ax.grid(alpha=.2, linestyle=":")
    ax.set_title("Figure 4  Principal-component projection of the six-variable space, local D1 (× = state centroid)",
                 fontsize=10.6, pad=8)
    save(fig, "F4_pca_projection")


# ------------------------------------------------------------------ F5 composition
def f5_distribution():
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    xs, labs = [], []
    i = 0
    for c in COHORTS:
        for d in [1, 2, 3]:
            xs.append(i); labs.append(f"D{d}")
            i += 1
        i += .6
    xs = np.array(xs)
    bottom = np.zeros(len(xs))
    for st in CATS:
        vals = []
        for c in COHORTS:
            for d in [1, 2, 3]:
                s = df[(df.cohort == c) & (df.day == d)]
                vals.append((s.state == st).mean() * 100)
        vals = np.array(vals)
        ax.bar(xs, vals, bottom=bottom, color=STATE_COL[st], width=.72,
               edgecolor="white", linewidth=.7, label=st)
        for x, v, b in zip(xs, vals, bottom):
            if v >= 6:
                ax.text(x, b + v / 2, f"{v:.0f}", ha="center", va="center",
                        fontsize=7.6, color="white" if st != "U" else "#333")
        bottom += vals
    ax.set_xticks(xs)
    ax.set_xticklabels(labs)
    for x0, c in zip([1, 4.6], COHORTS):
        ax.text(x0, 108.5, COH_EN[c], ha="center", fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, 116); ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Proportion (%)")
    ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.2), fontsize=9)
    ax.set_title("Figure 5  State composition by cohort and day (U = fewer than three observed variables or window outside ICU stay)",
                 fontsize=10.2, pad=14)
    ax.axvline(3.1, color="#D5DADF", lw=1)
    save(fig, "F5_state_composition")


# ------------------------------------------------------------------ F6 posterior confidence
def f6_confidence():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9), sharey=True)
    for ax, c in zip(axes, COHORTS):
        data = []
        for d in [1, 2, 3]:
            s = df[(df.cohort == c) & (df.day == d) & df.eligible]
            data.append(s.maxp.dropna().values)
        parts = ax.violinplot(data, showextrema=False, widths=.82)
        for pc, st in zip(parts["bodies"], ["#9DBFCF", "#E9C48B", "#D9A6A1"]):
            pc.set_facecolor(st); pc.set_alpha(.85); pc.set_edgecolor("none")
        ax.boxplot(data, widths=.16, patch_artist=True, showfliers=False,
                   medianprops=dict(color="white", lw=1.3),
                   boxprops=dict(facecolor="#4A5A64", edgecolor="none"),
                   whiskerprops=dict(color="#4A5A64"), capprops=dict(color="#4A5A64"))
        ax.axhline(.70, color="#C1443C", ls="--", lw=1)
        ax.set_title(COH_EN[c], fontsize=10.5)
        ax.set_ylim(.2, 1.02)
        med = [np.median(x) for x in data]
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([f"D{i+1}\n{m:.2f}" for i, m in enumerate(med)], fontsize=8.6)
    axes[0].set_ylabel("Maximum posterior probability")
    axes[0].text(.06, .735, "0.70 threshold", color="#C1443C", fontsize=8, transform=axes[0].get_yaxis_transform())
    fig.suptitle("Figure 6  Distribution of maximum posterior probability among classifiable records (median per window)",
                 fontsize=10.6, y=1.02)
    save(fig, "F6_posterior_confidence")


# ------------------------------------------------------------------ F7 transition matrices
def f7_transition():
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 7.0))
    pairs = [(1, 2), (2, 3)]
    for j, c in enumerate(COHORTS):
        sub = df[(df.cohort == c) & df.in_icu_window]
        for i, (d0, d1) in enumerate(pairs):
            ax = axes[i, j]
            pv = sub[sub.day.isin([d0, d1])].pivot_table(
                index="pid", columns="day", values="state", aggfunc="first").dropna()
            ct = pd.crosstab(pv[d0], pv[d1]).reindex(index=CATS, columns=CATS, fill_value=0)
            row = ct.sum(1).replace(0, np.nan)
            pct = ct.div(row, axis=0).fillna(0) * 100
            im = ax.imshow(pct.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
            for a in range(4):
                for b in range(4):
                    v = pct.values[a, b]
                    ax.text(b, a, f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                            color="white" if v > 55 else "#2b2b2b",
                            fontweight="bold" if a == b else "normal")
                    if a == b:
                        ax.add_patch(Rectangle((b - .5, a - .5), 1, 1, fill=False,
                                               ec="#c0392b", lw=1.4, zorder=5))
            ax.set_xticks(range(4)); ax.set_yticks(range(4))
            ax.set_xticklabels(CATS if i == 1 else [""] * 4, fontsize=8.5)
            ax.set_yticklabels(CATS if j == 0 else [""] * 4, fontsize=8.5)
            ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
            ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
            ax.grid(which="minor", color="white", lw=1.4)
            ax.tick_params(which="minor", length=0)
            if i == 1:
                ax.set_xlabel(f"State on the later day (n={int(ct.values.sum())})", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f"D{d0} to D{d1}: state on the earlier day", fontsize=8.6)
            if i == 0:
                ax.set_title(f"{COH_EN[c]} (pairwise n={int(ct.values.sum())})", fontsize=10, pad=8)
    cax = fig.add_axes([.32, .004, .42, .015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Row-wise transition proportion (%)", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    fig.suptitle("Figure 7  Day-to-day state transition matrices (row percentages; red box = state retention)",
                 fontsize=10.6, y=1.005)
    fig.tight_layout(rect=[0, .055, 1, .98])
    save(fig, "F7_transition_matrices")


# ------------------------------------------------------------------ F8 mortality
def f8_mortality():
    rows = []
    for c in COHORTS:
        for d in [1, 2, 3]:
            s = df[(df.cohort == c) & (df.day == d) & df.state.isin(STATES)]
            for st in STATES:
                x = s[s.state == st]
                if len(x) < 10:
                    continue
                k, n = x.death.sum(), len(x)
                lo, hi = stats.beta.ppf([.025, .975], k + .5, n - k + .5)
                rows.append(dict(cohort=c, day=d, state=st, p=k / n * 100, lo=lo * 100, hi=hi * 100, n=n))
    r = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    mk = {1: "o", 2: "s", 3: "^"}
    dx = {"Local": -.1, "MIMIC": .1}
    for c in COHORTS:
        for d in [1, 2, 3]:
            s = r[(r.cohort == c) & (r.day == d)]
            x = np.array([STATES.index(v) for v in s.state]) + dx[c] + (d - 2) * .07
            ax.errorbar(x, s.p, yerr=[s.p - s.lo, s.hi - s.p], fmt=mk[d], ms=6.4,
                        color=COH_COL[c], ecolor=COH_COL[c], elinewidth=1.1, capsize=2.4,
                        alpha=.9, mfc="white" if d == 3 else COH_COL[c], mew=1.3)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{s}\n(n at D1 = {int(r[(r.state == s) & (r.day == 1)].n.iloc[0])})" for s in STATES])
    ax.set_ylabel("In-hospital mortality (%, 95% CI)")
    ax.grid(axis="y", alpha=.25, linestyle=":")
    h = [Line2D([], [], color=COH_COL[c], marker="o", ls="", label=COH_EN[c]) for c in COHORTS]
    h += [Line2D([], [], color="#666", marker=mk[d], ls="", mfc="white" if d == 3 else "#666", label=f"D{d}") for d in [1, 2, 3]]
    ax.legend(handles=h, ncol=3, frameon=False, fontsize=8.4, loc="upper left")
    ax.set_title("Figure 8  In-hospital mortality by cohort, day and state", fontsize=11, pad=8)
    save(fig, "F8_mortality")


# ------------------------------------------------------------------ F9 KM
def f9_km():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), sharey=True)
    for ax, c in zip(axes, COHORTS):
        s = df[(df.cohort == c) & (df.day == 1) & df.state.isin(STATES)].copy()
        s = s.dropna(subset=["los_hosp_day", "death"])
        s = s[s.los_hosp_day > 0]
        for st in STATES:
            x = s[s.state == st]
            if len(x) < 20:
                continue
            km = KaplanMeierFitter()
            km.fit(np.minimum(x.los_hosp_day, 60), x.death, label=f"{st} (n={len(x)})")
            km.plot_survival_function(ax=ax, ci_show=True, color=STATE_COL[st], lw=1.6)
            ax.fill_between(km.survival_function_.index,
                            km.confidence_interval_.iloc[:, 0], km.confidence_interval_.iloc[:, 1],
                            color=STATE_COL[st], alpha=.13, lw=0)
        try:
            lr = multivariate_logrank_test(np.minimum(s.los_hosp_day, 60), s.state, s.death)
            ax.text(.98, .96, f"log-rank P={lr.p_value:.1e}", ha="right", va="top",
                    transform=ax.transAxes, fontsize=8.2, color="#4A5A64")
        except Exception:
            pass
        ax.set_title(COH_EN[c], fontsize=10.5)
        ax.set_xlabel("Days since ICU admission")
        ax.set_xlim(0, 60); ax.set_ylim(0.3, 1.005)
        ax.grid(alpha=.2, linestyle=":")
        ax.legend(fontsize=7.8, frameon=False)
    axes[0].set_ylabel("In-hospital survival probability")
    fig.suptitle("Figure 9  In-hospital survival by D1 state (censored at 60 days)", fontsize=10.6, y=1.02)
    save(fig, "F9_survival_curves")


# ------------------------------------------------------------------ F10 forest
def f10_forest():
    ors = pd.read_csv(os.path.join(OUT, "tables", "T7b_比值比.csv"))
    fig = plt.figure(figsize=(10.6, 4.2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, .62, 1, .62], wspace=.06,
                          left=.16, right=.99, top=.86, bottom=.16)
    axL = fig.add_subplot(gs[0]); axT1 = fig.add_subplot(gs[1], sharey=axL)
    axR = fig.add_subplot(gs[2], sharey=axL); axT2 = fig.add_subplot(gs[3], sharey=axL)
    labels = {"未校正": "Unadjusted", "校正年龄性别+严重度": "Adjusted for age, sex and severity"}
    for ax, axt, model in [(axL, axT1, "未校正"), (axR, axT2, "校正年龄性别+严重度")]:
        y = 0; ticks, tlabels = [], []
        for c in COHORTS:
            sub = ors[(ors["队列"] == COH_ZH[c]) & (ors["模型"] == model)]
            for _, r in sub.iterrows():
                ax.plot([r.lo, r.hi], [y, y], color=COH_COL[c], lw=1.7, alpha=.9,
                        solid_capstyle="butt", zorder=3)
                ax.plot(r.OR, y, "o", color=COH_COL[c], ms=6.2,
                        mfc="white" if r["状态"] == "S3" else COH_COL[c], mew=1.5, zorder=4)
                axt.text(.02, y, f"{r.OR:.2f} ({r.lo:.2f}–{r.hi:.2f})", va="center",
                         ha="left", fontsize=7.6, color="#2F383E")
                ticks.append(y); tlabels.append(f"{COH_EN[c]}  {r['状态']}")
                y -= 1
            y -= .85
        ax.axvline(1, color="#8C979F", ls="--", lw=1, zorder=1)
        ax.set_xscale("log"); ax.set_xlim(.28, 26)
        ax.set_xticks([.3, .5, 1, 2, 5, 10, 20])
        ax.set_xticklabels(["0.3", "0.5", "1", "2", "5", "10", "20"], fontsize=8)
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_ylim(y + .55, .75)
        ax.set_xlabel("Odds ratio for in-hospital death (log scale)", fontsize=9)
        ax.grid(axis="x", alpha=.22, linestyle=":")
        ax.set_title(labels[model], fontsize=10.2, pad=8)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        axt.set_xlim(0, 1); axt.set_ylim(ax.get_ylim())
        axt.axis("off")
    axR.tick_params(axis="y", labelleft=False)
    axL.set_yticks(ticks)
    axL.set_yticklabels(tlabels, fontsize=8.6)
    axL.tick_params(labelsize=8.6)
    for axt in (axT1, axT2):
        axt.text(.02, 1.0, "OR (95% CI)", transform=axt.transAxes, fontsize=7.8,
                 color="#6B7479", va="bottom", ha="left")
    fig.suptitle("Figure 10  D1 state and in-hospital death (reference S1; filled = S2, open = S3)",
                 fontsize=10.6, y=.98)
    save(fig, "F10_forest_state_mortality")


# ------------------------------------------------------------------ F11 distributions
def f11_distribution():
    s = df[(df.cohort == "Local") & (df.day == 1) & df.state.isin(STATES)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, v in zip(axes.ravel(), VARS):
        data = [s[s.state == st][v].dropna().values for st in STATES]
        parts = ax.violinplot(data, showextrema=False, widths=.85)
        for pc, st in zip(parts["bodies"], STATES):
            pc.set_facecolor(STATE_COL[st]); pc.set_alpha(.55); pc.set_edgecolor("none")
        ax.boxplot(data, widths=.14, patch_artist=True, showfliers=False,
                   medianprops=dict(color="white", lw=1.2),
                   boxprops=dict(facecolor="#3C464D", edgecolor="none"),
                   whiskerprops=dict(color="#3C464D"), capprops=dict(color="#3C464D"))
        p = stats.kruskal(*[d for d in data if len(d) > 5]).pvalue
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(STATES)
        ax.set_title(f"{VAR_EN[v]} ({VAR_UNIT[v]})   P={p:.1e}", fontsize=9.8)
        if v in ("urine", "bun", "lac"):
            ax.set_yscale("log")
        if v == "urine":
            ax.set_ylim(40, 9000)
        if v == "bun":
            ax.set_ylim(0.9, 45)
        ax.grid(axis="y", alpha=.2, linestyle=":")
    fig.suptitle("Figure 11  Distribution of the six variables across states, local D1 (Kruskal–Wallis)", fontsize=10.6, y=1.0)
    fig.tight_layout()
    save(fig, "F11_variable_distributions")


# ------------------------------------------------------------------ F12 model selection
def f12_sensitivity():
    sel = pd.read_csv(os.path.join(DATA, "model_selection.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    ax = axes[0]
    ax.plot(sel.K, sel.BIC, "o-", color="#3D6E8F", label="BIC")
    ax.plot(sel.K, sel.ICL, "s--", color="#C08552", label="ICL")
    ax.axvline(meta["K_bic"], color="#2A9D8F", ls=":", lw=1.2)
    ax.annotate(f"BIC selects K={meta['K_bic']}", xy=(meta["K_bic"], sel.loc[sel.K == meta["K_bic"], "BIC"].iloc[0]),
                xytext=(meta["K_bic"] + .25, sel.BIC.min() + (sel.BIC.max() - sel.BIC.min()) * .55),
                fontsize=8.4, color="#2A9D8F",
                arrowprops=dict(arrowstyle="-", color="#2A9D8F", lw=.8))
    ax.set_xlabel("Number of components, K"); ax.set_ylabel("Information criterion")
    ax.legend(frameon=False, fontsize=8.6)
    ax.grid(alpha=.2, linestyle=":")
    ax.set_title("Model selection", fontsize=10.4)

    ax = axes[1]
    items = [("Bootstrap\n(median ARI)", sens["bootstrap_ari_median"]),
             ("Pooled refit", sens["ari_pooled_fit"]),
             ("Complete-case\nrefit", sens["ari_complete_case_fit"])]
    for k, v in sens["ari_alt_K"].items():
        items.append((f"K={k} refit", v))
    names = [i[0] for i in items]; vals = [i[1] for i in items]
    cols = ["#2A9D8F"] + ["#7F9E76"] * 2 + ["#C08552"] * len(sens["ari_alt_K"])
    ax.bar(range(len(vals)), vals, color=cols, width=.62, edgecolor="white")
    for i, v in enumerate(vals):
        ax.text(i, v + .015, f"{v:.2f}", ha="center", fontsize=8.6)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8.4)
    ax.set_ylim(0, 1); ax.set_ylabel("Agreement with the primary model (ARI)")
    ax.grid(axis="y", alpha=.2, linestyle=":")
    ax.set_title("Classification stability", fontsize=10.4)
    fig.suptitle("Figure 12  Model selection and classification stability", fontsize=10.6, y=1.02)
    save(fig, "F12_model_selection")


if __name__ == "__main__":
    for fn in [f1_flow, f2_availability, f3_profiles, f4_pca, f5_distribution, f6_confidence,
               f7_transition, f8_mortality, f9_km, f10_forest, f11_distribution, f12_sensitivity]:
        fn()