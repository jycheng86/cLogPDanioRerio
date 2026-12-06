# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "pandas",
#     "matplotlib",
#     "scipy",
# ]
# ///
"""Plots and QC from the output of frap_batch.py.

Usage: uv run frap_plots.py /path/to/frap_czis
"""
import os, sys
from itertools import combinations
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "font.size": 20, "axes.titlesize": 20, "axes.labelsize": 20,
                     "xtick.labelsize": 20, "ytick.labelsize": 20, "legend.fontsize": 20,
                     "figure.titlesize": 20, "figure.labelsize": 20})

FOLDER = sys.argv[1] if len(sys.argv) > 1 else "/path/to/frap_czis"
# Group = text between the first "_" and the next "-", e.g. Lyn_DMSO-01 -> DMSO.
# Files that don't match the pattern go into "other". Set to None to pool everything.
GROUP_PATTERN = r"_([^-]+)-"

summ = pd.read_csv(os.path.join(FOLDER, "frap_summary.csv"))
if GROUP_PATTERN:
    summ["group"] = summ["file"].str.extract(GROUP_PATTERN, expand=False).fillna("other")
else:
    summ["group"] = "all"
EXCLUDE_GROUPS = ["Fas"]   # groups left out of every plot and test
summ = summ[~summ["group"].isin(EXCLUDE_GROUPS)].reset_index(drop=True)
groups = list(summ["group"].unique())
colors = dict(zip(groups, plt.cm.tab10.colors))

def fit(t, A, tau): return A * (1 - np.exp(-t / tau))

curves = {}
for _, r in summ.iterrows():
    d = pd.read_csv(os.path.join(FOLDER, f"{r.file}_curve.csv"))
    k = int(r.prebleach_frames)
    d["t_rel"] = d.time_s - d.time_s.iloc[k]
    curves[r.file] = d

# 1) one panel per image
n = len(curves); cols = min(4, n); rows = int(np.ceil(n / cols))
fig, axs = plt.subplots(rows, cols, figsize=(5.5*cols, 4.5*rows), squeeze=False, sharey=True)
for ax, (_, r) in zip(axs.flat, summ.iterrows()):
    d = curves[r.file]
    ax.plot(d.t_rel, d.full_scale, "o", ms=2, color=colors[r.group])
    tp = d.t_rel[d.t_rel >= 0]
    if np.isfinite(r.tau_s):
        ax.plot(tp, fit(tp, r.mobile_fraction, r.tau_s), "k-", lw=1)
    ax.set_title(f"{r.file}\nMf={r.mobile_fraction:.2f}  t½={r.t_half_s:.1f}s", fontsize=20)
    ax.axhline(1, ls=":", c="grey", lw=0.8)
for ax in axs.flat[n:]: ax.axis("off")
fig.supxlabel("time after bleach (s)"); fig.supylabel("normalised intensity")
fig.tight_layout(); fig.savefig(os.path.join(FOLDER, "fig1_all_images_grid.png"), dpi=200)

# 2) overlay + mean ± SEM (interpolated onto a common time axis)
fig, ax = plt.subplots(figsize=(9, 7))
for g in groups:
    files = summ.loc[summ.group == g, "file"]
    tmax = min(curves[f].t_rel.max() for f in files)
    tmin = max(curves[f].t_rel.min() for f in files)
    grid = np.linspace(tmin, tmax, 200)
    M = np.array([np.interp(grid, curves[f].t_rel, curves[f].full_scale) for f in files])
    for row in M: ax.plot(grid, row, color=colors[g], alpha=0.2, lw=0.8)
    mean = M.mean(0)
    sem = M.std(0, ddof=1) / np.sqrt(len(M)) if len(M) > 1 else np.zeros_like(mean)
    ax.plot(grid, mean, color=colors[g], lw=2.2, label=f"{g} (n={len(M)})")
    ax.fill_between(grid, mean - sem, mean + sem, color=colors[g], alpha=0.3)
ax.axhline(1, ls=":", c="grey"); ax.set_xlabel("time after bleach (s)")
ax.set_ylabel("normalised intensity"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FOLDER, "fig2_mean_recovery.png"), dpi=200)

# pairwise tests, Holm-corrected within each metric:
#   Welch t-test (unequal variances) for roughly normal metrics,
#   Mann-Whitney U for metrics that failed the normality check
METRICS = [("mobile_fraction", "mobile fraction"), ("t_half_s", "t½ (s)"),
           ("bleach_depth", "bleach depth")]

MW_TEST = {"t_half_s", "bleach_depth"}   # non-normal: Mann-Whitney U, summarised by medians

def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i])); adj[i] = running
    return adj

def fmt_p(p):
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.2g}" if p < 0.01 else f"p = {p:.3f}"

rows = []
for col, _ in METRICS:
    block = []
    for g1, g2 in combinations(groups, 2):
        a = summ.loc[summ.group == g1, col].dropna(); b = summ.loc[summ.group == g2, col].dropna()
        mw = col in MW_TEST
        if len(a) < 2 or len(b) < 2:
            stat, p = np.nan, np.nan
        elif mw:
            stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        else:
            stat, p = stats.ttest_ind(a, b, equal_var=False)
        block.append(dict(metric=col, test="Mann-Whitney U" if mw else "Welch t",
                          group1=g1, group2=g2, n1=len(a), n2=len(b),
                          summary="median" if mw else "mean",
                          center1=a.median() if mw else a.mean(),
                          center2=b.median() if mw else b.mean(),
                          stat=stat, p=p))
    ok = [r for r in block if np.isfinite(r["p"])]
    for r, pa in zip(ok, holm([r["p"] for r in ok]) if ok else []):
        r["p_holm"] = pa
    for r in block:
        r.setdefault("p_holm", np.nan)
        r["sig"] = fmt_p(r["p_holm"]) if np.isfinite(r["p_holm"]) else "n<2"
    rows += block
pairwise = pd.DataFrame(rows)
if len(pairwise):
    pairwise.to_csv(os.path.join(FOLDER, "frap_stats_pairwise.csv"), index=False)

# 3) summary stats + acquisition-bleaching QC
GAP = 0.6         # distance between neighbouring boxes (1.0 = old spacing)
BOX_W = 0.42      # box width
pos = {g: i * GAP for i, g in enumerate(groups)}
rng = np.random.default_rng(0)   # reproducible jitter

fig, axs = plt.subplots(1, 4, figsize=(20, 8),
                        gridspec_kw=dict(width_ratios=[1, 1, 1, 1.4]))
for ax, (col, lab) in zip(axs[:3], METRICS):
    vals = [summ.loc[summ.group == g, col].dropna().values for g in groups]
    # box = median and IQR, whiskers to 1.5 x IQR; fliers off because every image is plotted
    ax.boxplot(vals, positions=[pos[g] for g in groups], widths=BOX_W, patch_artist=True,
               showfliers=False, zorder=1,
               medianprops=dict(color="black", linewidth=2),
               boxprops=dict(facecolor="whitesmoke", edgecolor="black"),
               whiskerprops=dict(color="black"), capprops=dict(color="black"),
               showmeans=col not in MW_TEST,   # mean marker for the Welch-tested metric
               meanprops=dict(marker="D", markerfacecolor="white",
                              markeredgecolor="black", markersize=8))
    for g, v in zip(groups, vals):
        x = pos[g] + rng.uniform(-0.08, 0.08, len(v))
        ax.scatter(x, v, color=colors[g], s=25, edgecolor="black", linewidth=0.4, zorder=3)
    ax.set_xticks([pos[g] for g in groups]); ax.set_xticklabels(groups, rotation=30, ha="right")
    ax.set_xlim(-BOX_W, pos[groups[-1]] + BOX_W)
    ax.set_ylabel(lab)
    ax.set_ylim(bottom=0)                     # y axis starts at zero
    # significance brackets
    if len(pairwise):
        sub = pairwise[pairwise.metric == col]
        lo, hi = 0, summ[col].max(); step = 0.12 * (hi - lo if hi > lo else 1)   # vertical gap between stacked brackets (axis now spans 0..hi)
        y = hi + step / 2                     # first bracket just above the highest point
        for _, r in sub.iterrows():
            i1, i2 = pos[r.group1], pos[r.group2]
            ax.plot([i1, i1, i2, i2], [y, y + step/3, y + step/3, y], c="k", lw=0.8)
            ax.text((i1 + i2) / 2, y + step/3, r.sig, ha="center", va="bottom", fontsize=18)
            y += step
        ax.set_ylim(bottom=0, top=y)          # top = just above the last p-value label
for _, r in summ.iterrows():
    d = curves[r.file]; refc = d.ref - d.bg
    axs[3].plot(d.time_s, refc / refc.iloc[:int(r.prebleach_frames)].mean(),
                color=colors[r.group], alpha=0.6, lw=1)
axs[3].set_xlabel("time (s)"); axs[3].set_ylabel("reference / pre-bleach")
axs[3].set_title("acquisition photobleaching", fontsize=20)
fig.tight_layout(); fig.savefig(os.path.join(FOLDER, "fig3_summary_stats.png"), dpi=200)

# QC flags
summ["flag"] = ""
summ.loc[summ.bleach_depth < 0.4, "flag"] += "shallow bleach; "
summ.loc[summ.mobile_fraction > 1.1, "flag"] += "Mf>1 (check ROIs/drift); "
summ.loc[summ.tau_s.isna(), "flag"] += "fit failed; "
summ.to_csv(os.path.join(FOLDER, "frap_summary_qc.csv"), index=False)
print(summ.groupby("group")[["mobile_fraction", "t_half_s", "bleach_depth"]].agg(["mean", "std", "count"]))
print(summ.loc[summ.flag != "", ["file", "flag"]])
if len(pairwise):
    print("\nPairwise tests (Holm-corrected within each metric):")
    print(pairwise[["metric", "test", "group1", "group2", "n1", "n2", "summary",
                    "center1", "center2", "stat", "p", "p_holm", "sig"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3g}"))

# Normality check: Shapiro-Wilk per group per metric, plus Q-Q plots
norm_rows = []
fig, axs = plt.subplots(len(METRICS), len(groups),
                        figsize=(5 * len(groups), 4.5 * len(METRICS)), squeeze=False)
for i, (col, lab) in enumerate(METRICS):
    for j, g in enumerate(groups):
        v = summ.loc[summ.group == g, col].dropna()
        ax = axs[i, j]
        if len(v) >= 3:                       # Shapiro-Wilk needs at least 3 values
            W, p = stats.shapiro(v)
            stats.probplot(v, dist="norm", plot=ax)
        else:
            W, p = np.nan, np.nan
            ax.text(0.5, 0.5, "n < 3", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{g}: {lab}")
        norm_rows.append(dict(metric=col, test="Mann-Whitney U" if col in MW_TEST else "Welch t",
                              group=g, n=len(v), W=W, p_shapiro=p))
fig.tight_layout(); fig.savefig(os.path.join(FOLDER, "fig4_normality_qq.png"), dpi=200)

normality = pd.DataFrame(norm_rows)
normality.to_csv(os.path.join(FOLDER, "frap_normality.csv"), index=False)
print("\nShapiro-Wilk normality (p < 0.05 = not normal):")
print(normality.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
