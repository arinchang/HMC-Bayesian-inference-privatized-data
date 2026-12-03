"""
plot_unknown_variance_combined_heatmaps.py

ESS and ESS/sec heatmaps (theta and sigma2) for the DP Gaussian mean model
with unknown variance and two released moments.
Rows: Gibbs, Stan (centered), Stan (non-centered), on a shared color scale.
Each cell is the mean over replicates.

Reads:  results_unknown_variance_two_moments/*_replicates.csv       (Gibbs)
        results_unknown_variance_two_moments_stan/*_replicates.csv  (Stan)
Saves to: plots/
  unknown_variance_ess_theta_combined.png
  unknown_variance_ess_sigma2_combined.png
  unknown_variance_ess_per_sec_theta_combined.png
  unknown_variance_ess_per_sec_sigma2_combined.png
"""

import os
import re
import csv
import glob
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# Gaussian-mechanism calibration to plot: "classic" (default) or "analytic".
#   python plot_unknown_variance_combined_heatmaps.py            -> classic
#   python plot_unknown_variance_combined_heatmaps.py analytic   -> analytic
# Only result files ending in _fixed_<calibration>_replicates.csv are read, so the
# two calibrations never mix. Analytic plots get an "_analytic" filename tag.
import sys
CALIBRATION = sys.argv[1] if len(sys.argv) > 1 else "classic"
assert CALIBRATION in ("classic", "analytic"), CALIBRATION
CAL_TAG = "" if CALIBRATION == "classic" else f"_{CALIBRATION}"

RESULT_GLOBS = {
    "Gibbs":            f"results_unknown_variance_two_moments/private_two_moments_hierarchical_*_fixed_{CALIBRATION}_replicates.csv",
    "Stan centered":    f"results_unknown_variance_two_moments_stan/stan_centered_*_fixed_{CALIBRATION}_replicates.csv",
    "Gibbs noncentered": f"results_unknown_variance_two_moments_noncentered/private_two_moments_hierarchical_*_fixed_{CALIBRATION}_noncentered_mhTheta5_mhLogSigma25_replicates.csv",
    "Stan noncentered": f"results_unknown_variance_two_moments_stan/stan_noncentered_*_fixed_{CALIBRATION}_replicates.csv",
}
OUT_DIR = "plots"
os.makedirs(OUT_DIR, exist_ok=True)

RATIO_VALS   = [0.001, 0.01, 0.1, 1.0, 10.0]
EPSILON_VALS = [0.1, 0.3, 1.0, 3.0, 10.0]
N_VALS       = [100, 200, 500, 1000, 2000]

# Optional 2nd arg "compact": drop n=200 and epsilon=0.3, 3.0, and use the freed
# space for larger cells/text. Files get a "_compact" suffix.
#   python plot_unknown_variance_combined_heatmaps.py analytic compact
COMPACT = len(sys.argv) > 2 and sys.argv[2] == "compact"
if COMPACT:
    N_VALS       = [100, 500, 1000, 2000]
    EPSILON_VALS = [0.1, 1.0, 10.0]
    SUFFIX = "_compact"
    FIG_W, ROW_H = 36, 6.0
    FS_CELL, FS_YTICK, FS_XTICK, FS_LABEL, FS_COLTITLE, FS_SUPTITLE, FS_CBAR = 30, 28, 24, 28, 34, 38, 22
else:
    SUFFIX = ""
    FIG_W, ROW_H = 26, 5.0
    FS_CELL, FS_YTICK, FS_XTICK, FS_LABEL, FS_COLTITLE, FS_SUPTITLE, FS_CBAR = 18, 18, 16, 18, 20, 22, None

METHODS = ["Gibbs", "Stan centered", "Gibbs noncentered", "Stan noncentered"]
METHOD_LABELS = {
    "Gibbs":            "Gibbs",
    "Stan centered":    "Stan\n(centered)",
    "Gibbs noncentered": "Gibbs\n(non-centered)",
    "Stan noncentered": "Stan\n(non-centered)",
}
PARAM_INFO = {
    "theta":  {"sym": r"$\mu$",   "slug": "theta"},
    "sigma2": {"sym": r"$\sigma^2$", "slug": "sigma2"},
}

FNAME_RE = re.compile(r"_ratio([0-9.]+)_eps([0-9.]+)_n(\d+)_")

# ── Load replicate CSVs ───────────────────────────────────────────────────────
data = {}  # (method, ratio, eps, n, param) -> {"ess": v, "ess_per_sec": v}


def to_float(s):
    return float(s) if s not in ("", "NA", "NaN") else math.nan


for method, pattern in RESULT_GLOBS.items():
    paths = sorted(glob.glob(pattern))
    for path in paths:
        m = FNAME_RE.search(os.path.basename(path))
        ratio, eps, n = float(m.group(1)), float(m.group(2)), int(m.group(3))
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        for param in PARAM_INFO:
            ess = [to_float(r[f"{param}_ess"]) for r in rows]
            eps_ = [to_float(r[f"{param}_ess_per_second"]) for r in rows]
            data[(method, ratio, eps, n, param)] = {
                "ess":         np.nanmean(ess)  if rows else math.nan,
                "ess_per_sec": np.nanmean(eps_) if rows else math.nan,
            }
    print(f"{method}: loaded {len(paths)} configs")

# Only draw rows that have results for this calibration (e.g. the non-centered
# Gibbs sweep was run with analytic calibration only).
METHODS = [m for m in METHODS if any(k[0] == m for k in data)]
print(f"Rows: {METHODS}")


def make_grid(method, n_val, param, metric):
    grid = np.full((len(EPSILON_VALS), len(RATIO_VALS)), np.nan)
    for i, eps in enumerate(EPSILON_VALS):
        for j, ratio in enumerate(RATIO_VALS):
            key = (method, ratio, eps, n_val, param)
            if key in data:
                grid[i, j] = data[key][metric]
    return grid


def plot_heatmaps(param, metric, fmt, fname):
    ratio_labels = [f"{r:g}" for r in RATIO_VALS]
    eps_labels   = [str(e) for e in EPSILON_VALS]

    fig, axes = plt.subplots(len(METHODS), len(N_VALS),
                             figsize=(FIG_W, ROW_H * len(METHODS) + 1.0))

    all_grids = {}
    for method in METHODS:
        for n in N_VALS:
            all_grids[(method, n)] = make_grid(method, n, param, metric)

    all_pos = np.concatenate([g[np.isfinite(g) & (g > 0)].ravel()
                               for g in all_grids.values()])
    vmin = np.nanmin(all_pos)
    vmax = np.nanmax(all_pos)
    norm = LogNorm(vmin=vmin, vmax=vmax)

    for row_i, method in enumerate(METHODS):
        for col_j, n in enumerate(N_VALS):
            ax   = axes[row_i][col_j]
            grid = all_grids[(method, n)]

            im = ax.imshow(grid, aspect="auto", origin="upper",
                           norm=norm, cmap="viridis")

            for i in range(len(EPSILON_VALS)):
                for j in range(len(RATIO_VALS)):
                    val = grid[i, j]
                    if not np.isfinite(val) or val <= 0:
                        ax.text(j, i, "—", ha="center", va="center",
                                fontsize=FS_CELL, color="grey")
                        continue
                    txt = fmt(val)
                    log_brightness = ((math.log10(val) - math.log10(vmin)) /
                                      (math.log10(vmax) - math.log10(vmin) + 1e-12))
                    color = "white" if log_brightness < 0.55 else "black"
                    ax.text(j, i, txt, ha="center", va="center",
                            fontsize=FS_CELL, color=color)

            ax.set_xticks(range(len(RATIO_VALS)))
            ax.set_xticklabels(ratio_labels, fontsize=FS_XTICK)
            ax.set_yticks(range(len(EPSILON_VALS)))
            ax.set_yticklabels(eps_labels, fontsize=FS_YTICK)

            if row_i == len(METHODS) - 1:
                ax.set_xlabel(r"ratio $= E[\sigma^2] / s_0^2$", fontsize=FS_LABEL)

            if col_j == 0:
                ax.set_ylabel(METHOD_LABELS[method] + "\n\n" + r"$\varepsilon$",
                              fontsize=FS_LABEL)
            else:
                ax.set_ylabel(r"$\varepsilon$", fontsize=FS_LABEL)

            if row_i == 0:
                ax.set_title(f"n = {n}", fontsize=FS_COLTITLE, fontweight="bold")

            cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            if FS_CBAR:
                cb.ax.tick_params(labelsize=FS_CBAR)

    metric_title = {"ess": "ESS", "ess_per_sec": "ESS/sec"}[metric]
    fig.suptitle(f"Unknown-Variance Gaussian Mean {metric_title} — "
                 f"{PARAM_INFO[param]['sym']}",
                 fontsize=FS_SUPTITLE, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, fname)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ── Generate 4 figures ────────────────────────────────────────────────────────
for param in PARAM_INFO:
    slug_p = PARAM_INFO[param]["slug"]

    plot_heatmaps(param, "ess",
                  lambda v: f"{v/1000:.1f}k" if v >= 1000 else f"{v:.0f}",
                  f"unknown_variance{CAL_TAG}_ess_{slug_p}_combined{SUFFIX}.png")

    plot_heatmaps(param, "ess_per_sec",
                  lambda v: (f"{v/1000:.1f}k" if v >= 1000
                             else f"{v:.0f}" if v >= 1
                             else f"{v:.2f}"),
                  f"unknown_variance{CAL_TAG}_ess_per_sec_{slug_p}_combined{SUFFIX}.png")
