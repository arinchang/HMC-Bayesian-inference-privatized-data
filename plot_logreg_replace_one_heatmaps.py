"""
plot_logreg_replace_one_heatmaps.py

ESS and ESS/sec heatmaps for DP Bayesian logistic regression (intercept +
hierarchical Beta-X covariate, private K-norm moments) under fixed-size
REPLACE-ONE privacy calibration. Same style as
plot_logreg_objperturb_intercept_betaX_moments_heatmaps.py.

Rows: Gibbs, Stan (centered), Stan (non-centered).  Values: means over 10 reps.
Reads:  logreg_replace_one_ess.csv  (from extract_logreg_replace_one_ess.r)
Saves:  plots/logreg_{ess,ess_per_sec}_{b0,b1}_intercept_betaX_replace_one.png
"""

import os
import csv
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

CSV_PATH = "logreg_replace_one_ess.csv"
OUT_DIR  = "plots"
os.makedirs(OUT_DIR, exist_ok=True)

S0_SQ_VALS   = [0.1, 0.5, 1.0, 2.0, 5.0]
EPSILON_VALS = [0.1, 0.3, 1.0, 3.0, 10.0]
N_VALS       = [100, 200, 500, 1000, 2000]

# Layout. `python plot_logreg_replace_one_heatmaps.py no200` drops the n=200
# column and uses the freed width for larger panels and text (files get a
# "_no_n200" suffix). With no argument the original 5-column plots are made.
import sys
NO200 = len(sys.argv) > 1 and sys.argv[1] == "no200"
if NO200:
    N_VALS = [100, 500, 1000, 2000]
    SUFFIX = "_no_n200"
    FIG_W, ROW_H = 36, 8.5
    FS_CELL, FS_TICK, FS_COLTITLE, FS_SUPTITLE, FS_CBAR = 30, 28, 34, 38, 22
else:
    SUFFIX = ""
    FIG_W, ROW_H = 36, 7.0
    FS_CELL, FS_TICK, FS_COLTITLE, FS_SUPTITLE, FS_CBAR = 24, 24, 28, 32, 18

METHODS = ["Gibbs replace-one", "HMC replace-one", "HMC replace-one nc"]
METHOD_LABELS = {
    "Gibbs replace-one":  "Gibbs",
    "HMC replace-one":    "Stan",
    "HMC replace-one nc": "Stan\n(non-centered)",
}
PARAM_INFO = {
    "beta0": {"label": r"$\beta_0$ (intercept)", "slug": "b0"},
    "beta1": {"label": r"$\beta_1$ (slope)",     "slug": "b1"},
}

# ── Load CSV ──────────────────────────────────────────────────────────────────
data = {}  # (method, s0, eps, n, param) -> {"ess": v, "ess_per_sec": v}

with open(CSV_PATH, newline="") as fh:
    for row in csv.DictReader(fh):
        key = (row["method"],
               float(row["s0_sq"]),
               float(row["epsilon"]),
               int(row["n"]),
               row["param"])
        ess = float(row["ess"])         if row["ess"]         not in ("", "NA") else math.nan
        eps = float(row["ess_per_sec"]) if row["ess_per_sec"] not in ("", "NA") else math.nan
        data[key] = {"ess": ess, "ess_per_sec": eps}

print(f"Loaded {len(data)} entries from {CSV_PATH}")
METHODS = [m for m in METHODS if any(k[0] == m for k in data)]
print(f"Methods with data: {METHODS}")


def make_grid(method, n_val, param, metric):
    grid = np.full((len(EPSILON_VALS), len(S0_SQ_VALS)), np.nan)
    for i, eps in enumerate(EPSILON_VALS):
        for j, s0 in enumerate(S0_SQ_VALS):
            key = (method, s0, eps, n_val, param)
            if key in data:
                grid[i, j] = data[key][metric]
    return grid


def plot_heatmaps(param, metric, metric_label, fmt, fname):
    s0_labels  = [str(s) for s in S0_SQ_VALS]
    eps_labels = [str(e) for e in EPSILON_VALS]
    pi = PARAM_INFO[param]

    fig, axes = plt.subplots(len(METHODS), len(N_VALS),
                             figsize=(FIG_W, ROW_H * len(METHODS) + 1.5),
                             squeeze=False)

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
                for j in range(len(S0_SQ_VALS)):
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

            ax.set_xticks(range(len(S0_SQ_VALS)))
            ax.set_xticklabels(s0_labels, fontsize=FS_TICK)
            ax.set_yticks(range(len(EPSILON_VALS)))
            ax.set_yticklabels(eps_labels, fontsize=FS_TICK)

            if row_i == len(METHODS) - 1:
                ax.set_xlabel(r"$s_0^2$", fontsize=FS_TICK)

            if col_j == 0:
                ax.set_ylabel(METHOD_LABELS[method] + "\n\n" + r"$\varepsilon$",
                              fontsize=FS_TICK)
            else:
                ax.set_ylabel(r"$\varepsilon$", fontsize=FS_TICK)

            if row_i == 0:
                ax.set_title(f"n = {n}", fontsize=FS_COLTITLE, fontweight="bold")

            cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=FS_CBAR)

    metric_title = {"ess": "ESS", "ess_per_sec": "ESS/sec"}[metric]
    beta_sym = {"beta0": r"$\beta_0$", "beta1": r"$\beta_1$"}[param]
    fig.suptitle(f"Logistic Regression {metric_title} — {beta_sym}",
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
                  "ESS (per chain)",
                  lambda v: (f"{v/1000:.0f}k" if v >= 9950
                             else f"{v/1000:.1f}k" if v >= 1000
                             else f"{v:.0f}"),
                  f"logreg_ess_{slug_p}_intercept_betaX_replace_one{SUFFIX}.png")

    plot_heatmaps(param, "ess_per_sec",
                  "ESS / second (per chain)",
                  lambda v: (f"{v/1000:.1f}k" if v >= 1000
                             else f"{v:.0f}" if v >= 1
                             else f"{v:.2f}"),
                  f"logreg_ess_per_sec_{slug_p}_intercept_betaX_replace_one{SUFFIX}.png")
