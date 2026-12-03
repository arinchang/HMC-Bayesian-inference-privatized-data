"""
plot_hierarch_analytic_heatmaps.py

ESS and ESS/sec heatmaps for the hierarchical linear regression experiments
run with ANALYTIC Gaussian-mechanism calibration (Balle & Wang 2018).
Same style as the hierarch_ess_* plots from plot_hierarch_heatmaps.py.

Reads:  hierarch_analytic_results.csv  (from extract_hierarch_analytic_results.r)
Saves:  plots/hierarch_analytic_ess_{beta0,beta1,beta2,sigma_sq}.png
        plots/hierarch_analytic_ess_per_sec_{beta0,beta1,beta2,sigma_sq}.png
Rows:   Gibbs, Stan (centered), Stan (non-centered).
Values: MEDIAN across the 10 chains (ESS; ESS/sec = median of per-chain ESS/runtime).  beta0/beta1/beta2 = CSV beta_idx 1/2/3.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv('hierarch_analytic_results.csv')

EPSILONS  = [0.1, 0.3, 1.0, 3.0, 10.0]
SIGMA_SQS = [0.01, 0.1, 1.0, 10.0]
NS        = [100, 200, 500, 1000, 2000]
METHODS   = ['gibbs', 'hmc', 'clt_unclamped']
METHOD_LABELS = {
    'gibbs':            'Gibbs',
    'hmc':              'Stan\n(centered)',
    'gibbs_noncentered': 'Gibbs\n(non-centered)',
    'hmc_noncentered':  'Stan\n(non-centered)',
    'clt_unclamped':    'Sumstat CLT\n(unclamped, Stan)',
    'gibbs_unclamped':  'Gibbs\n(unclamped lik)',
}

EPS_LABELS  = [str(e) for e in EPSILONS]
SSQ_LABELS  = ['0.01', '0.1', '1', '10']


def build_matrix(sub, metric):
    mat = np.full((len(EPSILONS), len(SIGMA_SQS)), np.nan)
    for i, eps in enumerate(EPSILONS):
        for j, ssq in enumerate(SIGMA_SQS):
            mask = np.isclose(sub['epsilon'], eps) & np.isclose(sub['sigma_sq'], ssq)
            if mask.any():
                mat[i, j] = sub.loc[mask, metric].values[0]
    return mat


def make_figure(metric, title, fname, beta_idx=None, methods=None):
    """
    rows (one per method) x 5 cols (n values).
    beta_idx: int 1/2/3 for beta plots, None for sigma_sq plots.
    methods: list of method keys to include (defaults to METHODS).
    """
    if methods is None:
        methods = METHODS

    if beta_idx is not None:
        sub_all = df[df['beta_idx'] == beta_idx].copy()
    else:
        # sigma_sq metrics are duplicated across beta rows; take beta_idx==1
        sub_all = df[df['beta_idx'] == 1].copy()

    # Global color range across selected methods (log scale)
    all_vals = []
    for method in methods:
        for n in NS:
            sub = sub_all[(sub_all['method'] == method) & (sub_all['n'] == n)]
            mat = build_matrix(sub, metric)
            all_vals.extend(mat[~np.isnan(mat)].tolist())
    all_vals = np.array(all_vals)
    vmin = max(all_vals.min(), 1e-6)
    vmax = all_vals.max()

    norm = LogNorm(vmin=vmin, vmax=vmax)
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color='#cccccc')  # gray for missing

    nrows = len(methods)
    figheight = 5.0 * nrows + 1.0
    fig, axes = plt.subplots(nrows, len(NS),
                             figsize=(26, figheight), squeeze=False)
    fig.suptitle(title, fontsize=22, fontweight='bold', y=1.002)

    for row_idx, method in enumerate(methods):
        for col_idx, n in enumerate(NS):
            ax = axes[row_idx][col_idx]
            sub = sub_all[(sub_all['method'] == method) & (sub_all['n'] == n)]
            mat = build_matrix(sub, metric)
            masked = np.ma.masked_invalid(mat)

            im = ax.imshow(masked, aspect='auto', cmap=cmap, norm=norm,
                           origin='upper')

            # Annotate cell values
            for i in range(len(EPSILONS)):
                for j in range(len(SIGMA_SQS)):
                    v = mat[i, j]
                    if np.isnan(v):
                        ax.text(j, i, 'NA', ha='center', va='center',
                                fontsize=18, color='#666666')
                    else:
                        lv = np.log10(v)
                        text_color = 'white' if lv < (np.log10(vmin) + np.log10(vmax)) / 2 else 'black'
                        label = f'{v:.3f}' if v < 1 else f'{v:.2f}' if v < 100 else f'{v:.1f}'
                        ax.text(j, i, label, ha='center', va='center',
                                fontsize=18, color=text_color)

            ax.set_xticks(range(len(SIGMA_SQS)))
            ax.set_yticks(range(len(EPSILONS)))

            if row_idx == len(methods) - 1:
                ax.set_xticklabels(SSQ_LABELS, fontsize=18)
                ax.set_xlabel(r'True $\sigma^2$', fontsize=18)
            else:
                ax.set_xticklabels([])

            if col_idx == 0:
                ax.set_yticklabels(EPS_LABELS, fontsize=18)
                ax.set_ylabel(METHOD_LABELS[method] + '\n' + r'$\varepsilon$', fontsize=18)
            else:
                ax.set_yticklabels([])

            if row_idx == 0:
                ax.set_title(f'n = {n}', fontsize=20, fontweight='bold')

            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved {fname}')



ROWS = ['gibbs', 'hmc', 'hmc_noncentered']
for k, sym in [(1, r'$\beta_0$'), (2, r'$\beta_1$'), (3, r'$\beta_2$')]:
    make_figure('ess_per_sec_beta', f'Linear Regression ESS/sec — {sym}',
                f'plots/hierarch_analytic_ess_per_sec_beta{k-1}.png', beta_idx=k, methods=ROWS)
    make_figure('ess_beta', f'Linear Regression ESS — {sym}',
                f'plots/hierarch_analytic_ess_beta{k-1}.png', beta_idx=k, methods=ROWS)
make_figure('ess_per_sec_sigma_sq', r'Linear Regression ESS/sec — $\sigma^2$',
            'plots/hierarch_analytic_ess_per_sec_sigma_sq.png', methods=ROWS)
make_figure('ess_sigma_sq', r'Linear Regression ESS — $\sigma^2$',
            'plots/hierarch_analytic_ess_sigma_sq.png', methods=ROWS)
