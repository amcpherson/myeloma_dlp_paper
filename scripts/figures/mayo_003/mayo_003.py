#!/usr/bin/env python
"""MAYO_003 over three timepoints: 1q gain and 13q loss allele combinations per timepoint.

Replaces the panel part of notebooks/mayo_data.md. The single cell profiles
from that notebook are in cn_profiles/cell_profiles.py, and its clone CN
heatmap (total and allele CN, Fig 4E) is the MAYO_003 clone_cn_matrix entry of
cn_profiles/cn_heatmaps.yaml. Its cell CN heatmaps, cluster_sample bar, 1q
CN-LOH count and per clone profiles are not panels and are left out.

Writes:
    figures/mayo_003/1q_13q_combos.svg      Fig 4G
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import itertools  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

import mmdlp.cnchanges  # noqa: E402
import mmdlp.dataload  # noqa: E402
import mmdlp.plots  # noqa: E402

PATIENT_ID = 'MAYO_003'

# Clones of the SNV tree (Fig 4F) and the CN matrices, not phertilizer_cluster
CLONE_COLUMN = 'reassigned'

# Sample collection year of each MAYO_003 sample
SAMPLE_TIMEPOINTS = {
    'BM057011SC001': '2011',
    'BM058466SC005': '2016',
    'BM065494SC002': '2019',
}

TIMEPOINTS = ['2011', '2016', '2019']

GAIN_ORDER = ['a_gained', 'b_gained', 'none']
LOSS_ORDER = ['a_lost', 'b_lost', 'none']

GAIN_COLORS = {
    'a_gained': '#569441',
    'b_gained': '#7a55a3',
    'none': '#d3d3d3',
}

LOSS_COLORS = {
    'a_lost': '#7a55a3',
    'b_lost': '#569441',
    'none': '#d3d3d3',
}


def load_cells(project_dir):
    """MAYO_003 cells with timepoint, allele state layer and arm level 1q and 13q calls."""
    repo_dir = str(_common.REPO_DIR) + '/'
    patient_data = mmdlp.dataload.load_patient_data(project_dir, repo_dir, PATIENT_ID)
    adata = patient_data['adata']

    adata.obs['timepoint'] = adata.obs['sample_id'].map(SAMPLE_TIMEPOINTS)

    adata = mmdlp.plots.add_allele_state_layer(adata)

    adata = mmdlp.cnchanges.classify_arm_cn_changes(adata, fraction_arm=0.4)

    return adata


def clone_palette(adata):
    """Clone colours of the MAYO_003 tree and CN matrices, keyed by clone label."""
    return _common.clone_colors(PATIENT_ID, adata.obs[CLONE_COLUMN].astype(str).unique())


def plot_1q_13q_combos(adata, palette):
    """Fraction of each timepoint's cells in each 1q gain / 13q loss combination, stacked by clone."""
    df = adata.obs[['timepoint', '1q_gain', '13q_loss']].copy()
    df['clone'] = adata.obs[CLONE_COLUMN].astype(str)

    # Define all combinations explicitly (ensures consistent ordering)
    combos = list(itertools.product(GAIN_ORDER, LOSS_ORDER))
    combo_labels = [f"{g}|{l}" for g, l in combos]

    df['combo'] = list(zip(df['1q_gain'], df['13q_loss']))

    grouped = (
        df.groupby(['timepoint', 'combo', 'clone'], observed=True)
          .size()
          .rename('count')
          .reset_index()
    )

    # Total cells per timepoint for fraction calculation
    tp_totals = df.groupby('timepoint').size()

    fig, axes = plt.subplots(
        nrows=4, ncols=1,
        figsize=(3, 4),
        sharex=True,
        gridspec_kw={'height_ratios': [1, 1, 1, 0.6]}
    )

    for i, tp in enumerate(TIMEPOINTS):
        ax = axes[i]
        tp_total = tp_totals[tp]

        for j, combo in enumerate(combos):
            sub = grouped[(grouped['timepoint'] == tp) & (grouped['combo'] == combo)]

            bottom = 0
            total_count = sub['count'].sum()
            for _, row in sub.iterrows():
                frac = row['count'] / tp_total
                ax.bar(j, frac, bottom=bottom, color=palette[row['clone']], width=0.8)
                bottom += frac

            if total_count > 0:
                ax.text(j, bottom + 0.01, str(int(total_count)), ha='center', va='bottom', fontsize=7)

        ax.set_ylabel(str(tp), rotation=0, ha='right', va='center')
        ax.set_ylim(0, 1)
        sns.despine(ax=ax)

    # Bottom annotation panel: 1q and 13q state of each combination
    ax = axes[3]
    y_gain = 1
    y_loss = 0

    for i, (g, l) in enumerate(combos):
        ax.scatter(i, y_gain, color=GAIN_COLORS[g], s=80)
        ax.scatter(i, y_loss, color=LOSS_COLORS[l], s=80)

    ax.set_yticks([y_gain, y_loss])
    ax.set_yticklabels(['1q', '13q'])
    ax.set_xlim(-0.5, len(combos) - 0.5)
    ax.set_ylim(-0.5, 1.5)
    ax.spines[:].set_visible(False)

    axes[-1].set_xticks(range(len(combos)))
    axes[-1].set_xticklabels(combo_labels, rotation=45, ha='right')

    plt.subplots_adjust(hspace=0.4)

    _common.savefig(fig, 'figures/mayo_003/1q_13q_combos.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])

    adata = load_cells(_common.project_dir())

    plot_1q_13q_combos(adata, clone_palette(adata))


if __name__ == '__main__':
    main()
