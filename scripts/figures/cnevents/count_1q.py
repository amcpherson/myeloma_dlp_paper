#!/usr/bin/env python
"""1q gain and amplification cell counts per DLP patient, ancestral or clone specific vs intraclonal.

Replaces notebooks/cn_events/count_1q.md. The notebook also classified
16q loss and arm level CN changes in every cell, which this figure does not
use; those steps and the notebook's unsaved tables and 89016 cell profile are
left out.

Writes:
    figures/cnevents/count_1q.svg       Fig 3
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import warnings  # noqa: E402

import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

import mmdlp.cnchanges  # noqa: E402
import mmdlp.plots  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

COLS_1Q = ['amp', 'gain', 'partial amp', 'partial gain']


def load_cell_info(project_dir):
    """1q class and clone of every cell, problem cells removed."""
    patient_info = pd.read_csv(_common.repo_path('metadata/tables/patient_info.csv'))
    problematic_cells = pd.read_csv(_common.repo_path('annotation/dlp/problem_cells.csv'))

    patient_ids = patient_info['isabl_patient_id'].unique()

    cell_info = []

    for patient_id in patient_ids:
        adata = ad.read_h5ad(f'{project_dir}/data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5')
        cluster_col = 'reassigned' if 'reassigned' in adata.obs.columns else 'phertilizer_cluster'
        adata.obs[cluster_col] = adata.obs[cluster_col].astype(str)

        adata = adata[~adata.obs.index.isin(problematic_cells['cell_id'].values)].copy()
        adata = adata[:, adata.var['has_allele_cn']].copy()

        adata = mmdlp.cnchanges.classify_1q_gain(adata)

        cell_info.append(adata.obs)

    cell_info = pd.concat(cell_info).reset_index()

    return cell_info


def plot_count_1q(cell_info):
    # A clone has 1q when over 90% of its cells do; a patient's 1q is ancestral if every
    # clone has it, clone specific if some do
    cell_info2 = cell_info.copy()
    cell_info2['reassigned'] = cell_info2['reassigned'].fillna('-1').astype(str)
    cluster_1q_data = cell_info2.groupby(['patient_id', 'reassigned', '1q_gain_class']).size().unstack(fill_value=0)
    cluster_1q_data['amp_gain_fraction'] = 1. - (cluster_1q_data['none'] / cluster_1q_data.sum(axis=1))
    cluster_1q_data['amp_gain_fraction'] = cluster_1q_data['amp_gain_fraction'].round(2)
    cluster_1q_data['is_amp_gain'] = cluster_1q_data['amp_gain_fraction'] > 0.9

    plot_data = cell_info.groupby(['patient_id', '1q_gain_class']).size().unstack(fill_value=0)
    plot_data['no_gain'] = (plot_data['gain'] == 0) & (plot_data['partial gain'] == 0) & (plot_data['amp'] == 0) & (plot_data['partial amp'] == 0)
    plot_data['is_ancestral'] = cluster_1q_data.groupby('patient_id')['is_amp_gain'].all()
    plot_data['is_clone_specific'] = cluster_1q_data.groupby('patient_id')['is_amp_gain'].any() & ~plot_data['is_ancestral']

    plot_df = plot_data[['none'] + COLS_1Q + ['is_ancestral', 'is_clone_specific']].copy()
    plot_df['total_1q'] = plot_df[COLS_1Q].sum(axis=1)
    plot_df['total'] = plot_df[['none'] + COLS_1Q].sum(axis=1)
    plot_df['fraction_1q'] = plot_df['total_1q'] / plot_df['total']
    plot_df = plot_df.sort_values('total_1q', ascending=False)

    df_high = plot_df[(plot_df['is_ancestral']) | (plot_df['is_clone_specific'])]
    df_low = plot_df[~((plot_df['is_ancestral']) | (plot_df['is_clone_specific']))]

    fig, axes = plt.subplots(2, 2, figsize=(10, 5),
        gridspec_kw={'height_ratios': [1, 2], 'width_ratios': [len(df_high), len(df_low)]},
        sharex='col')

    ax_tl, ax_tr = axes[0]
    ax_bl, ax_br = axes[1]

    for ax_top, ax_bot, df in [(ax_tl, ax_bl, df_high), (ax_tr, ax_br, df_low)]:
        mmdlp.plots.plot_1q_count_bars(ax_top, ax_bot, df, COLS_1Q)

    ax_tl.set_ylabel('Total Cells')
    ax_tl.set_title('Ancestral and clone specific 1q')
    ax_tr.set_title('Intraclonal 1q')
    ax_bl.set_ylabel('Cell Count')

    handles, labels = ax_bl.get_legend_handles_labels()
    ax_br.legend(handles, labels, title='1q Status', frameon=False, loc='upper right')

    sns.despine()
    plt.tight_layout()

    _common.savefig(fig, 'figures/cnevents/count_1q.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])
    plot_count_1q(load_cell_info(_common.project_dir()))


if __name__ == '__main__':
    main()
