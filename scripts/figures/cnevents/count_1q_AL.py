#!/usr/bin/env python
"""1q gain and amplification cell counts per patient, 10x CNV Avet-Loiseau cohort.

Replaces notebooks/cn_events/count_1q_AL.md. The notebook also loaded the
Bahlis 10x patients and then dropped their cells; this script loads only the
Avet-Loiseau patients, which gives the same figure. The notebook's unsaved
single-cell profile is left out.

Writes:
    figures/cnevents/count_1q_AL.svg        Supp Fig 6
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import warnings  # noqa: E402

import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import scgenome  # noqa: E402
import seaborn as sns  # noqa: E402

import mmdlp.cnchanges  # noqa: E402
import mmdlp.plots  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

STUDY = 'avet_loiseau'

COLS_1Q = ['amp', 'gain', 'partial amp', 'partial gain']


def count_1q_classes(project_dir, patient_ids=None):
    """Cells per patient in each 1q class, dominant ploidy diagnosis cells only.

    patient_ids limits it to some patients; by default every patient.
    """
    patient_metadata = pd.read_csv(_common.repo_path('metadata/tables/avet_loiseau_patient_metadata.csv'))
    sample_metadata = pd.read_csv(_common.repo_path('metadata/tables/avet_loiseau_sample_metadata.csv'))
    sample_metadata = sample_metadata.merge(patient_metadata[['patient_id', 'sex']])

    if patient_ids is None:
        patient_ids = sample_metadata['patient_id'].drop_duplicates().values

    cell_info = []
    for patient_id in patient_ids:
        cnv_adata_filename = f'{project_dir}/data/tenx_cnv/{STUDY}/cnv/{patient_id}.h5ad'
        adata = ad.read_h5ad(cnv_adata_filename)

        adata = mmdlp.cnchanges.classify_1q_gain(adata, chromosome='chr1')

        cell_info.append(adata.obs)

    cell_info = pd.concat(cell_info).reset_index()

    cell_info = cell_info[
        (cell_info['ploidy_cluster'] == 'dominant') &
        (cell_info['description'] == 'Diagnosis')]

    plot_data = (
        cell_info
            .groupby(['patient_id', '1q_gain_class'])
            .size().unstack(fill_value=0))

    return plot_data


def plot_count_1q(plot_data):
    plot_df = plot_data[['none'] + COLS_1Q].copy()
    plot_df['total_1q'] = plot_df[COLS_1Q].sum(axis=1)
    plot_df['total'] = plot_df[['none'] + COLS_1Q].sum(axis=1)
    plot_df['fraction_1q'] = plot_df['total_1q'] / plot_df['total']
    plot_df = plot_df.sort_values('total_1q', ascending=False)

    df_clonal = plot_df[plot_df['fraction_1q'] >= 0.95]
    df_subclonal = plot_df[(plot_df['fraction_1q'] >= 0.05) & (plot_df['fraction_1q'] < 0.95)]
    df_isolated = plot_df[(plot_df['fraction_1q'] > 0) & (plot_df['fraction_1q'] < 0.05)]
    df_none = plot_df[plot_df['fraction_1q'] == 0]

    fig, axes = plt.subplots(2, 4, figsize=(18, 5),
        gridspec_kw={'height_ratios': [1, 2], 'width_ratios': [max(len(df_clonal), 1), max(len(df_subclonal), 1), max(len(df_isolated), 1), max(len(df_none), 1)]},
        sharex='col')

    panels = [
        (axes[0, 0], axes[1, 0], df_clonal, f'Clonal 1q (n={len(df_clonal)})'),
        (axes[0, 1], axes[1, 1], df_subclonal, f'Subclonal 1q (n={len(df_subclonal)})'),
        (axes[0, 2], axes[1, 2], df_isolated, f'Isolated 1q (n={len(df_isolated)})'),
        (axes[0, 3], axes[1, 3], df_none, f'No 1q (n={len(df_none)})'),
    ]

    for ax_top, ax_bot, df, title in panels:
        mmdlp.plots.plot_1q_count_bars(ax_top, ax_bot, df, COLS_1Q, label_zero=False)
        ax_top.set_title(title)

    axes[0, 0].set_ylabel('Total Cells')
    axes[1, 0].set_ylabel('Cell Count')

    axes[1, 3].axis('off')

    # bottom-right is hidden, so show xtick labels on the top-right axes instead
    ax_tr = axes[0, 3]
    ax_tr.tick_params(axis='x', labelbottom=True, rotation=90)

    handles, labels = axes[1, 0].get_legend_handles_labels()
    axes[1, 3].legend(handles, labels, title='1q Status', frameon=False, loc='center')

    sns.despine()
    plt.tight_layout()

    _common.savefig(fig, 'figures/cnevents/count_1q_AL.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])

    # 10x CNV is aligned to GRCh38
    scgenome.refgenome.set_genome_version('grch38')

    plot_data = count_1q_classes(_common.project_dir())
    print(plot_data.to_string())

    plot_count_1q(plot_data)


if __name__ == '__main__':
    main()
