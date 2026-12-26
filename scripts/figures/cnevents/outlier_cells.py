#!/usr/bin/env python
"""Outlier cells: counts per patient, every outlier cell, and one example.

Replaces notebooks/cn_events/outlier_cells.md. The notebook's exploratory
plots (event histogram, per-patient outlier and WGD fractions) are not saved
to any panel and are left out.

Cell event counts, outlier and WGD flags come from the compute_cell_event_counts,
merge_cell_event_counts and summarize_cell_event_counts rules in
pipelines/dlp/rules/cohort_cn_events.smk. Outlier cells have >= 5 chromosome or
arm events compared to the most similar cell.

Writes:
    figures/cnevents/outlier_cell_counts.svg                Fig 7
    figures/cnevents/all_outlier_cells.svg                  Fig 7
    figures/cnevents/example_outlier_cell.svg               Fig 3
    figures/cnevents/example_outlier_cell_pseudobulk.svg    Fig 3
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import warnings  # noqa: E402

import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import mmdlp.cohort  # noqa: E402
import mmdlp.plots  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

# Example outlier cell in Fig 3
EXAMPLE_PATIENT_ID = '80408'
EXAMPLE_CELL_ID = '271592-271592-Project_11574-R26-C61'


def load_patient_info():
    patient_info = mmdlp.cohort.read_patient_info(str(_common.REPO_DIR), clinical_columns=['outcomes'])

    patient_info = patient_info[~patient_info['patient_id'].isin(['MAYO_002', 'MAYO_003', 'MAYO_007', '110354'])]

    return patient_info


def load_cell_event_counts(project_dir):
    """Per cell event counts without problem cells, and analysed cell counts per patient."""
    cn_events_dir = f'{project_dir}/data/dlp/cn_events'

    problematic_cells = pd.read_csv(_common.repo_path('annotation/dlp/problem_cells.csv'))

    cell_event_counts = pd.read_csv(f'{cn_events_dir}/cell_event_counts.csv')

    # Cells analysed, the denominator for cohort fractions. Derived from the same filtered
    # population the events come from, so numerator and denominator agree.
    analysed_cells = mmdlp.cohort.filter_cells(
        cell_event_counts,
        problematic_cell_ids=problematic_cells['cell_id'].values,
    )
    cell_counts = mmdlp.cohort.summarize_cell_counts(analysed_cells)

    cell_event_counts = cell_event_counts[~cell_event_counts['cell_id'].isin(problematic_cells['cell_id'].values)]

    return cell_event_counts, cell_counts


def plot_outlier_cell_counts(cell_event_counts, cell_counts, mm_patient_info):
    cell_flag_counts = (
        cell_event_counts.groupby('patient_id')['is_outlier']
        .sum()
        .rename('outlier_cell_count')
        .reset_index()
    )

    cell_plot_data = (
        cell_counts
        .merge(cell_flag_counts, on='patient_id', how='left', validate='1:1')
        .merge(mm_patient_info[['patient_id']], on='patient_id', how='inner', validate='1:1')
        .fillna({'outlier_cell_count': 0})
        .sort_values('total_cell_count', ascending=False)
    )

    positions = np.arange(len(cell_plot_data))
    fig, (ax_outlier, ax_total) = plt.subplots(
        2, 1, figsize=(len(cell_plot_data) * 0.35, 3),
        sharex=True, constrained_layout=True,
        gridspec_kw={'height_ratios': [1, 1]},
    )

    ax_outlier.bar(positions, cell_plot_data['outlier_cell_count'], color='tab:blue')
    ax_outlier.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_outlier.set_ylabel('Outlier cells')

    ax_total.bar(positions, cell_plot_data['total_cell_count'], color='0.5')
    ax_total.set_ylabel('Total cells')
    ax_total.set_xticks(positions, cell_plot_data['patient_id'], rotation=60, ha='right', va='top')

    ax_total.set_xlim(-0.5, len(cell_plot_data) - 0.5)

    sns.despine(ax=ax_total)
    sns.despine(ax=ax_outlier)

    _common.savefig(fig, 'figures/cnevents/outlier_cell_counts.svg', dpi=300, bbox_inches='tight')


def plot_all_outlier_cells(project_dir, cell_event_counts, mm_patient_info):
    """Each outlier cell's total CN next to its patient's pseudobulk."""
    outlier_cells = (
        cell_event_counts[
            cell_event_counts['is_outlier'] &
            cell_event_counts['patient_id'].isin(mm_patient_info['patient_id'])
        ]
        .sort_values(['patient_id', 'cell_id'])
    )

    fig_outliers = plt.figure(figsize=(10, 1.4 * len(outlier_cells)), constrained_layout=True)
    grid = fig_outliers.add_gridspec(len(outlier_cells), 2)
    patient_adatas = {}

    for idx, row in enumerate(outlier_cells.itertuples(index=False)):
        if row.patient_id not in patient_adatas:
            signals_filename = (
                f'{project_dir}/data/dlp/reassigned_adatas/'
                f'corrected_reassigned_cna_{row.patient_id}.h5'
            )
            patient_adatas[row.patient_id] = ad.read_h5ad(signals_filename)
        patient_adata = patient_adatas[row.patient_id]

        brief_cell_id = patient_adata.obs.loc[row.cell_id, 'brief_cell_id']

        ax_bulk = fig_outliers.add_subplot(grid[idx, 0])
        ax_cell = fig_outliers.add_subplot(grid[idx, 1])

        assert row.cell_id in patient_adata.obs_names

        mmdlp.plots.pretty_cell_tcn(
            patient_adata, row.cell_id, fig=fig_outliers, ax=ax_cell, rasterized=True,
        )
        ax_cell.get_legend().remove()

        mmdlp.plots.pretty_pseudobulk_tcn(
            patient_adata, fig=fig_outliers, ax=ax_bulk, rasterized=True,
        )
        ax_bulk.get_legend().remove()

        ax_bulk.set_title(f'Pseudobulk - {row.patient_id}', fontsize=9)
        ax_cell.set_title(f'Outlier - {brief_cell_id}', fontsize=9)
        sns.despine(ax=ax_bulk, trim=True)

    _common.savefig(fig_outliers, 'figures/cnevents/all_outlier_cells.svg', dpi=300, bbox_inches='tight')


def plot_example_outlier_cell(project_dir):
    signals_filename = f'{project_dir}/data/dlp/reassigned_adatas/reassigned_cna_{EXAMPLE_PATIENT_ID}.h5'
    adata = ad.read_h5ad(signals_filename)

    fig, ax = mmdlp.plots.pretty_cell_tcn(adata, EXAMPLE_CELL_ID, rasterized=True)
    _common.savefig(fig, 'figures/cnevents/example_outlier_cell.svg', bbox_inches='tight')

    fig, ax = mmdlp.plots.pretty_pseudobulk_tcn(adata)
    _common.savefig(fig, 'figures/cnevents/example_outlier_cell_pseudobulk.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])
    project_dir = _common.project_dir()

    patient_info = load_patient_info()
    mm_patient_info = patient_info[patient_info['stage'].isin(['NDMM', 'RRMM'])]

    cell_event_counts, cell_counts = load_cell_event_counts(project_dir)

    plot_outlier_cell_counts(cell_event_counts, cell_counts, mm_patient_info)
    plot_all_outlier_cells(project_dir, cell_event_counts, mm_patient_info)
    plot_example_outlier_cell(project_dir)


if __name__ == '__main__':
    main()
