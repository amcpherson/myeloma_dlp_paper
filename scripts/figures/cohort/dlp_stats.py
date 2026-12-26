#!/usr/bin/env python
"""DLP cohort summary: cell counts and coverage per patient (Supp Fig 1).

Replaces notebooks/stats.md.

Writes:
    tables/experiments.csv              per-library cell counts and coverage
    figures/supp/summary/cell_counts.svg
    figures/supp/summary/coverage_depth.svg
    figures/supp/summary/total_coverage_depth.svg

Also prints the cohort numbers quoted in the text.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402


def load_experiments(project_dir):
    """Per-library table with cell counts at each filtering step and coverage."""
    patient_info = pd.read_csv(_common.repo_path('metadata/tables/patient_info.csv'))
    patient_ids = patient_info['isabl_patient_id'].unique().tolist()

    experiments = pd.read_csv(_common.repo_path('metadata/tables/experiments.csv'))

    raw_cell_info = []
    for idx, row in experiments.iterrows():
        filename = f'{project_dir}/data/dlp/hmmcopy/{row["isabl_patient_id"]}/hmmcopy_{row["isabl_aliquot_id"]}.h5ad'
        adata = ad.read_h5ad(filename)
        raw_cell_info.append(adata.obs.reset_index().assign(aliquot_id=row["isabl_aliquot_id"]))
    raw_cell_info = pd.concat(raw_cell_info)

    cell_info = []
    for patient_id in patient_ids:
        adata = ad.read_h5ad(project_dir + f'/data/dlp/signals/signals_{patient_id}.h5')
        cell_info.append(adata.obs.reset_index())
    cell_info = pd.concat(cell_info)

    # Control wells are not cells of the patient: leave them out of every count
    raw_cell_info = raw_cell_info[raw_cell_info['is_control'] == False]
    experiments['n_cells_total'] = raw_cell_info.groupby("aliquot_id").size().reindex(experiments['isabl_aliquot_id'].values, fill_value=0).values
    experiments['n_cells_high_quality'] = raw_cell_info.query('quality > 0.75').groupby("aliquot_id").size().reindex(experiments['isabl_aliquot_id'].values, fill_value=0).values
    experiments['n_cells_filtered'] = cell_info.query('quality > 0.75').groupby("aliquot_id").size().reindex(experiments['isabl_aliquot_id'].values, fill_value=0).values
    experiments['coverage_filtered'] = cell_info.groupby("aliquot_id")['coverage_depth'].sum().reindex(experiments['isabl_aliquot_id'].values, fill_value=0).values

    return experiments, cell_info


def print_stats(cell_info):
    print('Number of patients:', len(cell_info['patient_id'].unique()))
    print('Number of cells:', cell_info.shape[0])
    print('Median cells per patient:', cell_info.groupby('patient_id').size().median())
    print('Median coverage breadth of all cells:', cell_info['coverage_breadth'].median())


def plot_cell_counts(cell_info):
    plot_data = cell_info.groupby(['patient_id']).size()
    order = plot_data.index

    fig = plt.figure(figsize=(8, 2), dpi=150)
    ax = plt.gca()

    ax.bar(height=plot_data, x=plot_data.index)

    sns.despine(ax=ax)
    ax.tick_params(axis='x', rotation=90)
    ax.set_xlabel('Patient ID')
    ax.set_xlim((-0.75, plot_data.shape[0]))
    ax.set_ylabel('# Cells')
    ax.set_xlabel('Patient ID')

    _common.savefig(fig, 'figures/supp/summary/cell_counts.svg', bbox_inches='tight')

    return order


def plot_coverage_depth(cell_info, order):
    plot_data = cell_info.copy()

    fig = plt.figure(figsize=(8, 2), dpi=150)
    ax = sns.boxplot(x='patient_id', y='coverage_depth', data=plot_data, linewidth=1, fliersize=1, color='k', fill=False, order=order)
    plt.setp(ax.lines, color='k')
    sns.despine(ax=ax)
    ax.tick_params(axis='x', rotation=90)
    ax.set_xlabel('Patient ID')
    ax.set_ylabel('Coverage Depth')

    _common.savefig(fig, 'figures/supp/summary/coverage_depth.svg', bbox_inches='tight')


def plot_total_coverage_depth(cell_info, order):
    plot_data = cell_info.groupby(['patient_id'])['coverage_depth'].sum().reset_index()

    fig = plt.figure(figsize=(8, 2), dpi=150)
    ax = sns.barplot(x='patient_id', y='coverage_depth', data=plot_data, linewidth=1, color='k', fill=False, order=order)
    ax.axhline(y=10, color='k', linestyle='--', lw=0.5)
    plt.setp(ax.lines, color='k')
    sns.despine(ax=ax)
    ax.tick_params(axis='x', rotation=90)
    ax.set_xlabel('Patient ID')
    ax.set_ylabel('Total Coverage Depth')

    _common.savefig(fig, 'figures/supp/summary/total_coverage_depth.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])

    experiments, cell_info = load_experiments(_common.project_dir())
    experiments.to_csv(_common.output_path('tables/experiments.csv'), index=False)

    print_stats(cell_info)

    order = plot_cell_counts(cell_info)
    plot_coverage_depth(cell_info, order)
    plot_total_coverage_depth(cell_info, order)


if __name__ == '__main__':
    main()
