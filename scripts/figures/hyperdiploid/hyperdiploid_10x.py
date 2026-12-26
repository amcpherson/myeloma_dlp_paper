#!/usr/bin/env python
"""Hyperdiploidy in the 10x CNV cohort, and compared with the DLP cohort.

Replaces notebooks/cn_events/clone_hyperdiploid_AL.md. Hyperdiploidy is called
on clone copy number and on each cell; patients are then classed as clonal,
subclonal, cell specific or none. The notebook's unsaved heatmaps of the
candidate cells are left out.

Writes:
    figures/cnevents/cell_specific_hyperdiploid_cells_10x.svg    Supp Fig 3
    figures/cnevents/hyperdiploid_fraction_dlp_10x.svg           Fig 1
    figures/bespoke/hyperdiploid/{patient_id}_clones.svg         Fig 1

Prints the per-patient hyperdiploid status tables for both cohorts.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402
import _hyperdiploid  # noqa: E402

import warnings  # noqa: E402

import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scgenome  # noqa: E402
import seaborn as sns  # noqa: E402

import mmdlp.cnchanges  # noqa: E402
import mmdlp.cohort  # noqa: E402
from mmdlp.hyperdiploid import (  # noqa: E402
    MIN_CLONE_SIZE, annotate_cell_specific, compare_to_reference_clones, summarize_patients)
import mmdlp.patientdata  # noqa: E402
import mmdlp.plots  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

STUDY = 'avet_loiseau'

# 10x patients whose clone heatmaps are in Fig 1.
CLONE_HEATMAP_PATIENTS = ['AL_51']




def call_tenx(project_dir, patient_ids=None):
    """Clone and cell hyperdiploid calls for the 10x diagnosis samples.

    Same cell selection as count_1q_AL. Hyperdiploidy is called twice, on the clone copy
    number (cells aggregated into clones) and on each cell's own copy number. Hyperdiploid
    cells are also compared to the closest non hyperdiploid clone.

    patient_ids limits it to some patients; by default every patient with a diagnosis sample.
    """
    patient_metadata = pd.read_csv(_common.repo_path('metadata/tables/avet_loiseau_patient_metadata.csv'))
    sample_metadata = pd.read_csv(_common.repo_path('metadata/tables/avet_loiseau_sample_metadata.csv'))
    sample_metadata = sample_metadata.merge(patient_metadata[['patient_id', 'sex']])

    if patient_ids is None:
        patient_ids = sample_metadata.query('description == "Diagnosis"')['patient_id'].unique()

    clone_info = []
    cell_info = []
    cl_adatas = {}

    for patient_id in patient_ids:
        cnv_adata_filename = f'{project_dir}/data/tenx_cnv/{STUDY}/cnv/{patient_id}.h5ad'
        adata = ad.read_h5ad(cnv_adata_filename)

        adata = adata[
            (adata.obs['ploidy_cluster'] != 'wgd') &
            (adata.obs['description'] == 'Diagnosis')].copy()

        if adata.n_obs == 0:
            continue

        # Clone copy number as the median across cells
        cl_adata = scgenome.tl.aggregate_clusters(
            adata, cluster_field='cluster_id', agg_layers={'state': np.nanmedian})
        cl_adata.layers['state'] = cl_adata.layers['state'].round()
        cl_adata = mmdlp.cnchanges.classify_hyperdiploid(cl_adata, allele_specific=False)
        cl_adata.obs['patient_id'] = patient_id

        clone_info.append(cl_adata.obs.rename_axis('cluster_id'))
        cl_adatas[patient_id] = cl_adata

        adata = mmdlp.cnchanges.classify_hyperdiploid(adata, allele_specific=False)
        adata.obs['patient_id'] = patient_id

        comparison = compare_to_reference_clones(
            adata, cl_adata, adata.obs.index[adata.obs['is_hyperdiploid'].astype(bool)])

        cell_info.append(adata.obs[[
            'patient_id', 'cluster_id', 'n_hyperdiploid_gains', 'is_hyperdiploid',
            'hyperdiploid_gained_chromosomes']].rename_axis('cell_id').join(comparison))

    clone_info = pd.concat(clone_info).reset_index()
    clone_info['is_hyperdiploid'] = clone_info['is_hyperdiploid'].astype(bool)

    cell_info = pd.concat(cell_info).reset_index()
    cell_info['is_hyperdiploid'] = cell_info['is_hyperdiploid'].astype(bool)

    # Per clone summary, with the number of cells in each clone individually called hyperdiploid
    clone_summary = clone_info[[
        'patient_id', 'cluster_id', 'cluster_size', 'is_hyperdiploid',
        'n_hyperdiploid_gains', 'hyperdiploid_gained_chromosomes']]
    clone_summary = clone_summary.merge(
        cell_info.groupby(['patient_id', 'cluster_id'])['is_hyperdiploid'].sum()
            .rename('n_cell_hyperdiploid').reset_index(),
        how='left')

    return clone_summary, cell_info, cl_adatas



def load_cells(project_dir, cells):
    """ Copy number of the given cells, reloaded from the per patient 10x files. """
    adatas = []
    for patient_id, patient_cells in cells.set_index('cell_id').groupby('patient_id'):
        adata = ad.read_h5ad(f'{project_dir}/data/tenx_cnv/{STUDY}/cnv/{patient_id}.h5ad')
        adata = adata[patient_cells.index].copy()
        for column in ['hyperdiploid_gained_chromosomes', 'fraction_hyperdiploid_diff']:
            adata.obs[column] = patient_cells[column]
        adatas.append(adata)

    cells_adata = ad.concat(adatas, merge='same')

    # Blacklisted bins differ by patient, so concat drops is_blacklist; exclude a bin
    # blacklisted in any of these patients
    cells_adata.var['is_blacklist'] = pd.concat([a.var['is_blacklist'] for a in adatas], axis=1).any(axis=1)
    cells_adata = cells_adata[:, cells_adata.var['gc'].notnull() & ~cells_adata.var['is_blacklist']].copy()

    return cells_adata


def plot_cell_specific_cells(cell_specific_adata):
    """ Total copy number profile of each cell specific hyperdiploid cell, as for the DLP rare
    hyperdiploid cells in rare_hyperdiploid.py. """
    plot_obs = cell_specific_adata.obs.sort_values(['patient_id', 'cell_order'])

    fig, axes = mmdlp.plots.plot_cell_tcn_grid(
        [(cell_specific_adata, cell_id, f'{patient_id}, {cell_id}') for cell_id, patient_id in plot_obs['patient_id'].items()])

    _common.savefig(fig, 'figures/cnevents/cell_specific_hyperdiploid_cells_10x.svg', format='svg', bbox_inches='tight')



def call_dlp(project_dir):
    """ Per patient hyperdiploid status of the DLP NDMM patients, see call_dlp_cells. """
    dlp_clone_info, dlp_cell_summary = _hyperdiploid.call_dlp_cells(project_dir, stages=['NDMM'])
    return summarize_patients(dlp_clone_info, dlp_cell_summary)


def plot_hyperdiploid_fraction(dlp_patient_summary, patient_summary):
    """ Fraction of patients with hyperdiploidy in all clones (ancestral), only some clones
    (clone specific), or only in cells outside any hyperdiploid clone (cell specific), DLP vs
    10x CNV. """
    plot_data = pd.DataFrame({
        'DLP': dlp_patient_summary['hyperdiploid_status'].value_counts(),
        '10X CNV': patient_summary['hyperdiploid_status'].value_counts(),
    }).T.reindex(columns=['clonal', 'subclonal', 'cell_specific', 'none'], fill_value=0)
    plot_data = plot_data.div(plot_data.sum(axis=1), axis=0)
    print(plot_data.to_string())

    fig, ax = plt.subplots(figsize=(1.25, 3), dpi=150)
    ax.bar(plot_data.index, plot_data['clonal'], width=0.8, color='#c8413b', label='Ancestral')
    ax.bar(plot_data.index, plot_data['subclonal'], bottom=plot_data['clonal'], width=0.8, color='#e8893a', label='Clone\nspecific')
    ax.bar(
        plot_data.index, plot_data['cell_specific'], bottom=plot_data['clonal'] + plot_data['subclonal'],
        width=0.8, color='#f2c75c', label='Cell\nspecific')
    ax.set_ylim(0, 1)
    ax.set_ylabel('Proportion')
    ax.set_title('Fraction of Samples\nwith Hyperdiploidy', fontweight='bold')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
    sns.despine()

    _common.savefig(fig, 'figures/cnevents/hyperdiploid_fraction_dlp_10x.svg', bbox_inches='tight')


def plot_clone_heatmap(cl_adatas, patient_id):
    """ Clone total CN for one 10x patient, hyperdiploid clones marked with *. """
    cl_adata = cl_adatas[patient_id]
    cl_adata = cl_adata[:, cl_adata.var['gc'].notnull() & ~cl_adata.var['is_blacklist']].copy()
    cl_adata = cl_adata[cl_adata.obs['cluster_size'] >= MIN_CLONE_SIZE].copy()

    fig = mmdlp.plots.plot_clone_cn_heatmap(cl_adata, f'Patient {patient_id}, clone copy number', mark_hyperdiploid=True)

    _common.savefig(fig, f'figures/bespoke/hyperdiploid/{patient_id}_clones.svg', format='svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])
    project_dir = _common.project_dir()

    # 10x CNV is aligned to GRCh38. Set before anything else, as in the notebook, so it also
    # applies to the DLP calls below.
    scgenome.refgenome.set_genome_version('grch38')

    clone_summary, cell_info, cl_adatas = call_tenx(project_dir)
    cell_summary = annotate_cell_specific(cell_info, clone_summary)
    patient_summary = summarize_patients(clone_summary, cell_summary)
    print('10x CNV:')
    print(patient_summary.sort_values(['hyperdiploid_status', 'fraction_hyperdiploid_cells']).to_string())

    # Cell specific hyperdiploid cells, in patients with no hyperdiploid clones
    no_clone_patient_ids = patient_summary.query('n_hyperdiploid_clones == 0').index
    candidate_cells = cell_summary[
        cell_summary['is_hyperdiploid_outside_clones'] &
        cell_summary['patient_id'].isin(no_clone_patient_ids)]
    cell_specific_adata = load_cells(project_dir, candidate_cells[candidate_cells['is_cell_specific']])
    plot_cell_specific_cells(cell_specific_adata)

    dlp_patient_summary = call_dlp(project_dir)
    print('DLP:')
    print(dlp_patient_summary.sort_values(['hyperdiploid_status', 'fraction_hyperdiploid_cells']).to_string())

    plot_hyperdiploid_fraction(dlp_patient_summary, patient_summary)

    for patient_id in CLONE_HEATMAP_PATIENTS:
        plot_clone_heatmap(cl_adatas, patient_id)


if __name__ == '__main__':
    main()
