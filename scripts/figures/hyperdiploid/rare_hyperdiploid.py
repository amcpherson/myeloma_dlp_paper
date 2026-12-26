#!/usr/bin/env python
"""Hyperdiploidy in the DLP cohort: rare hyperdiploid cells and clone heatmaps.

Replaces notebooks/cn_events/hyperdiploid_heterogeneity.md. The notebook's
clone heatmap was rerun by hand for each patient; here it loops over
CLONE_HEATMAP_PATIENTS. The unsaved TCN + ASCN version of the rare cell
figure is left out.

Writes:
    figures/cnevents/rare_hyperdiploid_cells.svg                 Supp Fig 4A
    figures/bespoke/hyperdiploid/{patient_id}_clones.svg         Fig 1
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402
import _hyperdiploid  # noqa: E402

import warnings  # noqa: E402

import anndata as ad  # noqa: E402
import pandas as pd  # noqa: E402

import mmdlp.patientdata  # noqa: E402
import mmdlp.hyperdiploid  # noqa: E402
import mmdlp.plots  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

# DLP patients whose clone heatmaps are in Fig 1: 1D, 1E and 1F.
CLONE_HEATMAP_PATIENTS = ['89588', '89016', 'P01-066']

# Bins left out of the clone heatmaps, in 500 kb bins, see shared_valid_bins: runs of fewer
# than MIN_VALID_RUN valid bins, and GAP_MARGIN bins either side of MIN_GAP or more invalid ones.
MIN_VALID_RUN = 4
MIN_GAP = 5
GAP_MARGIN = 2

def load_hyperdiploid_calls(project_dir):
    """Cell counts and hyperdiploid cell calls per patient, without problem cells."""
    patient_info = pd.read_csv(_common.repo_path('metadata/tables/patient_info.csv'))
    problematic_cells = pd.read_csv(_common.repo_path('annotation/dlp/problem_cells.csv'))

    patient_ids = patient_info['isabl_patient_id'].unique()

    cell_info = []

    for patient_id in patient_ids:
        signals_filename = f'{project_dir}/data/dlp/signals/signals_{patient_id}.h5'
        adata = ad.read_h5ad(signals_filename)

        adata = adata[~adata.obs.index.isin(problematic_cells['cell_id'].values)].copy()

        cell_info.append(adata.obs)

    cell_info = pd.concat(cell_info).reset_index()

    hy_counts = cell_info.groupby('patient_id').size().rename('cell_count').to_frame()

    hyperdiploid_calls = pd.read_csv(f'{project_dir}/data/dlp/cn_events/hyperdiploid_calls.csv')

    hyperdiploid_calls = hyperdiploid_calls[~hyperdiploid_calls['cell_id'].isin(problematic_cells['cell_id'].values)]

    hy = hyperdiploid_calls[hyperdiploid_calls['is_hyperdiploid']]
    hy_counts['hyperdiploid_count'] = hy.groupby('patient_id')['is_hyperdiploid'].sum().reindex(hy_counts.index, fill_value=0)
    hy_counts['hyperdiploid_fraction'] = hy_counts['hyperdiploid_count'] / hy_counts['cell_count']

    return hy_counts, hy


def cell_specific_hyperdiploid_cells(project_dir):
    """Cell specific hyperdiploid cells in patients with no hyperdiploid clone.

    The same calls as the text and Fig 1H: _hyperdiploid.call_dlp_cells over every stage.
    A cell called hyperdiploid counts only if it is outside any hyperdiploid clone and most of
    its differences from the closest non hyperdiploid clone are hyperdiploid gains, which
    leaves out noisy cells whose gains are a small part of genome wide changes.
    """
    clone_info, cell_summary = _hyperdiploid.call_dlp_cells(project_dir)
    patient_summary = mmdlp.hyperdiploid.summarize_patients(clone_info, cell_summary)
    print(patient_summary.to_string())

    patient_ids = patient_summary.index[patient_summary['hyperdiploid_status'] == 'cell_specific']
    return cell_summary[cell_summary['is_cell_specific'] & cell_summary['patient_id'].isin(patient_ids)]


def plot_rare_hyperdiploid_cells(project_dir, hy):
    """Total CN profile of every cell specific hyperdiploid cell."""
    cells_to_plot = []

    for patient_id in sorted(hy['patient_id'].unique()):
        signals_filename = f'{project_dir}/data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5'

        adata = ad.read_h5ad(signals_filename)
        adata = adata[:, adata.var['has_allele_cn']].copy()

        for cell_id in hy.loc[hy['patient_id'] == patient_id, 'cell_id'].values:
            cells_to_plot.append((patient_id, cell_id, adata))

    fig, axes = mmdlp.plots.plot_cell_tcn_grid(
        [(adata, cell_id, f'{patient_id}, {cell_id}') for patient_id, cell_id, adata in cells_to_plot])

    _common.savefig(fig, 'figures/cnevents/rare_hyperdiploid_cells.svg', format='svg', bbox_inches='tight')


def shared_valid_bins(cl_adatas):
    """Bins to show in the clone heatmaps, the same for every patient.

    A bin is valid if it has GC and is not blacklisted, as in the 10x heatmap of Fig 1G, in
    every patient; both differ between patients. That leaves a few poorly mapped bins in and
    around the centromeres, and those of chromosome 9 look deleted in every clone of every
    patient. So short isolated runs of valid bins are dropped, then the bins beside long gaps.
    """
    cl_adatas = list(cl_adatas)
    chrom = cl_adatas[0].var['chr'].astype(str)
    is_valid = pd.concat(
        [a.var['gc'].notnull() & ~a.var['is_blacklist'].astype(bool) for a in cl_adatas], axis=1).all(axis=1)

    def run_length(mask):
        run = ((mask != mask.shift()) | (chrom != chrom.shift())).cumsum()
        return run.groupby(run).transform('size')

    is_valid &= run_length(is_valid) >= MIN_VALID_RUN
    is_gap = ~is_valid & (run_length(is_valid) >= MIN_GAP)
    near_gap = is_gap.astype(int).groupby(chrom).transform(
        lambda x: x.rolling(2 * GAP_MARGIN + 1, center=True, min_periods=1).max()).astype(bool)

    return is_valid.index[is_valid & ~near_gap]


def plot_clone_heatmap(patient_id, cl_adata):
    """Clone total CN, hyperdiploid chromosomes labelled, with clone sizes."""
    fig = mmdlp.plots.plot_clone_cn_heatmap(cl_adata, f'Patient {patient_id}, clone copy number')

    _common.savefig(fig, f'figures/bespoke/hyperdiploid/{patient_id}_clones.svg', format='svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])
    project_dir = _common.project_dir()

    hy_counts, _ = load_hyperdiploid_calls(project_dir)
    print(hy_counts.sort_values('hyperdiploid_fraction').to_string())

    hy = cell_specific_hyperdiploid_cells(project_dir)
    print(hy.groupby('patient_id').size().to_string())
    plot_rare_hyperdiploid_cells(project_dir, hy)

    cl_adatas = {p: mmdlp.patientdata.PatientData(p).cl_adata for p in CLONE_HEATMAP_PATIENTS}
    valid_bins = shared_valid_bins(cl_adatas.values())
    for patient_id, cl_adata in cl_adatas.items():
        plot_clone_heatmap(patient_id, cl_adata[:, valid_bins].copy())


if __name__ == '__main__':
    main()
