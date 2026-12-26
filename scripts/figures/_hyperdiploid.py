"""DLP hyperdiploid calls shared by the figure scripts: Fig 1B, Fig 1H and Supp Fig 4A.

The calling itself is in mmdlp.hyperdiploid; this reads the DLP inputs and applies it.
"""

import pandas as pd

import _common
import mmdlp.cnchanges
import mmdlp.cohort
import mmdlp.hyperdiploid
import mmdlp.patientdata


def call_dlp_cells(project_dir, stages=None):
    """ DLP clone and cell hyperdiploid calls, made in the same way as for the 10x data.

    Total rather than allele specific copy number, as for the DLP cell calls (see
    classify_hyperdiploid.md). DLP cell calls come from the pipeline (hyperdiploid_calls.csv),
    which holds every cell. Problem cells and WGD cells are removed here, WGD cells as their
    doubled genome reads as gains of every chromosome. Returns the clone info and the cell
    summary from annotate_cell_specific, for patients at the given stages (default all).
    """
    patient_info = pd.read_csv(_common.repo_path('metadata/tables/patient_info.csv'))
    if stages is not None:
        patient_info = patient_info[patient_info['stage'].isin(stages)]
    problematic_cells = pd.read_csv(_common.repo_path('annotation/dlp/problem_cells.csv'))

    cn_events_dir = f'{project_dir}/data/dlp/cn_events'
    wgd_cells = pd.read_csv(f'{cn_events_dir}/wgd_cells.csv').query('is_wgd')

    dlp_cell_calls = pd.read_csv(f'{cn_events_dir}/hyperdiploid_calls.csv', dtype={'patient_id': str})
    dlp_cell_calls = mmdlp.cohort.filter_cells(
        dlp_cell_calls,
        problematic_cell_ids=problematic_cells['cell_id'].values,
        wgd_cell_ids=wgd_cells['cell_id'].values)

    dlp_clone_info = []
    dlp_cell_clones = []

    for patient_id in patient_info['isabl_patient_id'].unique():
        patient_data = mmdlp.patientdata.PatientData(patient_id)
        cl_adata = patient_data.cl_adata
        cl_adata = mmdlp.cnchanges.classify_hyperdiploid(cl_adata, allele_specific=False)
        cl_adata.obs['patient_id'] = patient_id

        dlp_clone_info.append(cl_adata.obs.rename_axis('cluster_id'))

        # Cell to clone assignment, from the same column cl_adata aggregates over, and the
        # comparison of hyperdiploid cells to the closest non hyperdiploid clone
        adata = patient_data.adata
        cluster_col = 'reassigned' if 'reassigned' in adata.obs.columns else 'phertilizer_cluster'
        hyperdiploid_cell_ids = adata.obs.index[adata.obs.index.isin(
            dlp_cell_calls.query('is_hyperdiploid')['cell_id'])]
        comparison = mmdlp.hyperdiploid.compare_to_reference_clones(adata, cl_adata, hyperdiploid_cell_ids)
        dlp_cell_clones.append(
            adata.obs[[cluster_col]].rename(columns={cluster_col: 'cluster_id'})
                .rename_axis('cell_id').join(comparison).reset_index())

    dlp_clone_info = pd.concat(dlp_clone_info).reset_index()
    dlp_clone_info['is_hyperdiploid'] = dlp_clone_info['is_hyperdiploid'].astype(bool)
    dlp_clone_info['cluster_id'] = dlp_clone_info['cluster_id'].astype(str)

    dlp_cell_clones = pd.concat(dlp_cell_clones)
    dlp_cell_clones['cluster_id'] = dlp_cell_clones['cluster_id'].astype(str)

    dlp_cell_info = dlp_cell_calls.merge(dlp_cell_clones)
    dlp_cell_info['is_hyperdiploid'] = dlp_cell_info['is_hyperdiploid'].astype(bool)

    dlp_cell_summary = mmdlp.hyperdiploid.annotate_cell_specific(dlp_cell_info, dlp_clone_info)

    return dlp_clone_info, dlp_cell_summary
