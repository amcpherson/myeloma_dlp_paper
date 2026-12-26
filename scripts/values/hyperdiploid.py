"""Hyperdiploidy and WGD: Results 'Multiple myeloma single cell WGS profile', Fig 1D-H,
Supp Fig 4.

Patient hyperdiploid status uses the calls behind Fig 1H (hyperdiploid/hyperdiploid_10x.py):
clonal if every clone of at least 5 cells is hyperdiploid, subclonal if some are, cell
specific if none are but a cell outside them is hyperdiploid and mostly differs from its
nearest non hyperdiploid clone by hyperdiploid gains.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import _values as V

SECTION = 'hyperdiploid'

PARTS = ['compute_dlp', 'compute_wgd', 'compute_tenx', 'compute_tenx_wgd']

# A patient's WGD cells are a subclone if there are more than this many, as for the
# cell specific threshold used throughout (events in 5 or fewer cells are cell specific)
MAX_CELL_SPECIFIC_CELLS = 5

# 10x patients whose WGD cells form a subclone, i.e. share a CN profile. Judged by eye from the
# candidates (notebooks/cn_events/wgd_candidates_AL.md), not by a cell count cutoff; AL_40 and
# AL_76 are borderline and are counted as cell specific
TENX_WGD_SUBCLONAL = ['AL_67']


def dlp_hyperdiploid_status(hy10x, patient_ids):
    """hyperdiploid_10x.call_dlp, over the given patients rather than NDMM only."""
    import mmdlp.cnchanges
    import mmdlp.cohort
    import mmdlp.patientdata

    cn_events_dir = f'{V.project_dir()}/data/dlp/cn_events'
    problematic_cells = V.problem_cells()
    wgd_cells = pd.read_csv(f'{cn_events_dir}/wgd_cells.csv').query('is_wgd')
    cell_calls = pd.read_csv(f'{cn_events_dir}/hyperdiploid_calls.csv', dtype={'patient_id': str})
    cell_calls = mmdlp.cohort.filter_cells(
        cell_calls,
        problematic_cell_ids=problematic_cells['cell_id'].values,
        wgd_cell_ids=wgd_cells['cell_id'].values)

    clone_info = []
    cell_clones = []
    for patient_id in patient_ids:
        patient_data = mmdlp.patientdata.PatientData(patient_id)
        cl_adata = mmdlp.cnchanges.classify_hyperdiploid(patient_data.cl_adata, allele_specific=False)
        cl_adata.obs['patient_id'] = patient_id
        clone_info.append(cl_adata.obs.rename_axis('cluster_id'))

        adata = patient_data.adata
        cluster_col = 'reassigned' if 'reassigned' in adata.obs.columns else 'phertilizer_cluster'
        hyperdiploid_cell_ids = adata.obs.index[adata.obs.index.isin(cell_calls.query('is_hyperdiploid')['cell_id'])]
        comparison = hy10x.compare_to_reference_clones(adata, cl_adata, hyperdiploid_cell_ids)
        cell_clones.append(
            adata.obs[[cluster_col]].rename(columns={cluster_col: 'cluster_id'})
                .rename_axis('cell_id').join(comparison).reset_index())

    clone_info = pd.concat(clone_info).reset_index()
    clone_info['is_hyperdiploid'] = clone_info['is_hyperdiploid'].astype(bool)
    clone_info['cluster_id'] = clone_info['cluster_id'].astype(str)
    cell_clones = pd.concat(cell_clones)
    cell_clones['cluster_id'] = cell_clones['cluster_id'].astype(str)

    cell_info = cell_calls.merge(cell_clones)
    cell_info['is_hyperdiploid'] = cell_info['is_hyperdiploid'].astype(bool)
    cell_summary = hy10x.annotate_cell_specific(cell_info, clone_info)
    return hy10x.summarize_patients(clone_info, cell_summary), clone_info, cell_info


def patients_by_status(summary):
    return {status: sorted(summary.index[summary['hyperdiploid_status'] == status]) for status in
            ['clonal', 'subclonal', 'cell_specific', 'none']}


def compute_dlp(report):
    hy10x = V.figure_module('hyperdiploid.hyperdiploid_10x')
    info = V.patient_info()
    stage = info.set_index('patient_id')['stage']
    source_dlp = 'hyperdiploid_10x.py status calls, extended to all DLP patients'

    # DLP, every patient
    summary, clone_info, cell_info = dlp_hyperdiploid_status(hy10x, info['patient_id'].tolist())
    by_status = patients_by_status(summary)
    note_all = '; '.join(f'{k}: {", ".join(v) or "none"}' for k, v in by_status.items())
    report.add('hy.n_ancestral', 'tumours with large ancestral hyperdiploid populations', 7, len(by_status['clonal']),
               location='Results, cohort; Fig 1D', source=source_dlp, note=note_all)
    report.add('hy.n_subclonal', 'tumours with small hyperdiploid subclones', 5, len(by_status['subclonal']),
               location='Results, cohort; Fig 1E-F', source=source_dlp)
    report.add('hy.n_cell_specific', 'tumours with 1-2 hyperdiploid cells', 3, len(by_status['cell_specific']),
               location='Results, cohort; Supp Fig 4A', source=source_dlp,
               note='cell specific hyperdiploid cells per patient: ' + ', '.join(
                   f'{p} {int(summary.loc[p, "n_cell_specific_hyperdiploid_cells"])}' for p in by_status['cell_specific']))

    n_cells_specific = [int(summary.loc[p, 'n_cell_specific_hyperdiploid_cells']) for p in by_status['cell_specific']]
    report.add('hy.cell_specific_range', 'hyperdiploid cells in each tumour with cell specific hyperdiploidy', '1-2',
               f'{min(n_cells_specific)}-{max(n_cells_specific)}', location='Results, cohort; Supp Fig 4A', source=source_dlp,
               status='match' if (min(n_cells_specific), max(n_cells_specific)) == (1, 2) else 'differs',
               note=', '.join(f'{p} {n}' for p, n in zip(by_status['cell_specific'], n_cells_specific)))

    # Supp Fig 4A plots the cell specific hyperdiploid cells of patients with no hyperdiploid clone
    rare = V.figure_module('hyperdiploid.rare_hyperdiploid')
    shown = rare.cell_specific_hyperdiploid_cells(V.project_dir()).groupby('patient_id').size()
    report.add('hy.supp_fig_4a_patients', 'patients whose cell specific hyperdiploid cells are shown in Supp Fig 4A', None,
               ', '.join(f'{p} ({int(n)})' for p, n in shown.items()),
               location='Supp Fig 4A', source='rare_hyperdiploid.py', note='hyperdiploid cells in brackets')

    # NDMM only, as plotted in Fig 1H
    ndmm = summary[summary.index.map(stage) == 'NDMM']
    fractions = ndmm['hyperdiploid_status'].value_counts(normalize=True)
    report.add('hy.fig1h_dlp', 'Fig 1H, DLP NDMM: fraction clonal / subclonal / cell specific', None,
               ' / '.join(f'{fractions.get(s, 0):.2f}' for s in ['clonal', 'subclonal', 'cell_specific']),
               location='Fig 1H', source='hyperdiploid_10x.py call_dlp')

    # Hyperdiploid clones quoted for 89016 and P01-066
    for patient_id, quoted_cells, quoted_ccf in [('89016', 22, 0.03), ('P01-066', 50, 0.07)]:
        clones = clone_info[clone_info['patient_id'] == patient_id]
        hy_clones = clones[clones['is_hyperdiploid']]
        n_cells = int(hy_clones['cluster_size'].sum())
        ccf = n_cells / clones['cluster_size'].sum()
        clone_note = 'hyperdiploid clones ' + ', '.join(f'{r.cluster_id} ({r.cluster_size} cells)' for r in hy_clones.itertuples())
        report.add(f'hy.{patient_id}_hy_clone_cells', f'{patient_id} hyperdiploid clone size (cells)', quoted_cells, n_cells,
                   location='Results, cohort; Fig 1E-F', source='PatientData.cl_adata, classify_hyperdiploid', note=clone_note)
        report.add(f'hy.{patient_id}_hy_clone_ccf', f'{patient_id} hyperdiploid clone CCF', quoted_ccf, ccf,
                   location='Results, cohort; Fig 1E-F', source='cluster_size over all clone cells')


def compute_tenx(report):
    hy10x = V.figure_module('hyperdiploid.hyperdiploid_10x')
    results = V.map_tenx_patients('hyperdiploid.hyperdiploid_10x', 'call_tenx')
    clone_summary = pd.concat([r[0] for r in results], ignore_index=True)
    tenx_cell_info = pd.concat([r[1] for r in results], ignore_index=True)
    cell_summary = hy10x.annotate_cell_specific(tenx_cell_info, clone_summary)
    tenx_summary = hy10x.summarize_patients(clone_summary, cell_summary)
    tenx_status = patients_by_status(tenx_summary)
    n_tenx = len(tenx_summary)
    report.add('hy.tenx_n_patients', '10x patients with hyperdiploid status', 66, n_tenx,
               location='Results, cohort', source='hyperdiploid_10x.py call_tenx')
    report.add('hy.tenx_subclonal', '10x patients with clone specific hyperdiploidy', 3, len(tenx_status['subclonal']),
               location='Results, cohort; Fig 1G-H', source='hyperdiploid_10x.py', note=', '.join(tenx_status['subclonal']))
    report.add('hy.tenx_cell_specific', '10x patients with cell specific hyperdiploidy', 5, len(tenx_status['cell_specific']),
               location='Results, cohort; Supp Fig 4B', source='hyperdiploid_10x.py', note=', '.join(tenx_status['cell_specific']))
    report.add('hy.tenx_clonal', '10x patients with ancestral hyperdiploidy', None, len(tenx_status['clonal']),
               location='Fig 1H', source='hyperdiploid_10x.py')


def compute_wgd(report):
    info = V.patient_info()
    stage = info.set_index('patient_id')['stage']
    # WGD cells in DLP: problem cells removed
    wgd = V.cn_events_table('wgd_cells.csv').query('is_wgd')
    wgd = wgd[~wgd['cell_id'].isin(V.problem_cells()['cell_id'])]
    cells = V.cn_events_table('cell_event_counts.csv')
    cells = cells[~cells['cell_id'].isin(V.problem_cells()['cell_id'])]
    n_wgd = wgd.groupby('patient_id').size()
    n_cells = cells.groupby('patient_id').size()
    wgd_patients = pd.DataFrame({'n_wgd': n_wgd, 'n_cells': n_cells}).fillna(0).astype(int)
    wgd_patients['stage'] = wgd_patients.index.map(stage)
    wgd_patients = wgd_patients[wgd_patients['n_wgd'] > 0]
    wgd_note = ', '.join(f'{p} {r.n_wgd}/{r.n_cells}' for p, r in wgd_patients.iterrows())

    ndmm_wgd = wgd_patients[wgd_patients['stage'] == 'NDMM']
    ndmm_cell_specific = sorted(ndmm_wgd.index[ndmm_wgd['n_wgd'] <= MAX_CELL_SPECIFIC_CELLS])
    ndmm_subclonal = sorted(ndmm_wgd.index[ndmm_wgd['n_wgd'] > MAX_CELL_SPECIFIC_CELLS])
    report.add('wgd.ndmm_cell_specific', 'NDMM patients with WGD in individual cells', 3, len(ndmm_cell_specific),
               location='Results, cohort', source='data/dlp/cn_events/wgd_cells.csv, problem cells removed',
               note=f'{", ".join(ndmm_cell_specific)}; WGD/analysed cells: {wgd_note}')
    report.add('wgd.ndmm_subclonal', 'NDMM patients with a WGD subclone', ['P01-066'], ndmm_subclonal,
               location='Results, cohort', source='wgd_cells.csv')
    p01 = wgd_patients.loc['P01-066'] if 'P01-066' in wgd_patients.index else None
    report.add('wgd.p01066_n_cells', 'P01-066 WGD cells', 36, int(p01['n_wgd']) if p01 is not None else 0,
               location='Results, cohort', source='wgd_cells.csv')
    report.add('wgd.p01066_fraction', 'P01-066 WGD cells as a fraction of cells', 0.048,
               p01['n_wgd'] / p01['n_cells'] if p01 is not None else 0, location='Results, cohort',
               source='wgd_cells.csv over analysed cells (cell_event_counts.csv, problem cells removed)')
    rrmm = info.loc[info['stage'] == 'RRMM', 'patient_id']
    report.add('wgd.rrmm', 'RRMM patients with cell specific WGD', 2, int(rrmm.isin(wgd_patients.index).sum()),
               location='Results, cohort', source='wgd_cells.csv')


def compute_tenx_wgd(report):
    # WGD cells of the 10x diagnosis samples: candidates of the tenx_cnv wgd_candidates rule that
    # pass QC and are not better explained as doublets of two clones
    columns = ['patient_id', 'description', 'is_filtered', 'is_normal', 'is_candidate', 'doubling_class']
    files = sorted(Path(f'{V.project_dir()}/data/tenx_cnv/avet_loiseau/wgd_candidates').glob('cells_*.csv.gz'))
    cells = pd.concat([pd.read_csv(f, usecols=columns) for f in files])
    cells = cells[(cells['description'] == 'Diagnosis') & ~cells['is_filtered'] & ~cells['is_normal']]
    wgd = cells[cells['is_candidate'] & (cells['doubling_class'] != 'two_clone_mixture')]
    n_wgd = wgd.groupby('patient_id').size()
    fraction = n_wgd / cells.groupby('patient_id').size().reindex(n_wgd.index)
    subclonal = n_wgd.index.isin(TENX_WGD_SUBCLONAL)
    source = 'data/tenx_cnv/avet_loiseau/wgd_candidates'
    report.add('wgd.tenx_cell_specific', '10x NDMM patients with cell specific WGD', 11, int((~subclonal).sum()),
               location='Results, cohort', source=source,
               note='WGD cells per patient: ' + ', '.join(f'{p} {n}' for p, n in n_wgd[~subclonal].items())
                    + '. AL_40 and AL_76 are borderline subclones')
    report.add('wgd.tenx_subclonal', '10x NDMM patients with subclonal WGD', 1, int(subclonal.sum()),
               location='Results, cohort', source=source,
               note=', '.join(f'{p} {n_wgd[p]} cells ({fraction[p]:.1%})' for p in n_wgd.index[subclonal]))
