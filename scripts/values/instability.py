"""Hallmarks of genomic instability and outcome: Results 'Genomic instability in multiple
myeloma', Fig 7, Supp Fig 9.

Outlier cells follow cnevents/outlier_cells.py (Fig 7B), clone level compound events
cnevents/overlapping_clone_events.py (Supp Fig 9, MEDICC2 events), and the outcome tests
cnevents/clone_cell_events.py (Fig 7E).
"""

import pandas as pd

import _values as V

SECTION = 'instability'

COMPOUND_REGIONS = ['arm', 'segment']


def compute(report):
    info = V.patient_info()
    stage = info.set_index('patient_id')['stage']

    # Outlier cells, Fig 7B
    oc = V.figure_module('cnevents.outlier_cells')
    oc_info = oc.load_patient_info()
    oc_info['patient_id'] = oc_info['patient_id'].astype(str)
    mm_ids = oc_info.loc[oc_info['stage'].isin(V.MM_STAGES), 'patient_id']
    cell_event_counts, _ = oc.load_cell_event_counts(V.project_dir())
    cell_event_counts['patient_id'] = cell_event_counts['patient_id'].astype(str)
    n_outliers = cell_event_counts.groupby('patient_id')['is_outlier'].sum().reindex(mm_ids, fill_value=0).astype(int)
    with_outliers = n_outliers[n_outliers > 0]
    source = 'outlier_cells.py (Fig 7B), problem cells removed'
    report.add('inst.outlier_patients', 'patients with outlier cells', '7 of 14', f'{len(with_outliers)} of {len(n_outliers)}',
               location='Results, instability; Fig 7B', source=source,
               status='match' if (len(with_outliers), len(n_outliers)) == (7, 14) else 'differs',
               note=', '.join(f'{p} {n}' for p, n in n_outliers.sort_values(ascending=False).items()))
    overlap = cell_event_counts[cell_event_counts['is_outlier']]
    report.add('inst.outlier_wgd_overlap', 'outlier cells that are also WGD cells (comments on Fig 3B and R25-C42)', None,
               f'{int(overlap["is_wgd"].sum())} of {len(overlap)}', location='Results, instability; Fig 7A', source=source,
               note='WGD outliers per patient: ' + ', '.join(f'{p} {n}' for p, n in overlap.loc[overlap['is_wgd']].groupby('patient_id').size().items())
                    + '; 65228: ' + ', '.join(f'{"-".join(r.cell_id.split("-")[-2:])} {"WGD" if r.is_wgd else "not WGD"}'
                                              for r in overlap[overlap['patient_id'] == '65228'].itertuples()))
    report.add('inst.outliers_per_patient', 'outlier cells per patient with any', '1-5',
               f'{with_outliers.min()}-{with_outliers.max()}', location='Results, instability', source=source,
               status='match' if (with_outliers.min(), with_outliers.max()) == (1, 5) else 'differs')
    report.add('inst.65228_outliers', '65228 outlier cells', 5, int(n_outliers.get('65228', 0)),
               location='Results, instability; Fig 7A', source=source)

    # Clone level compound events, Supp Fig 9
    oce = V.figure_module('cnevents.overlapping_clone_events')
    oce_info = oce.load_patient_info()
    # Supp Fig 9B and the text count NDMM and RRMM patients only
    oce_ids = oce_info.loc[oce_info['stage'].isin(V.MM_STAGES), 'patient_id'].astype(str).values
    events = oce.load_all_events(V.project_dir(), oce_ids)
    events['patient_id'] = events['patient_id'].astype(str)
    no_clone_events = sorted(set(oce_ids) - set(events['patient_id']))
    clone_events = V.cn_events_table('cohort_clone_cn_events.csv')
    clone_events = clone_events[(clone_events['allele'] != 'state') & (clone_events['chr'] != 'Y') &
                                (clone_events['end'] - clone_events['start'] >= 15e6)]
    n_clone_events = clone_events.groupby('patient_id').size()
    compound = events[events['is_overlapping']]
    compound_patients = sorted(compound['patient_id'].unique())
    compound_arm_segment = compound[compound['region_simplified'].isin(COMPOUND_REGIONS)]
    arm_segment_counts = compound_arm_segment.groupby('patient_id').size()
    source = 'overlapping_clone_events.py, MEDICC2 clone events (Supp Fig 9)'
    report.add('inst.compound_patients', 'NDMM and RRMM patients with ancestral or clone specific compound events', '8 of 15',
               f'{len(compound_patients)} of {len(oce_ids)}',
               location='Results, instability; Supp Fig 9', source=source,
               note=f'{", ".join(compound_patients)}; no clone level copy number changes in the MEDICC2 input, so no events: '
                    + (', '.join(f'{p} ({n_clone_events.get(p, 0)} clone level allele events of >= 15 Mb)' for p in no_clone_events) or 'none'))
    report.add('inst.compound_arm_segment_patients', 'NDMM and RRMM patients with compound arm or segment events', 7, len(arm_segment_counts),
               location='Results, instability; Supp Fig 9', source=source,
               note=', '.join(f'{p} {n}' for p, n in arm_segment_counts.items()))

    # Outcome groups and tests, Fig 7E
    cce = V.figure_module('cnevents.clone_cell_events')
    cce_info = cce.load_patient_info()
    cce_info['patient_id'] = cce_info['patient_id'].astype(str)
    patient_ids = cce_info['patient_id'].unique().tolist()
    cell_events, cell_counts, outlier_cells, wgd_cells, problem, _ = cce.load_events(V.project_dir(), patient_ids)
    for table in (cell_events, cell_counts, outlier_cells, wgd_cells):
        table['patient_id'] = table['patient_id'].astype(str)
    event_rates, event_counts, analysed = cce.patient_features(
        V.project_dir(), cce_info, patient_ids, cell_events, cell_counts, outlier_cells, wgd_cells, problem)
    event_rates['patient_id'] = event_rates['patient_id'].astype(str)
    event_counts.index = event_counts.index.astype(str)
    analysed.index = analysed.index.astype(str)

    base = event_rates[event_rates['outcomes'].isin(['favorable', 'poor'])]
    base = base[base['PFS_time'].notnull()].copy()
    poor = base[base['outcomes'] == 'poor']
    favorable = base[base['outcomes'] == 'favorable']
    report.add('outcome.groups', 'non-progressing NDMM vs progressing NDMM plus RRMM', '7 vs 3 + 2',
               f'{len(favorable)} vs {int((poor["stage"] == "NDMM").sum())} + {int((poor["stage"] == "RRMM").sum())}',
               location='Results, instability; Fig 7E', source='clone_cell_events.py plot_progression',
               status='match' if (len(favorable), int((poor['stage'] == 'NDMM').sum()), int((poor['stage'] == 'RRMM').sum())) == (7, 3, 2) else 'differs',
               note=f'progressing: {", ".join(poor["patient_id"])}; not: {", ".join(favorable["patient_id"])}')

    all_cols = cce.MATRIX_COLS + cce.MATRIX_COLS2
    pq = cce.outcome_tests(base, all_cols, event_counts, analysed)
    significant = list(pq.index[pq['q'] < 0.05])
    quoted = ['compound_arm_gain', 'compound_arm_loss', 'compound_segment_gain', 'compound_segment_loss', 'outlier_cell_fraction']
    report.add('outcome.significant_features', 'features significantly associated with progression (q < 0.05)', quoted, significant,
               location='Results, instability; Fig 7E', source='clone_cell_events.py outcome_tests',
               note='q: ' + ', '.join(f'{c} {q:.3f}' for c, q in pq['q'].sort_values().head(8).items()))
    report.add('outcome.n_significant', 'number of significant features', 5, len(significant),
               location='Results, instability', source='clone_cell_events.py outcome_tests')
    report.add('outcome.test_method', 'test used for the outcome association',
               'Mann-Whitney U with BH (Results)', 'negative binomial / binomial GLM, exact permutation of the LR statistic, '
               'Mann-Whitney U for patient level features, BH over all (Methods, code)',
               location='Results vs Methods', source='clone_cell_events.py outcome_tests', status='differs')

    # Clone level compound arm or segment events by outcome group
    groups = {'progressing NDMM': poor.loc[poor['stage'] == 'NDMM', 'patient_id'],
              'RRMM': poor.loc[poor['stage'] == 'RRMM', 'patient_id'],
              'non-progressing NDMM': favorable['patient_id']}
    has_compound = {name: int(ids.isin(arm_segment_counts.index).sum()) for name, ids in groups.items()}
    report.add('outcome.compound_progressing', 'progressing NDMM patients with clone level compound arm/segment events', 3,
               has_compound['progressing NDMM'], location='Results, instability; Supp Fig 9B', source=source)
    report.add('outcome.compound_rrmm', 'RRMM patients with clone level compound arm/segment events', 2,
               has_compound['RRMM'], location='Results, instability; Supp Fig 9B', source=source)
    report.add('outcome.compound_non_progressing', 'non-progressing NDMM patients with clone level compound arm/segment events', 0,
               has_compound['non-progressing NDMM'], location='Results, instability; Supp Fig 9B', source=source,
               note='no clone level copy number changes in the MEDICC2 input: ' + (', '.join(p for p in groups['non-progressing NDMM'] if p in no_clone_events) or 'none')
                    + '; clone level allele events of >= 15 Mb there: '
                    + (', '.join(f'{p} {n_clone_events.get(p, 0)}' for p in groups['non-progressing NDMM'] if p in no_clone_events) or '-'))
    # WGD cells and unstable complex SVs by group
    poor_ids = set(poor['patient_id'])
    wgd_poor = int((poor['wgd_cell_count'] > 0).sum())
    wgd_fav = int((favorable['wgd_cell_count'] > 0).sum())
    report.add('outcome.wgd_progressing', 'progressing NDMM and RRMM patients with WGD cells', '4/5',
               f'{wgd_poor}/{len(poor)}', location='Results, instability', source='clone_cell_events.py patient_features',
               status='match' if (wgd_poor, len(poor), wgd_fav) == (4, 5, 0) else 'differs',
               note=f'non-progressing patients with WGD cells: {wgd_fav}; WGD cells: '
                    + ', '.join(f'{r.patient_id} {int(r.wgd_cell_count)}' for r in base.itertuples()))
    unstable_poor = int((poor['unstable_complex_sv'] > 0).sum())
    unstable_fav = int((favorable['unstable_complex_sv'] > 0).sum())
    report.add('outcome.unstable_sv_progressing', 'progressing NDMM and RRMM patients with unstable complex SVs', '2/5',
               f'{unstable_poor}/{len(poor)}', location='Results, instability', source='complex_sv_heterogeneity_summary.csv',
               status='match' if (unstable_poor, len(poor), unstable_fav) == (2, 5, 0) else 'differs',
               note=f'non-progressing patients with unstable complex SVs: {unstable_fav}')
