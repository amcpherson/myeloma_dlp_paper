"""Copy number drivers: Results 'Copy number drivers are repeatedly acquired throughout MM
evolution', Fig 3, Supp Fig 6, and the 1q sentence of the Discussion.
"""

import numpy as np
import pandas as pd
import scipy.stats

import _values as V

SECTION = 'cn_events'

PARTS = ['compute_1q', 'compute_tenx_1q', 'compute_cell_specific']


def classify_1q_patients(cell_info):
    """Per patient 1q status as in count_1q.py (Fig 3G): a clone has 1q gain if over 90% of
    its cells do; ancestral if every clone has it, clone specific if some do, cell specific if
    no clone has it but some cells do."""
    cell_info = cell_info.copy()
    cell_info['reassigned'] = cell_info['reassigned'].fillna('-1').astype(str)
    clone_data = cell_info.groupby(['patient_id', 'reassigned', '1q_gain_class']).size().unstack(fill_value=0)
    clone_data['is_gain'] = (1. - clone_data['none'] / clone_data.sum(axis=1)).round(2) > 0.9

    patients = cell_info.groupby(['patient_id', '1q_gain_class']).size().unstack(fill_value=0)
    patients['n_1q_cells'] = patients.drop(columns='none').sum(axis=1)
    patients['is_ancestral'] = clone_data.groupby('patient_id')['is_gain'].all()
    patients['is_clone_specific'] = clone_data.groupby('patient_id')['is_gain'].any() & ~patients['is_ancestral']
    patients['status'] = 'none'
    patients.loc[patients['n_1q_cells'] > 0, 'status'] = 'cell_specific'
    patients.loc[patients['is_clone_specific'], 'status'] = 'clone_specific'
    patients.loc[patients['is_ancestral'], 'status'] = 'ancestral'
    patients.index = patients.index.astype(str)
    return patients


def compute_1q(report):
    # 1q gain in the DLP cohort, Fig 3G
    count_1q = V.figure_module('cnevents.count_1q')
    patients_1q = classify_1q_patients(count_1q.load_cell_info(V.project_dir()))
    by_status = {s: sorted(patients_1q.index[patients_1q['status'] == s]) for s in
                 ['ancestral', 'clone_specific', 'cell_specific', 'none']}
    source = 'count_1q.py classification (Fig 3G)'
    status_note = '; '.join(f'{k}: {", ".join(v) or "none"}' for k, v in by_status.items())
    report.add('1q.n_cell_specific', 'additional patients with only cell specific 1q gain', 9, len(by_status['cell_specific']),
               location='Results, CN drivers; Fig 3G', source=source,
               note='1q cells per patient: ' + ', '.join(
                   f'{p} {int(patients_1q.loc[p, "n_1q_cells"])}' for p in by_status['cell_specific']))
    report.add('1q.n_none', 'patients without any cell with 1q gain', 5, len(by_status['none']),
               location='Results, CN drivers', source=source)
    report.add('1q.fraction_any_dlp', 'patients with at least one 1q gain cell, DLP (Discussion "77%")', 0.77,
               1 - len(by_status['none']) / len(patients_1q), location='Discussion', source=source)

    # Clone level 1q gain events from the event caller (Fig 3C counts these, NDMM only)
    events = V.cn_events_table('cohort_clone_cn_events.csv')
    gains_1q = events[(events['chr'] == '1') & (events['kind'] == 'gain') & (events['allele'] != 'state') &
                      ((events['region'] == 'q-arm') |
                       ((events['region'] == 'segment') & (events['end'] - events['start'] >= 15e6) & events['q_overlap']))]
    event_status = gains_1q.groupby('patient_id')['is_root'].any().map({True: 'ancestral', False: 'clone specific'})
    report.add('1q.clone_events', 'patients with clone level 1q gain events (arm, or segment of >= 15 Mb on 1q)', None,
               ', '.join(f'{p} {s}' for p, s in event_status.sort_index().items()),
               location='Results, CN drivers; Fig 3C', source='data/dlp/cn_events/cohort_clone_cn_events.csv',
               note='Fig 3C itself shows NDMM arm and chromosome events only')
    arm_1q = gains_1q[gains_1q['region'] == 'q-arm']
    segment_only = sorted(set(gains_1q['patient_id']) - set(arm_1q['patient_id']))
    report.add('1q.large_segment', 'patients whose clone level 1q gain is a large segment, not the arm', 1, len(segment_only),
               location='Results, CN drivers', source='cohort_clone_cn_events.csv', note=', '.join(segment_only))

    event_ancestral = sorted(event_status.index[event_status == 'ancestral'])
    event_clone = sorted(event_status.index[event_status == 'clone specific'])
    fig3g_note = (f'Fig 3G classification (over 90% of a clone\'s cells): {status_note}')
    report.add('1q.n_clonal', 'patients with 1q gain at the clone level', 8, len(event_status),
               location='Results, CN drivers; Fig 3C', source='cohort_clone_cn_events.csv', note=fig3g_note)
    report.add('1q.n_ancestral', 'patients with ancestral 1q gain', 4, len(event_ancestral),
               location='Results, CN drivers', source='cohort_clone_cn_events.csv', note=', '.join(event_ancestral)
               + f'; by the Fig 3G rule: {len(by_status["ancestral"])}')
    report.add('1q.n_clone_specific', 'patients with clone specific 1q gain', 4, len(event_clone),
               location='Results, CN drivers', source='cohort_clone_cn_events.csv', note=', '.join(event_clone)
               + f'; by the Fig 3G rule: {len(by_status["clone_specific"])}')

    report.add('1q.fig3g_rule', 'Fig 3G split of patients into clone specific and isolated 1q events', 'isolated: < 20% event prevalence (legend)',
               'clone level if > 90% of any clone\'s cells have the gain, else isolated (count_1q.py)', location='Fig 3G legend',
               source='count_1q.py plot_count_1q', status='differs')


def compute_tenx_1q(report):
    # 1q gain in the 10x cohort, Supp Fig 6
    count_1q_al = V.figure_module('cnevents.count_1q_AL')
    tenx = pd.concat(V.map_tenx_patients('cnevents.count_1q_AL', 'count_1q_classes')).fillna(0).astype(int)
    cols = count_1q_al.COLS_1Q
    fraction_1q = tenx[cols].sum(axis=1) / tenx[['none'] + cols].sum(axis=1)
    tenx_counts = {
        'clonal': int((fraction_1q >= 0.95).sum()),
        'subclonal': int(((fraction_1q >= 0.05) & (fraction_1q < 0.95)).sum()),
        'cell_specific': int(((fraction_1q > 0) & (fraction_1q < 0.05)).sum()),
        'none': int((fraction_1q == 0).sum()),
    }
    source = 'count_1q_AL.py (Supp Fig 6): clonal >= 95% of cells, subclonal 5-95%, low prevalence < 5%'
    report.add('1q.tenx_ancestral', '10x patients with ancestral 1q gain', 20, tenx_counts['clonal'],
               location='Results, CN drivers; Supp Fig 6', source=source)
    report.add('1q.tenx_clone_specific', '10x patients with clone specific 1q gain', 9, tenx_counts['subclonal'],
               location='Results, CN drivers; Supp Fig 6', source=source)
    report.add('1q.tenx_cell_specific', '10x patients with cell specific 1q gain', 27, tenx_counts['cell_specific'],
               location='Results, CN drivers; Supp Fig 6', source=source)
    report.add('1q.tenx_fraction_any', '10x patients with at least one 1q gain cell', 0.85,
               1 - tenx_counts['none'] / len(tenx), location='Results, CN drivers; Discussion', source=source,
               note=f'{len(tenx) - tenx_counts["none"]} of {len(tenx)}')


def compute_cell_specific(report):
    # Cell specific events, Fig 3H-J
    cce = V.figure_module('cnevents.clone_cell_events')
    patient_info = cce.load_patient_info()
    patient_info['patient_id'] = patient_info['patient_id'].astype(str)
    patient_ids = patient_info['patient_id'].unique().tolist()
    ndmm_ids = patient_info.loc[patient_info['stage'] == 'NDMM', 'patient_id'].unique()
    cell_events, cell_counts, outlier_cells, wgd_cells, problem, _ = cce.load_events(V.project_dir(), patient_ids)
    cell_events['patient_id'] = cell_events['patient_id'].astype(str)
    cell_counts['patient_id'] = cell_counts['patient_id'].astype(str)

    rates = cce.event_rates_per_patient(cell_events, cell_counts, ndmm_ids)
    not_chr_gain = rates[~((rates['region'] == 'chromosome') & (rates['kind'] == 'gain'))]
    top = not_chr_gain.groupby('event_name')['rate'].mean().sort_values(ascending=False)
    n_patients = not_chr_gain[not_chr_gain['rate'] > 0].groupby('event_name')['patient_id'].nunique()
    report.add('cell.top_events', 'two most frequent cell specific events (excluding chromosome gains)', ['-16q', '+1q'],
               list(top.index[:2]), location='Results, CN drivers; Fig 3H', source='clone_cell_events.py event_rates_per_patient',
               note='mean events per cell over NDMM patients: ' + ', '.join(f'{e} {r:.2e} ({n_patients.get(e, 0)} patients)' for e, r in top.head(5).items()))

    chr_gains = rates[(rates['region'] == 'chromosome') & (rates['kind'] == 'gain')].copy()
    is_hy = chr_gains['chr'].isin(__import__('mmdlp.cnchanges').cnchanges.hyperdiploid_chromosomes)
    _, p_value = scipy.stats.mannwhitneyu(chr_gains.loc[is_hy, 'rate'], chr_gains.loc[~is_hy, 'rate'])
    report.add('cell.hy_vs_other_gain', 'chromosome gain rate, hyperdiploid vs other chromosomes ("marginally favored")', None,
               f'{chr_gains.loc[is_hy, "rate"].mean():.2e} vs {chr_gains.loc[~is_hy, "rate"].mean():.2e}, '
               f'Mann-Whitney p = {p_value:.2g}', location='Results, CN drivers; Fig 3J',
               source='clone_cell_events.py plot_chrom_gain_hyperdiploid_status')

    # Outlier cells excluded from the event rates, "0-5 cells per patient"
    outlier_cells['patient_id'] = outlier_cells['patient_id'].astype(str)
    outliers = outlier_cells[~outlier_cells['cell_id'].isin(problem['cell_id'])]
    n_outliers = outliers.groupby('patient_id').size().reindex(ndmm_ids, fill_value=0)
    report.add('cell.outliers_per_ndmm_patient', 'outlier cells per NDMM patient, excluded from event rates', '0-5',
               f'{n_outliers.min()}-{n_outliers.max()}', location='Results, CN drivers',
               source='data/dlp/cn_events/outlier_cells.csv, problem cells removed',
               status='match' if (n_outliers.min(), n_outliers.max()) == (0, 5) else 'differs',
               note=', '.join(f'{p} {n}' for p, n in n_outliers.sort_values(ascending=False).items()))

    # Events counted as cell specific: in up to 10 cells
    report.add('cell.max_cells_per_event', 'cell specific events are those in at most this many cells', 10,
               int(cell_events['cell_count'].max()), location='Results, cohort; Methods, cell specific events',
               source='clone_cell_events.py load_events keeps cell_count <= 10',
               note=f'events in 6-10 cells: {int((cell_events["cell_count"] > 5).sum())} of {len(cell_events)}')
