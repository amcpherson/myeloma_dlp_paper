"""Mirrored allelic imbalance: Results 'Haplotype-specific genomic heterogeneity in recurrent
multiple myeloma copy number changes', Fig 5, and the 11 of 22 patients in the Discussion.
"""

import anndata as ad
import numpy as np
import pandas as pd
import scipy.stats

import _values as V

SECTION = 'mirrored'


def arm_allele_states(adata, count_alleles):
    """Per cell rounded mean A and B CN of 1q and 16q, as count_alleles.py draws them."""
    count_alleles.add_arm_allele_cn(adata, '1q', '1', 'q')
    count_alleles.add_arm_allele_cn(adata, '16q', '16', 'q')
    return adata.obs[['1q_a', '1q_b', '16q_a', '16q_b']]


def report_80291(report, cells, label, location_note):
    """Allele states of 1q and 16q in 80291, and the 1q / 16q co-occurrence test."""
    altered_1q = (cells['1q_a'] != 1) | (cells['1q_b'] != 1)
    altered_16q = (cells['16q_a'] != 1) | (cells['16q_b'] != 1)
    b_loss_16q = int(((cells['16q_a'] >= 1) & (cells['16q_b'] == 0)).sum())
    a_loss_16q = int(((cells['16q_a'] == 0) & (cells['16q_b'] >= 1)).sum())
    n_combos = cells.drop_duplicates().shape[0]
    table = pd.crosstab(altered_1q, altered_16q).reindex(index=[False, True], columns=[False, True], fill_value=0)
    _, p_value = scipy.stats.fisher_exact(table.values)

    source = f'multiallele/count_alleles.py arm allele CN, {label}'
    suffix = '' if label.startswith('signals_80291_prev') else '_current'
    report.add(f'80291.16q_b_loss{suffix}', f'80291 cells with 16q B allele loss ({label})', 12, b_loss_16q,
               location='Results, mirrored; Fig 5D', source=source, note=location_note)
    report.add(f'80291.16q_a_loss{suffix}', f'80291 cells with 16q A allele loss ({label})', 1, a_loss_16q,
               location='Results, mirrored; Fig 5D', source=source)
    report.add(f'80291.n_combinations{suffix}', f'80291 allele state combinations of 1q and 16q ({label})', 8, n_combos,
               location='Results, mirrored; Fig 5D', source=source)
    report.add(f'80291.fisher_p{suffix}', f'80291 1q and 16q changes co-occur, Fisher exact p ({label})', 2.6e-11, p_value,
               location='Results, mirrored', source=source,
               note=f'cells with any allele CN other than 1 on the arm; 2x2 table (rows 1q unaltered/altered, '
                    f'columns 16q unaltered/altered): {table.values.tolist()}. The test in the text has no code in the repo; '
                    'this is the natural reading of it')


def compute(report):
    cma = V.figure_module('multiallele.cohort_multi_allele')
    events = cma.load_events(V.project_dir())
    events['patient_id'] = events['patient_id'].astype(str)
    multi = cma.find_multi_allele(events)

    patients = multi.groupby('event_name')['patient_id'].nunique().sort_values(ascending=False)
    top_note = ', '.join(f'{e} {n}' for e, n in patients.head(8).items())
    source = 'cohort_multi_allele.py find_multi_allele (Fig 5B)'
    for event, quoted, key in [('+1q', 11, 'gain_1q'), ('-16q', 9, 'loss_16q'), ('-13', 6, 'loss_13')]:
        report.add(f'mai.{key}', f'patients with mirrored allelic imbalance of {event}', quoted, int(patients.get(event, 0)),
                   location='Results, mirrored; Fig 5B; Discussion' if event == '+1q' else 'Results, mirrored; Fig 5B',
                   source=source, note=top_note if key == 'gain_1q' else '')
    report.add('mai.top3_order', 'most frequent events: +1q, -16q, -13', ['+1q', '-16q', '-13'],
               list(patients.index[:3]), location='Results, mirrored', source=source)

    # Mirrored 1q gain on a background of ancestral or clone specific 1q gain
    clone_events = V.cn_events_table('cohort_clone_cn_events.csv')
    clone_1q = clone_events[(clone_events['chr'] == '1') & (clone_events['kind'] == 'gain') &
                            (clone_events['allele'] != 'state') &
                            ((clone_events['region'] == 'q-arm') |
                             ((clone_events['region'] == 'segment') & clone_events['q_overlap'] &
                              (clone_events['end'] - clone_events['start'] >= 15e6)))]
    mirrored_1q = set(multi.loc[multi['event_name'] == '+1q', 'patient_id'])
    with_background = sorted(mirrored_1q & set(clone_1q['patient_id']))
    clone_level = sorted(set(clone_1q['patient_id']))
    report.add('mai.1q_on_clonal_background', 'mirrored 1q gain in "all such patients (n=7)" with ancestral or clone specific 1q gain', '7 of 7',
               f'{len(with_background)} of {len(clone_level)}', status='match' if (len(with_background), len(clone_level)) == (7, 7) else 'differs',
               location='Results, mirrored', source='find_multi_allele and cohort_clone_cn_events.csv',
               note=f'{", ".join(with_background)}; mirrored 1q gain without clone level 1q gain: '
                    f'{", ".join(sorted(mirrored_1q - set(clone_1q["patient_id"]))) or "none"}. '
                    f'Clone level 1q gain without mirrored gain: {", ".join(sorted(set(clone_level) - mirrored_1q)) or "none"}')

    # 89016: per clone allele CN of 1q and 16q
    import mmdlp.patientdata
    cl = mmdlp.patientdata.PatientData('89016').cl_adata
    rows = []
    for arm_chr, arm in [('1', 'q'), ('16', 'q')]:
        bins = (cl.var['chr'] == arm_chr) & (cl.var['arm'] == arm) & cl.var['has_allele_cn']
        a = np.nanmean(np.asarray(cl[:, bins].layers['A']), axis=1).round().astype(int)
        b = np.nanmean(np.asarray(cl[:, bins].layers['B']), axis=1).round().astype(int)
        rows.append(pd.Series([f'{x}/{y}' for x, y in zip(a, b)], index=cl.obs.index, name=f'{arm_chr}{arm} A/B'))
    states = pd.concat(rows, axis=1)
    states['cells'] = cl.obs['cluster_size']
    altered = states[(states['1q A/B'] != '1/1') & (states['16q A/B'] != '1/1')]
    on_a = altered['1q A/B'].apply(lambda s: int(s.split('/')[0]) > int(s.split('/')[1]))
    n_minor, n_major = sorted([int(on_a.sum()), int((~on_a).sum())])
    report.add('89016.clone_states', '89016: clones with 1q gain and 16q loss on one pair of alleles vs the other',
               '1 vs 5', f'{n_minor} vs {n_major}, {len(states) - len(altered)} with neither',
               status='match' if (n_minor, n_major) == (1, 5) else 'differs',
               note=', '.join(f'clone {c}: 1q {r["1q A/B"]}, 16q {r["16q A/B"]} ({r.cells} cells)' for c, r in states.iterrows()),
               location='Results, mirrored; Fig 5C', source='PatientData.cl_adata, rounded mean allele CN per arm')

    # 80291: Fig 5D uses the hand made signals_80291_prev.h5; also report the current signals
    count_alleles = V.figure_module('multiallele.count_alleles')
    problem = V.problem_cells()
    prev = ad.read_h5ad(f'{V.project_dir()}/data/dlp/signals/signals_80291_prev.h5')
    prev = prev[~prev.obs.index.isin(problem['cell_id'])].copy()
    report_80291(report, arm_allele_states(prev, count_alleles), 'signals_80291_prev.h5, as Fig 5D',
                 f'{prev.n_obs} cells')
    current = ad.read_h5ad(f'{V.project_dir()}/data/dlp/signals/signals_80291.h5')
    current = current[~current.obs.index.isin(problem['cell_id'])].copy()
    report_80291(report, arm_allele_states(current, count_alleles), 'current signals_80291.h5',
                 f'{current.n_obs} cells; Fig 5D still reads signals_80291_prev.h5')

    # 52914: timing of the 1q gain on the trunk
    cn_timing = V.figure_module('multiallele.cn_timing')
    snv = ad.read_h5ad(f'{V.project_dir()}/data/dlp/reassigned_adatas/reassigned_snv_{cn_timing.PATIENT_ID}.h5')
    snv = snv[:, snv.var['chromosome'].isin(cn_timing.CHROMOSOMES)].copy()
    timing = cn_timing.calc_gain_timing(snv)
    posterior = timing['posterior'].query('timepoint == 0 and chromosome == "1"')
    by_state = posterior.groupby('cn')['prob'].median()
    report.add('52914.1q_timing', '52914 1q A allele gain timed about 60% along the trunk', 0.6,
               by_state.iloc[0] if len(by_state) == 1 else by_state.max(), tol=0.05,
               location='Results, mirrored; Fig 5F', source='cn_timing.py calc_gain_timing, posterior median of epoch 0',
               note='posterior median fraction of SNVs before the gain, by CN state: '
                    + ', '.join(f'{cn} {p:.2f}' for cn, p in by_state.items()))
