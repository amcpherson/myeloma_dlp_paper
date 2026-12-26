"""Precursor conditions: Results 'Single cell WGS evolution in myeloma precursor conditions',
Fig 4, Supp Fig 7.

MAYO_003 cells, timepoints and arm level 1q / 13q allele states come from
mayo_003/mayo_003.py (Fig 4E-G), which groups cells by phertilizer_cluster. Clone numbers
are those of the current data; the text's clone 1 and clones 3 and 4 are matched to them by
hyperdiploidy.
"""

import numpy as np
import pandas as pd

import _values as V

SECTION = 'precursors'

MIN_LINEAGE_SNVS = 10   # MAYO_004: internal branches shorter than this are collapsed


def compute(report):
    import mmdlp.clones
    import mmdlp.cnchanges
    import mmdlp.patientdata

    m3 = V.figure_module('mayo_003.mayo_003')
    adata = m3.load_cells(V.project_dir())
    obs = adata.obs
    timepoints = m3.TIMEPOINTS  # diagnosis, 5 years, progression
    n_by_timepoint = obs.groupby('timepoint').size().reindex(timepoints)

    report.add('mayo003.n_timepoints', 'MAYO_003 timepoints sequenced', 3, obs['timepoint'].nunique(),
               location='Results, precursors', source='mayo_003.py SAMPLE_TIMEPOINTS')
    report.add('mayo003.cells_per_timepoint', 'MAYO_003 cells at diagnosis / 5 years / progression', '26 / 74 / 223',
               ' / '.join(str(n) for n in n_by_timepoint), location='Results, precursors; Fig 4G', source='mayo_003.py load_cells',
               status='match' if list(n_by_timepoint) == [26, 74, 223] else 'differs')

    # Hyperdiploid and non hyperdiploid clones, from clone median CN
    clones = mmdlp.clones.aggregate_clone_cn(adata, 'phertilizer_cluster')
    clones = mmdlp.cnchanges.classify_hyperdiploid(clones, allele_specific=False)
    clones.obs.index = clones.obs.index.astype(str)
    hy_clones = sorted(clones.obs.index[clones.obs['is_hyperdiploid'].astype(bool)])
    other_clones = sorted(set(obs['phertilizer_cluster'].astype(str)) - set(hy_clones) - {'-1'})
    clone_note = ', '.join(
        f'clone {c}: {int(r.cluster_size)} cells, ' + (f'hyperdiploid ({r.hyperdiploid_gained_chromosomes})' if r.is_hyperdiploid else 'not hyperdiploid')
        for c, r in clones.obs.iterrows())
    report.add('mayo003.n_major_clones', 'MAYO_003 major clones', 3, len(clones.obs), location='Results, precursors; Fig 4E-F',
               source='phertilizer_cluster', note=clone_note)
    # Whole chromosome gains of the hyperdiploid clone, over every autosome: more than 80% of
    # bins at total CN >= 3, the hyperdiploid gain rule applied to all chromosomes
    bins = clones.var['has_allele_cn'] & ~clones.var['is_blacklist'] if 'has_allele_cn' in clones.var else ~clones.var['is_blacklist']
    hy_state = np.asarray(clones[hy_clones, bins].layers['state'])
    chrom = clones.var.loc[bins, 'chr'].astype(str).values
    gained = [c for c in [str(i) for i in range(1, 23)]
              if (chrom == c).any() and np.nanmean(np.nanmedian(hy_state[:, chrom == c], axis=0) >= 3) > 0.8]
    report.add('mayo003.hy_clone_gains', 'MAYO_003 hyperdiploid clone gains chromosomes 3, 7, 9, 11, 12, 19',
               ['3', '7', '9', '11', '12', '19'], gained, location='Results, precursors',
               source='clone median total CN, > 80% of bins at CN >= 3')

    # Arm level changes of the non hyperdiploid clones: total CN 3 or more, or 1 or less, on average
    def arm_changes(clone_id):
        changes = []
        for c in [str(i) for i in range(1, 23)]:
            cn = np.nanmean(np.asarray(clones[clone_id, bins & (clones.var['chr'].astype(str) == c) & (clones.var['arm'] == 'q')].layers['state']))
            changes += [f'+{c}q'] if cn > 2.5 else [f'-{c}q'] if cn < 1.5 else []
        return changes
    non_hy = {c: arm_changes(c) for c in other_clones}
    shared = [e for e in non_hy[other_clones[0]] if all(e in v for v in non_hy.values())]
    report.add('mayo003.non_hy_changes', 'changes shared by the non hyperdiploid clones: gain of only 1q and 3, loss of 13 (q arms)',
               ['+1q', '+3q', '-13q'], shared, location='Results, precursors; Fig 4E', source='clone mean total CN per q arm',
               note='; '.join(f'clone {c}: {" ".join(v)}' for c, v in non_hy.items()))

    clone = obs['phertilizer_cluster'].astype(str)
    is_hy = clone.isin(hy_clones)
    is_other = clone.isin(other_clones)
    diag, five, prog = timepoints
    hy_diag = int((is_hy & (obs['timepoint'] == diag)).sum())
    report.add('mayo003.hy_at_diagnosis', 'hyperdiploid clone cells at diagnosis', '22/26 (85%)',
               f'{hy_diag}/{n_by_timepoint[diag]} ({hy_diag / n_by_timepoint[diag]:.0%})',
               location='Results, precursors; Fig 4G', source='phertilizer_cluster by timepoint',
               status='match' if (hy_diag, n_by_timepoint[diag]) == (22, 26) else 'differs',
               note=f'hyperdiploid clones: {", ".join(hy_clones)}; others: {", ".join(other_clones)}')
    for tp, quoted, label in [(five, (32, 74), '5 years'), (prog, (206, 223), 'progression')]:
        n = int((is_other & (obs['timepoint'] == tp)).sum())
        report.add(f'mayo003.non_hy_{label.replace(" ", "_")}', f'non-hyperdiploid 13 loss clone cells at {label}',
                   f'{quoted[0]}/{quoted[1]} ({quoted[0] / quoted[1]:.0%})',
                   f'{n}/{n_by_timepoint[tp]} ({n / n_by_timepoint[tp]:.0%})', location='Results, precursors; Fig 4G',
                   source='phertilizer_cluster by timepoint', status='match' if (n, n_by_timepoint[tp]) == quoted else 'differs',
                   note=', '.join(f'clone {c} {int(((clone == c) & (obs["timepoint"] == tp)).sum())}' for c in other_clones))

    # Cells matching neither clonal 1q / 13q state: the modal state of each clone group
    state = list(zip(obs['1q_gain'], obs['13q_loss']))
    state = pd.Series(state, index=obs.index)
    hy_state = state[is_hy].mode()[0]
    other_state = state[is_other].mode()[0]
    neither = ~state.isin([hy_state, other_state])
    by_tp = obs.loc[neither].groupby('timepoint').size().reindex(timepoints, fill_value=0)
    report.add('mayo003.neither_state', 'cells matching neither clonal 1q/13 state', '31 of 223 (10%)',
               f'{int(neither.sum())} of {len(obs)} ({neither.mean():.0%})', location='Results, precursors; Fig 4G',
               source='mayo_003.py 1q_gain and 13q_loss calls', status='differs' if int(neither.sum()) != 31 else 'check',
               note=f'clonal states: hyperdiploid {hy_state}, others {other_state}. The quoted denominator 223 is the '
                    f'progression sample; all timepoints sum to 26 + 74 + 223 = 323')
    report.add('mayo003.neither_by_timepoint', 'non-clonal cells at diagnosis / 5 years / progression', '7/26, 19/74, 5/223',
               ', '.join(f'{by_tp[tp]}/{n_by_timepoint[tp]}' for tp in timepoints), location='Results, precursors',
               source='as above', status='match' if list(by_tp) == [7, 19, 5] else 'differs')

    # Loss of the other chromosome 13 haplotype
    lost_13 = other_state[1]
    alternative = {'a_lost': 'b_lost', 'b_lost': 'a_lost'}[lost_13]
    alt_by_tp = obs[obs['13q_loss'] == alternative].groupby('timepoint').size().reindex(timepoints, fill_value=0)
    report.add('mayo003.alt_13_loss_5y', 'cells at 5 years that lost the alternative chromosome 13 haplotype', 3,
               int(alt_by_tp[five]), location='Results, precursors; Supp Fig 7', source='mayo_003.py 13q_loss',
               note=f'clonal loss is {lost_13}; {alternative} by timepoint: ' + ', '.join(f'{tp} {n}' for tp, n in alt_by_tp.items()))

    # 1q gain without 13 loss at every timepoint
    gain_no_loss = obs[(obs['1q_gain'] != 'none') & (obs['13q_loss'] == 'none') & ~state.isin([hy_state])]
    present = gain_no_loss.groupby('timepoint').size().reindex(timepoints, fill_value=0)
    report.add('mayo003.1q_without_13_loss', 'non-clonal 1q gain without 13 loss present at all three timepoints', True,
               bool((present > 0).all()), location='Results, precursors', source='mayo_003.py',
               note='cells outside the hyperdiploid clone state: ' + ', '.join(f'{tp} {n}' for tp, n in present.items()))

    # MAYO_004: "3 large clones and one small clone", against the lineages leaving the MRCA
    m4 = mmdlp.patientdata.PatientData('MAYO_004')
    st = V.figure_module('clonetrees.signature_trees')
    info = pd.read_csv(V.repo_path('metadata/tables/patient_info.csv'), dtype={'isabl_patient_id': str})
    tree = st.load_trees(V.project_dir(), info[info['isabl_patient_id'] == 'MAYO_004'].copy())['MAYO_004']
    def lineages_from(clade):
        # Internal branches with almost no SNVs are not a separate step from the MRCA
        for branch in clade.clades:
            if not branch.is_terminal() and branch.branch_length < MIN_LINEAGE_SNVS:
                yield from lineages_from(branch)
            else:
                yield branch
    lineages = {', '.join(leaf.name.replace('clone_', '') for leaf in branch.get_terminals()):
                int(sum(tree['clone_sizes'][leaf.name] for leaf in branch.get_terminals())) for branch in lineages_from(tree['tree'].clade)}
    lineages = pd.Series(lineages).sort_values(ascending=False)
    sizes = m4.cl_adata.obs['cluster_size'].sort_values(ascending=False)
    report.add('mayo004.clone_sizes', 'MAYO_004 has 3 large clones and one small clone', '3 large + 1 small',
               f'{len(lineages)} lineages', location='Results, precursors; Fig 4H',
               source='signature_trees.py tree; PatientData.cl_adata',
               status='match' if len(lineages) == 4 else 'differs',
               note=f'read as lineages from the MRCA; the tree has {len(sizes)} clones. Cells per lineage: ' + '; '.join(f'{n} (clones {c})' for c, n in lineages.items()))
