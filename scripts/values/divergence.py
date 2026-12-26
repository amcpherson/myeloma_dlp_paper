"""Early divergence and mutational signatures: Results 'Early divergence of myeloma
subclones in MM', Fig 2, and the IG translocation sentence of the cohort section (Fig 1C).

Trees, clone sizes and signature fractions come from clonetrees/signature_trees.py, so
every value here matches Fig 2B and the signature trees. 'GC' is SBS9 and 'APOBEC' is
SBS2 + SBS13, as in mmdlp.sigtreeplot.
"""

import copy

import numpy as np
import pandas as pd

import _values as V

SECTION = 'divergence'

LATE_THRESHOLD = 0.9    # over 90% of age associated SNVs before the MRCA
EARLY_THRESHOLD = 0.6   # under 60%


def aging_tree(tree, sig_matrix):
    """Copy of the tree with each branch scaled to its age associated SNVs."""
    tree = copy.deepcopy(tree)
    for clade in tree.find_clades():
        clade.branch_length *= sig_matrix.loc[clade.name, 'Aging']
    return tree


def mean_terminal_depth(tree, clone_sizes):
    """Mean germline to leaf distance over cells, i.e. weighted by clone size as the Fig 2B
    legend says; Bio.Phylo depths include the root's own branch."""
    depths = tree.depths()
    leaves = tree.get_terminals()
    return np.average([depths[c] for c in leaves], weights=[clone_sizes[c.name] for c in leaves])


def compute(report):
    st = V.figure_module('clonetrees.signature_trees')
    patient_info = pd.read_csv(V.repo_path('metadata/tables/patient_info.csv'), dtype={'isabl_patient_id': str})
    data = st.load_trees(V.project_dir(), patient_info)
    fractions = st.root_fraction(patient_info.copy(), data).set_index('isabl_patient_id')
    source = 'signature_trees.py root_fraction (Fig 2B)'

    ndmm = fractions[fractions['stage'] == 'NDMM']
    late = ndmm[ndmm['fraction_root_branch'] > LATE_THRESHOLD]
    early = ndmm[ndmm['fraction_root_branch'] < EARLY_THRESHOLD]
    fraction_note = ', '.join(f'{p} {f:.3f}' for p, f in ndmm['fraction_root_branch'].sort_values().items())
    report.add('div.n_late', 'NDMM patients with late divergence (>90% of age SNVs before the MRCA)', 5, len(late),
               location='Results, early divergence; Fig 2B', source=source,
               note=f'{", ".join(late.index)}; ancestral fraction per NDMM patient: {fraction_note}')
    report.add('div.late_under_200_cells', 'late divergence patients with fewer than 200 cells', 3,
               int((late['n_cells'] < 200).sum()), location='Results, early divergence', source=source,
               note=', '.join(f'{p} {int(n)}' for p, n in late['n_cells'].items()))
    report.add('div.early_patients', 'NDMM patients with early divergence (<60% of age SNVs before the MRCA)',
               ['68728', '80291', '89016', '99952', 'P01-066'], list(early.index),
               location='Results, early divergence; Fig 2B', source=source)

    # P01-066: the hyperdiploid clone 3 branches from the root
    example = fractions.loc['81228']
    report.add('div.late_example_81228', '81228 (Fig 2C-D) given as the example of late divergence, over 90% of age SNVs before the MRCA',
               '> 0.9', f'{example["fraction_root_branch"]:.2f}', location='Results, early divergence; Fig 2C-D', source=source,
               status='match' if example['fraction_root_branch'] > LATE_THRESHOLD else 'differs',
               note=f'weighted by clone size: {example["fraction_root_branch_cells"]:.2f}. Late patients: {", ".join(late.index)}')
    weighted = ndmm['fraction_root_branch_cells']
    same_groups = (set(weighted.index[weighted > LATE_THRESHOLD]) == set(late.index) and
                   set(weighted.index[weighted < EARLY_THRESHOLD]) == set(early.index))
    report.add('div.fig2b_weighting', 'Fig 2B averages across clones', 'weighted by clone cell counts (legend)', 'unweighted (signature_trees.py plot_root_fraction_bar)',
               location='Fig 2B legend', source='signature_trees.py', status='differs',
               note=f'late and early groups are {"the same" if same_groups else "different"} either way; '
                    f'80291 is {fractions.loc["80291", "fraction_root_branch"]:.3f} unweighted, {fractions.loc["80291", "fraction_root_branch_cells"]:.3f} weighted')

    p01 = data['P01-066']
    p01_aging = aging_tree(p01['tree'], p01['sig_matrix'])
    hy_clone = next(c for c in p01_aging.get_terminals() if c.name == 'clone_3')
    hy_parent = p01_aging.get_path(hy_clone)[-2] if len(p01_aging.get_path(hy_clone)) > 1 else p01_aging.clade
    report.add('div.p01066_divergence_age_snvs', 'P01-066 age SNVs before the hyperdiploid clone diverged', 600,
               p01_aging.distance(hy_parent) + p01_aging.clade.branch_length, tol=50,
               location='Results, early divergence; Fig 2G', source='signature tree scaled to Aging',
               note='age SNVs from the germline to the parent of clone 3 (the hyperdiploid clone)')
    report.add('div.p01066_mean_age_snvs', 'P01-066 average age SNVs per clone', 1370,
               mean_terminal_depth(p01_aging, p01['clone_sizes']), tol=5,
               location='Results, early divergence', source='signature tree scaled to Aging',
               note=f'mean over cells; unweighted mean over clones: {fractions.loc["P01-066", "mean_terminal_depth"]:.0f}')

    # 99952
    d99 = data['99952']
    d99_aging = aging_tree(d99['tree'], d99['sig_matrix'])
    report.add('div.99952_divergence_snvs', '99952 mutations before divergence', 350, d99_aging.clade.branch_length, tol=25,
               location='Results, early divergence; Fig 2H', source='signature tree scaled to Aging',
               note=f'age SNVs on the trunk; all trunk SNVs: {d99["tree"].clade.branch_length:.0f}')
    report.add('div.99952_mean_snvs', '99952 average per clone', 1260,
               mean_terminal_depth(d99_aging, d99['clone_sizes']), tol=5,
               location='Results, early divergence', source='signature tree scaled to Aging',
               note=f'mean over cells; unweighted mean over clones: {fractions.loc["99952", "mean_terminal_depth"]:.0f}')

    # 68728 clone sizes: "almost equal mixture of two major clones"
    sizes = pd.Series(data['68728']['clone_sizes']).sort_values(ascending=False)
    report.add('div.68728_clone_sizes', '68728 clone sizes (two major clones in almost equal mixture)', None,
               ', '.join(f'{c} {n}' for c, n in sizes.items()), location='Results, early divergence; Fig 2E-F',
               source='signature_trees.py clone sizes')

    # 68728: arm gains and losses of the clone with a "unique gain of 9p and 16q loss"
    import mmdlp.patientdata
    cl = mmdlp.patientdata.PatientData('68728').cl_adata
    state = {arm: pd.Series(np.nanmean(np.asarray(cl[:, (cl.var['chr'].astype(str) == arm[:-1]) & (cl.var['arm'] == arm[-1])].layers['state']), axis=1),
                            index=cl.obs.index.astype(str)) for arm in ['9p', '9q', '16q']}
    small = state['16q'].idxmin()
    gained = [arm for arm in ['9p', '9q'] if state[arm][small] - state[arm].drop(small).max() > 0.5]
    report.add('div.68728_small_clone_gain', '68728 smaller clone: chromosome 9 arm gained, with 16q loss', ['9p'], gained,
               location='Results, early divergence; Fig 2E', source='PatientData.cl_adata mean total CN per arm',
               note=f'clone {small}, {int(cl.obs["cluster_size"][small])} cells')

    # Signatures on the trunk and on branches, NDMM and RRMM
    trunk_gc, branch_gc, early_gc, early_apobec = [], [], [], []
    gc_detected = []
    for patient_id in fractions.index:
        tree, sig_matrix = data[patient_id]['tree'], data[patient_id]['sig_matrix']
        root = tree.clade
        gc = sig_matrix['GC'] if 'GC' in sig_matrix else pd.Series(0., index=sig_matrix.index)
        apobec = sig_matrix['APOBEC'] if 'APOBEC' in sig_matrix else pd.Series(0., index=sig_matrix.index)
        branches = [c.name for c in tree.find_clades() if c is not root and c.branch_length > 0]
        first_branches = [c.name for c in root.clades if c.branch_length > 0]
        if (gc > 0).any():
            gc_detected.append(patient_id)
        if gc[root.name] > 0:
            trunk_gc.append(patient_id)
        if (gc[branches] > 0).any():
            branch_gc.append(patient_id)
        if (gc[first_branches] > 0).any():
            early_gc.append(patient_id)
        if (apobec[first_branches] > 0).any():
            early_apobec.append(patient_id)

    report.add('sig.sbs9_trunk_all', 'SBS9 in the trunk for every NDMM/RRMM patient with SBS9', 'all',
               'all' if set(gc_detected) <= set(trunk_gc) else 'not ' + ', '.join(sorted(set(gc_detected) - set(trunk_gc))),
               location='Results, early divergence; Fig 2I', source='signature_trees.py signature fractions',
               note=f'SBS9 detected in {len(gc_detected)}: {", ".join(gc_detected)}')
    report.add('sig.sbs9_branches', 'NDMM patients with SBS9 in early branches', 2,
               len([p for p in early_gc if fractions.loc[p, 'stage'] == 'NDMM']),
               location='Results, early divergence', source='signature fractions of the root\'s child branches',
               note=f'first branches: {", ".join(early_gc) or "none"}; any branch: {", ".join(branch_gc) or "none"}')
    report.add('sig.apobec_early_branches', 'patients with APOBEC in branches immediately after the MRCA',
               ['99952', '89016', '68728'], early_apobec, location='Results, early divergence; Fig 2J',
               source='signature fractions of the root\'s child branches', status='check',
               note='any APOBEC fraction > 0 counts; the text names only three examples')

    # 80408: melphalan signature on the trunk
    s80408 = data['80408']['sig_matrix']
    root80408 = data['80408']['tree'].clade.name
    report.add('sig.80408_melphalan_trunk', '80408 fraction of truncal SNVs from SBS-MM1 ("substantial")', None,
               s80408.loc[root80408, 'Melphalan'] if 'Melphalan' in s80408 else 0.,
               location='Results, early divergence; Fig 2L', source='signature_trees.py signature fractions')

    # IG translocation by clone (Fig 1C); 68728 positive in 6 of 7 clones
    ig = V.figure_module('svs.ig_svs')
    ig_info = ig.load_patient_info()
    ig_info['isabl_patient_id'] = ig_info['isabl_patient_id'].astype(str)
    panel = ig.load_patient_sv_counts(V.project_dir(), ig_info, '68728')
    counts = panel['counts'].ravel()
    coverage = pd.Series(panel['coverage_depth'], index=panel['clones'])
    positive = [c for c, n in zip(panel['clones'], counts) if n > 0]
    negative = [c for c, n in zip(panel['clones'], counts) if n == 0]
    report.add('ig.68728_positive_clones', '68728 clones with t(14;16) reads', '6 of 7', f'{len(positive)} of {len(counts)}',
               location='Results, cohort; Fig 1C', source='ig_svs.py load_patient_sv_counts',
               status='match' if (len(positive), len(counts)) == (6, 7) else 'differs',
               note=f'negative: {", ".join(negative) or "none"}; coverage by clone: '
                    + ', '.join(f'{c} {v:.1f}' for c, v in coverage.items()))
    report.add('ig.68728_negative_lowest_coverage', 'the negative clone has the lowest coverage', True,
               bool(negative) and coverage[negative].min() == coverage.min(),
               location='Results, cohort', source='ig_svs.py', status=None if negative else 'differs')

    # Every other patient with a canonical translocation: positive in every clone?
    not_all = []
    for patient_id in ig_info.loc[ig_info['canonical_translocation'].notnull(), 'isabl_patient_id']:
        if patient_id == '68728':
            continue
        p = ig.load_patient_sv_counts(V.project_dir(), ig_info, patient_id)
        n_pos = int((p['counts'].ravel() > 0).sum())
        if n_pos < len(p['clones']):
            not_all.append(f'{patient_id} {n_pos}/{len(p["clones"])}')
    report.add('ig.other_all_clones', 'IGH translocation detected in all clones, other than 68728', 'all',
               'all' if not not_all else '; '.join(not_all), location='Results, cohort; Fig 1C', source='ig_svs.py',
               status='match' if not not_all else 'differs')
