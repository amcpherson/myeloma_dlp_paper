"""Complex SVs and clustered APOBEC: Results 'Complex SVs can continue to evolve after clonal
acquisition', Fig 6, Supp Fig 8.

Stability, adjacency and correlation tests reuse the functions of svs/complex_sv_apobec.py,
and the 93808 subclusters those of svs/vignette_93808.py, without drawing the figures.
"""

import os

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import entropy

import _values as V

SECTION = 'complex_svs'


def subcluster_entropy(highres_adata, seed, n_samples=50, n_iterations=100):
    """Mean Shannon entropy of subcluster proportions per clone, as vignette_93808.py
    plot_entropy_subclusters computes it (50 cell subsamples, 100 times)."""
    clusters = highres_adata.obs[['reassigned', 'cluster_id']].dropna(subset=['reassigned'])
    rng = np.random.RandomState(seed)
    results = []
    for clone in clusters['reassigned'].unique():
        subset = clusters[clusters['reassigned'] == clone]
        for _ in range(n_iterations):
            sampled = subset.sample(n=n_samples, replace=len(subset) < n_samples, random_state=rng)
            results.append({'clone': clone, 'entropy': entropy(sampled['cluster_id'].value_counts(normalize=True))})
    return pd.DataFrame(results).groupby('clone')['entropy'].mean().sort_values(ascending=False)


def compute(report):
    csa = V.figure_module('svs.complex_sv_apobec')
    info = V.patient_info()

    # Stability across clones
    results_dir = os.path.join(V.project_dir(), 'results', 'complex_svs')
    summary = csa.complex_sv_heterogeneity_summary(results_dir, info['patient_id'].tolist())
    summary['patient_id'] = summary['patient_id'].astype(str)
    n_complex = len(summary)
    patients = sorted(summary['patient_id'].unique())
    stable = summary[~summary['has_heterogeneity']]
    unstable = summary[summary['has_heterogeneity']]
    source = 'complex_sv_apobec.py complex_sv_heterogeneity_summary (Supp Fig 8B)'
    per_patient = summary.groupby('patient_id')['has_heterogeneity'].agg(['size', 'sum'])
    kept = summary[summary['patient_id'].isin(csa.ADJACENCY_PATIENT_IDS)]
    left_out = sorted(set(patients) - set(kept['patient_id']))
    report.add('csv.n_complex', 'complex SVs', 45, n_complex, location='Results, complex SVs', source=source,
               note='per patient (complex, unstable): ' + ', '.join(f'{p} {r["size"]}/{r["sum"]}' for p, r in per_patient.iterrows()))
    report.add('csv.n_patients', 'patients with complex SVs', 7, len(patients), location='Results, complex SVs', source=source,
               note=f'{", ".join(patients)}. Leaving out {", ".join(left_out)}, as Supp Fig 8E-G do, gives {len(kept)} complex SVs in '
                    f'{kept["patient_id"].nunique()} patients, {int((~kept["has_heterogeneity"]).sum())} stable '
                    f'({(~kept["has_heterogeneity"]).mean():.0%}) and {int(kept["has_heterogeneity"].sum())} unstable')
    report.add('csv.n_stable', 'stable complex SVs', 38, len(stable), location='Results, complex SVs', source=source)
    report.add('csv.fraction_stable', 'fraction of complex SVs that are stable', 0.84, len(stable) / n_complex,
               location='Results, complex SVs', source=source)
    report.add('csv.n_unstable', 'unstable complex SVs', 7, len(unstable), location='Results, complex SVs', source=source)
    unstable_by_patient = unstable.groupby('patient_id').size()
    for patient_id, quoted in [('93808', 5), ('96548', 2)]:
        report.add(f'csv.unstable_{patient_id}', f'unstable complex SVs in {patient_id}', quoted,
                   int(unstable_by_patient.get(patient_id, 0)), location='Results, complex SVs; Supp Fig 8B', source=source)
    others = unstable_by_patient.drop(['93808', '96548'], errors='ignore')
    if len(others):
        report.add('csv.unstable_other', 'unstable complex SVs in other patients', 0, int(others.sum()),
                   location='Results, complex SVs', source=source, note=', '.join(f'{p} {n}' for p, n in others.items()))
    chrom_93808 = sorted(set(','.join(unstable.loc[unstable['patient_id'] == '93808', 'chromosomes'].astype(str)).split(',')), key=str)
    report.add('csv.93808_unstable_chromosomes', '93808 unstable complex SVs involve chromosomes 13, 16 and 17', ['13', '16', '17'],
               chrom_93808, location='Results, complex SVs', source=source,
               note='93808 complex SVs: ' + '; '.join(
                   f'chr {r.chromosomes} {"unstable" if r.has_heterogeneity else "stable"} ({r.n_breakpoints} breakpoints)'
                   for r in summary[summary['patient_id'] == '93808'].itertuples()))

    # SV / SNV adjacency, in the patients the figure analyses
    adjacency = csa.load_adjacency_data(V.project_dir(), csa.ADJACENCY_PATIENT_IDS)
    report.add('csv.adjacency_patients', 'patients with complex SVs analysed for SV-SNV association (Methods lists 7)',
               ['96548', '93808', '80408', '89016', '52914', '81228', '89588'], csa.ADJACENCY_PATIENT_IDS,
               location='Methods, SV-SNV association', source='complex_sv_apobec.py ADJACENCY_PATIENT_IDS',
               note='patients with complex SVs left out: ' + (', '.join(sorted(set(patients) - set(csa.ADJACENCY_PATIENT_IDS))) or 'none'))

    prop_sv_with_snv = []
    for patient_id, d in adjacency.items():
        destruct = d['destruct'].copy()
        destruct['is_snv'] = destruct['prediction_id'].isin(d['close_breakends_snvs']['prediction_id'].unique())
        destruct['sv_class'] = destruct['is_complex_sv_breakpoint'].map({False: 'Simple SV', True: 'Complex SV'})
        prop_sv_with_snv.append(destruct.groupby('sv_class')['is_snv'].mean().reset_index().assign(patient_id=patient_id))
    table, _ = csa.paired_tests(pd.concat(prop_sv_with_snv, ignore_index=True), 'sv_class', 'is_snv', ['Simple SV', 'Complex SV'])
    report.add('csv.wilcoxon_simple_complex', 'complex SV breakpoints more often have an adjacent SNV, paired Wilcoxon p', 0.016,
               table['p_value'].iloc[0], location='Supp Fig 8E', source='complex_sv_apobec.py paired_tests',
               note=f'{int(table["n_patients"].iloc[0])} patients; mean proportion simple {table["mean_1"].iloc[0]:.2f}, complex {table["mean_2"].iloc[0]:.2f}')

    pair_data = csa.build_pair_level_match_data(adjacency)
    overall, _ = csa.clonality_match_permutation_test(pair_data, n_perm=10000, seed=0)
    report.add('csv.clonality_permutation_p', 'adjacent SNV/SV pairs share clonality more than random pairs, permutation p', 1e-4,
               overall['p_value_one_sided_greater'].iloc[0], location='Results, complex SVs; Supp Fig 8G',
               source='complex_sv_apobec.py clonality_match_permutation_test (10,000 permutations, seed 0)',
               note=f'{int(overall["n_pairs"].iloc[0])} pairs; observed match {overall["observed_match_rate"].iloc[0]:.2f}, '
                    f'null mean {overall["null_mean_match_rate"].iloc[0]:.2f}; 1e-4 is the smallest p 10,000 permutations give')

    # Coverage adjusted correlation of complex SVs with clustered APOBEC SNVs, MM patients
    corr = csa.sv_snv_counts(V.project_dir())
    valid = corr[['complex_sv_count', 'clustered_and_apobec_snv_count', 'coverage_filtered']].dropna()
    rho, p_value = csa.partial_spearman(valid['complex_sv_count'].to_numpy(),
                                        valid['clustered_and_apobec_snv_count'].to_numpy(),
                                        valid['coverage_filtered'].to_numpy())
    report.add('csv.rho_complex_clustered_apobec', 'complex SVs vs clustered APOBEC SNVs, partial Spearman rho', 0.82, rho,
               location='Supp Fig 8C', source='complex_sv_apobec.py sv_snv_counts, partial_spearman',
               note=f'{len(valid)} NDMM/RRMM patients; coverage from tables/experiments.csv')
    report.add('csv.p_complex_clustered_apobec', 'complex SVs vs clustered APOBEC SNVs, p', 1.5e-4, p_value,
               location='Supp Fig 8C', source='as above')
    report.add('csv.clustered_definition', 'clustered SNV definition', '>= 3 SNVs within 1 kb (Supp Fig 8A)',
               'nearest other SNV within 1 kb (sv_snv_counts; Methods)', location='Supp Fig 8A vs Methods', status='check',
               source='complex_sv_apobec.py sv_snv_counts')

    # 93808 high resolution subclusters
    vig = V.figure_module('svs.vignette_93808')
    _, highres = vig.load_data(V.project_dir())
    kept = highres.obs[highres.obs['cluster_size'] >= 5]
    report.add('93808.n_subclusters', '93808 subclusters with distinct CN on chromosomes 16 and 17', 42,
               kept['cluster_id'].nunique(), location='Results, complex SVs; Fig 6D',
               source='data/dlp/vignette/93808_svs/highres_cn_clustering.h5ad, subclusters of >= 5 cells',
               note=f'all subclusters: {highres.obs["cluster_id"].nunique()}')
    ent = subcluster_entropy(highres, seed=vig.SUBSAMPLE_SEED)
    report.add('93808.highest_entropy_clone', '93808 clone with the highest subcluster entropy', 6, int(float(ent.index[0])),
               location='Results, complex SVs; Fig 6E', source='vignette_93808.py entropy, seed 0',
               note='mean entropy: ' + ', '.join(f'clone {int(float(c))} {e:.2f}' for c, e in ent.items()))

    # 96548 chromosome 6 complex SV: same breakpoints in all four clones
    import mmdlp.patientdata
    n_clones_96548 = len(mmdlp.patientdata.PatientData('96548').cl_adata)
    chr6 = summary[(summary['patient_id'] == '96548') & summary['chromosomes'].astype(str).str.split(',').apply(lambda c: '6' in c)]
    report.add('96548.chr6_clones', '96548 clones sharing the stable chromosome 6 complex SV', 4, n_clones_96548,
               location='Results, complex SVs; Fig 6A-B', source='PatientData.cl_adata',
               note='chr6 complex SVs: ' + ', '.join(f'component {r.component_id} ({"unstable" if r.has_heterogeneity else "stable"})'
                                                     for r in chr6.itertuples()))
