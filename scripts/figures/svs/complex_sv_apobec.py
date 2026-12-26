#!/usr/bin/env python
"""Complex SV stability across clones, and the association of SVs with adjacent and APOBEC SNVs.

Replaces the panel parts of three notebooks in notebooks/complex_svs_apobec/:

- complex_sv_heterogeneity.md: complex_sv_stability. The notebook also writes
  results/complex_svs/complex_sv_heterogeneity_summary.csv in the data repo,
  which clone_cell_events.py reads. This script does not write it; it checks
  that the summary it computes matches the stored one.
- complex_svs.md: sv_with_snv, snv_with_sv, sv_snv_clonality, and the paired
  and permutation tests printed alongside them. The notebook's unseeded
  random SV/SNV pairing cell is not used by any panel and is left out.
- sv_snv.md: sv_apobec_pairwise_scatter. bespoke/find_apobec_vignettes.md
  also writes a figure of that name; the committed panel comes from sv_snv.md
  (both last changed in f9508c98). find_apobec_vignettes.md does write
  results/complex_svs/complex_sv_apobec_summary.csv, read here.

Writes:
    figures/complex_svs_apobec/complex_sv_stability.svg         Supp Fig 7
    figures/complex_svs_apobec/sv_with_snv.svg                  Supp Fig 7
    figures/complex_svs_apobec/snv_with_sv.svg                  Supp Fig 7
    figures/complex_svs_apobec/sv_snv_clonality.svg             Supp Fig 7
    figures/complex_svs_apobec/sv_apobec_pairwise_scatter.svg   Supp Fig 7
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import io  # noqa: E402
import itertools  # noqa: E402
import os  # noqa: E402
import warnings  # noqa: E402

import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats  # noqa: E402
import seaborn as sns  # noqa: E402
import wgs_analysis.annotation.position  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

import mmdlp.clones  # noqa: E402
import mmdlp.complexsvs  # noqa: E402
import mmdlp.snvs  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

# Patients in the SV / SNV adjacency panels
ADJACENCY_PATIENT_IDS = ['96548', '93808', '80408', '89016', '52914', '81228', '89588']


# Complex SV stability (complex_sv_heterogeneity.md)

def complex_sv_heterogeneity_summary(results_dir, patient_ids):
    """Per complex SV, breakpoints whose CN change at the breakend differs between clones."""
    all_breakend_cn = []
    all_complex_svs = []
    all_complex_sv_breakpoints = []

    for patient_id in patient_ids:
        try:
            breakend_cn = pd.read_csv(os.path.join(results_dir, f'breakend_cn_{patient_id}.csv'))
            complex_svs = pd.read_csv(os.path.join(results_dir, f'complex_svs_{patient_id}.csv'), dtype={'chromosomes': str})
            complex_sv_breakpoints = pd.read_csv(os.path.join(results_dir, f'complex_sv_breakpoints_{patient_id}.csv'))
        except FileNotFoundError:
            continue

        if breakend_cn.empty or complex_svs.empty or complex_sv_breakpoints.empty:
            continue

        breakend_cn['patient_id'] = patient_id
        complex_svs['patient_id'] = patient_id
        complex_sv_breakpoints['patient_id'] = patient_id

        all_breakend_cn.append(breakend_cn)
        all_complex_svs.append(complex_svs)
        all_complex_sv_breakpoints.append(complex_sv_breakpoints)

    all_breakend_cn = pd.concat(all_breakend_cn, ignore_index=True)
    all_complex_svs = pd.concat(all_complex_svs, ignore_index=True)
    all_complex_sv_breakpoints = pd.concat(all_complex_sv_breakpoints, ignore_index=True)

    print(f'Loaded {len(all_breakend_cn)} breakend CN rows across {all_breakend_cn["patient_id"].nunique()} patients')
    print(f'{len(all_complex_svs)} complex SVs total')

    # CN diff and confidence flags
    all_breakend_cn['median_cn_diff'] = all_breakend_cn['downstream_median_cn'] - all_breakend_cn['upstream_median_cn']
    all_breakend_cn['upstream_high_confidence'] = (
        (all_breakend_cn['upstream_frac_modal'] >= 0.5) &
        (all_breakend_cn['upstream_frac_blacklist'] <= 0.2))
    all_breakend_cn['downstream_high_confidence'] = (
        (all_breakend_cn['downstream_frac_modal'] >= 0.5) &
        (all_breakend_cn['downstream_frac_blacklist'] <= 0.2))
    all_breakend_cn['high_confidence'] = (
        all_breakend_cn['upstream_high_confidence'] &
        all_breakend_cn['downstream_high_confidence'])

    # For each breakend (prediction_id, side, patient_id), determine:
    # 1. Whether all clones have high confidence CN
    # 2. Whether there is heterogeneity (variance > 0 in median_cn_diff across clones)
    breakend_stats = (
        all_breakend_cn
        .groupby(['patient_id', 'prediction_id', 'side'], observed=True)
        .agg(
            n_clones=('obs_id', 'count'),
            n_high_confidence=('high_confidence', 'sum'),
            cn_diff_var=('median_cn_diff', 'var'),
        )
        .reset_index()
    )

    # A breakend is "all high confidence" if all clones pass the filter
    breakend_stats['all_high_confidence'] = (
        breakend_stats['n_high_confidence'] == breakend_stats['n_clones'])

    # A breakend is heterogeneous if it has variance > 0 among high-confidence clones
    hc_breakend_cn = all_breakend_cn[all_breakend_cn['high_confidence']]
    hc_var = (
        hc_breakend_cn
        .groupby(['patient_id', 'prediction_id', 'side'], observed=True)['median_cn_diff']
        .var()
        .rename('hc_cn_diff_var')
        .reset_index()
    )

    breakend_stats = breakend_stats.merge(hc_var, on=['patient_id', 'prediction_id', 'side'], how='left')
    breakend_stats['is_heterogeneous'] = breakend_stats['hc_cn_diff_var'].fillna(0) > 0

    # Aggregate to breakpoint level (both sides must be high confidence for a breakpoint to count)
    breakpoint_stats = (
        breakend_stats
        .groupby(['patient_id', 'prediction_id'])
        .agg(
            all_high_confidence=('all_high_confidence', 'all'),
            any_heterogeneous=('is_heterogeneous', 'any'),
        )
        .reset_index()
    )

    # Merge with complex SV membership
    breakpoint_stats = breakpoint_stats.merge(
        all_complex_sv_breakpoints[['patient_id', 'prediction_id', 'component_id']],
        on=['patient_id', 'prediction_id'],
        how='inner')

    # Aggregate to complex SV level
    breakpoint_stats['high_confidence_and_heterogeneous'] = (
        breakpoint_stats['all_high_confidence'] & breakpoint_stats['any_heterogeneous'])

    complex_sv_summary = (
        breakpoint_stats
        .groupby(['patient_id', 'component_id'])
        .agg(
            n_breakpoints=('prediction_id', 'count'),
            n_high_confidence=('all_high_confidence', 'sum'),
            n_heterogeneous=('high_confidence_and_heterogeneous', 'sum'),
        )
        .reset_index()
    )

    complex_sv_summary['frac_high_confidence'] = (
        complex_sv_summary['n_high_confidence'] / complex_sv_summary['n_breakpoints'])
    complex_sv_summary['frac_heterogeneous'] = np.where(
        complex_sv_summary['n_high_confidence'] > 0,
        complex_sv_summary['n_heterogeneous'] / complex_sv_summary['n_high_confidence'],
        np.nan)
    complex_sv_summary['has_heterogeneity'] = complex_sv_summary['n_heterogeneous'] > 0

    # Merge chromosomes from complex_svs table
    complex_sv_summary = complex_sv_summary.merge(
        all_complex_svs[['patient_id', 'component_id', 'chromosomes']],
        on=['patient_id', 'component_id'],
        how='left')

    complex_sv_summary = complex_sv_summary[[
        'patient_id', 'component_id', 'chromosomes', 'n_breakpoints',
        'n_high_confidence', 'frac_high_confidence',
        'n_heterogeneous', 'frac_heterogeneous', 'has_heterogeneity'
    ]]

    print(f'{len(complex_sv_summary)} complex SVs')
    print(f'{complex_sv_summary["has_heterogeneity"].sum()} with CN heterogeneity')

    # Columns the stored summary also carries; clone_cell_events.py reads heterogeneity_status
    complex_sv_summary['n_chromosomes'] = (complex_sv_summary['chromosomes']).str.split(',').apply(len)
    complex_sv_summary['n_breakpoint_bin'] = pd.cut(
        complex_sv_summary['n_breakpoints'],
        bins=[0, 5, 10, np.inf],
        labels=['1-5', '6-10', '11+']
    )
    complex_sv_summary['heterogeneity_status'] = np.where(
        complex_sv_summary['has_heterogeneity'],
        'Unstable',
        'Stable'
    )

    return complex_sv_summary


def check_stored_summary(results_dir, complex_sv_summary):
    """Warn if the stored heterogeneity summary, read by other figures, is out of date."""
    stored_filename = os.path.join(results_dir, 'complex_sv_heterogeneity_summary.csv')
    stored = pd.read_csv(stored_filename)
    computed = pd.read_csv(io.StringIO(complex_sv_summary.to_csv(index=False)))
    if stored.equals(computed):
        print(f'{stored_filename} matches the computed summary')
    else:
        print(f'WARNING: {stored_filename} differs from the computed summary; '
              'rerun notebooks/complex_svs_apobec/complex_sv_heterogeneity.md to update it')


def plot_complex_sv_stability(complex_sv_summary):
    """Complex SVs by number of breakpoints, split by whether breakpoint CN differs between clones."""
    colors = {'Stable': '#4878d0', 'Unstable': '#ee854a'}

    fig = plt.figure(figsize=(2, 3))
    ax = plt.gca()
    complex_sv_summary.groupby(['n_breakpoint_bin', 'heterogeneity_status']).size().unstack(fill_value=0).plot.bar(ax=ax, stacked=True, color=colors)
    ax.tick_params(axis='x', rotation=0)
    sns.despine()
    sns.move_legend(ax, frameon=False, loc='upper left', bbox_to_anchor=(0.4, 1.), title='')
    plt.ylabel('# Complex SVs')
    plt.xlabel('# breakpoints')
    plt.tight_layout()

    _common.savefig(fig, 'figures/complex_svs_apobec/complex_sv_stability.svg', bbox_inches='tight')


# SV / SNV adjacency (complex_svs.md)

def compute_destruct_clusters(project_dir, patient_id, destruct):
    """Set of clones with reads supporting each SV."""
    reassigned_adata_filename = f'{project_dir}/data/dlp/reassigned_adatas/corrected_reassigned_snv_{patient_id}.h5'
    reassigned_adata = ad.read_h5ad(reassigned_adata_filename)

    destruct_counts_filename = f'{project_dir}/data/dlp/destruct/destruct_counts_{patient_id}.csv.gz'
    destruct_counts = pd.read_csv(destruct_counts_filename)

    destruct_counts = destruct_counts.merge(destruct[['prediction_id']])

    destruct_counts = destruct_counts.merge(
        reassigned_adata.obs.reset_index(drop=True).rename(columns={'brief_cell_id': 'cell_id'})[['cell_id', 'reassigned']])
    destruct_counts['reassigned'] = destruct_counts['reassigned'].astype(str)
    destruct_counts = destruct_counts.groupby(['prediction_id', 'reassigned'])['read_count'].sum().reset_index()

    destruct_matrix = destruct_counts.set_index(['reassigned', 'prediction_id'])['read_count'].unstack(fill_value=0)
    destruct_clusters = (destruct_matrix > 0).apply(lambda row: set(row.index[row].tolist()), axis=0).rename('destruct_clusters')

    return destruct_clusters


def read_snv_data(project_dir, patient_id):
    """SNVs with APOBEC and kataegis flags and the set of clones with > 2 alt reads."""
    reassigned_adata_filename = f'{project_dir}/data/dlp/reassigned_adatas/corrected_reassigned_snv_{patient_id}.h5'
    reassigned_adata = ad.read_h5ad(reassigned_adata_filename)

    sbmclone_adata_filename = f'{project_dir}/data/dlp/anndatas/snvs_{patient_id}.h5'
    snv_adata = ad.read_h5ad(sbmclone_adata_filename)
    snv_adata.var['is_apobec_snv'] = snv_adata.var.apply(lambda row: mmdlp.snvs.is_apobec_snv(row['ref'], row['alt'], row['tri_nucleotide_context']), axis=1)

    snv_adata.obs['reassigned'] = reassigned_adata.obs['reassigned']

    snv_adata = snv_adata[snv_adata.obs['reassigned'].notnull()]

    clust_snv_adata = mmdlp.clones.aggregate_clone_snvs(snv_adata)

    snvs = clust_snv_adata.var.copy()
    snvs['chrom'] = snvs['chromosome']
    snvs['coord'] = snvs['position']
    snvs = snvs.drop(columns=['adjacent_distance'])
    snvs = wgs_analysis.annotation.position.annotate_adjacent_distance(snvs)
    clust_snv_adata.var['adjacent_distance'] = snvs['adjacent_distance']
    clust_snv_adata.var['is_kataegis_snv'] = clust_snv_adata.var['adjacent_distance'] <= 1000
    clust_snv_adata.var['is_kataegis_apobec_snv'] = clust_snv_adata.var['is_kataegis_snv'] & clust_snv_adata.var['is_apobec_snv']
    clust_snv_adata.var['clusters'] = (clust_snv_adata.to_df('alt') > 2).apply(lambda row: set(row.index[row].tolist()), axis=0)
    clust_snv_adata = clust_snv_adata[:, clust_snv_adata.var['clusters'].apply(len) > 0]

    return clust_snv_adata.var.reset_index()


def compute_close_breakends_snvs(destruct, snvs):
    """SV / SNV pairs with an SV breakend within 10 kb of the SNV."""
    # Transform destruct into breakends table
    df1 = destruct[['prediction_id', 'chromosome_1', 'strand_1', 'position_1']].copy()
    df1['breakend'] = 1
    df1 = df1.rename(columns={'chromosome_1': 'chromosome', 'strand_1': 'strand', 'position_1': 'position'})

    df2 = destruct[['prediction_id', 'chromosome_2', 'strand_2', 'position_2']].copy()
    df2['breakend'] = 2
    df2 = df2.rename(columns={'chromosome_2': 'chromosome', 'strand_2': 'strand', 'position_2': 'position'})

    breakends_df = pd.concat([df1, df2], ignore_index=True)

    # Find breakends within 10000 bp of SNVs
    distance = 10000
    results = []

    for idx, breakend in breakends_df.iterrows():
        chrom = breakend['chromosome']
        pos = breakend['position']
        pred_id = breakend['prediction_id']

        snvs_on_chrom = snvs[snvs['chromosome'] == chrom]
        close_snvs = snvs_on_chrom[abs(snvs_on_chrom['position'] - pos) <= distance]

        for snv_idx in close_snvs['snv_id'].values:
            results.append({'prediction_id': pred_id, 'snv_id': snv_idx})

    close_breakends_snvs = pd.DataFrame(results)
    close_breakends_snvs = close_breakends_snvs.merge(snvs[['snv_id', 'is_apobec_snv', 'is_kataegis_snv', 'is_kataegis_apobec_snv']])
    close_breakends_snvs = close_breakends_snvs.merge(destruct[['prediction_id', 'is_complex_sv_breakpoint']])

    return close_breakends_snvs


def load_adjacency_data(project_dir, patient_ids):
    """Per patient SVs, SNVs, adjacent SV / SNV pairs and SV clone sets, computed once."""
    data = {}
    for patient_id in patient_ids:
        destruct = mmdlp.complexsvs.load_breakpoints(patient_id)
        snv_data = read_snv_data(project_dir, patient_id)
        data[patient_id] = dict(
            destruct=destruct,
            snv_data=snv_data,
            close_breakends_snvs=compute_close_breakends_snvs(destruct, snv_data),
            destruct_clusters=compute_destruct_clusters(project_dir, patient_id, destruct),
        )
    return data


def paired_tests(data, group_col, value_col, order, patient_col='patient_id'):
    """Paired (by patient) Wilcoxon signed-rank tests for all pairs of groups, Holm corrected,
    plus an omnibus Friedman test when there are more than two groups."""
    wide = data.pivot(index=patient_col, columns=group_col, values=value_col)[order]

    rows = []
    for a, b in itertools.combinations(order, 2):
        pair = wide[[a, b]].dropna()
        diff = pair[b] - pair[a]
        if len(pair) > 0 and (diff != 0).any():
            stat, pval = scipy.stats.wilcoxon(pair[b], pair[a])
        else:
            stat, pval = np.nan, np.nan
        rows.append({
            'group_1': a, 'group_2': b, 'n_patients': len(pair),
            'mean_1': pair[a].mean(), 'mean_2': pair[b].mean(),
            'mean_diff (2-1)': diff.mean(), 'n_patients_higher_in_2': int((diff > 0).sum()),
            'wilcoxon_stat': stat, 'p_value': pval,
        })
    table = pd.DataFrame(rows)

    valid = table['p_value'].notnull()
    table['p_adj_holm'] = np.nan
    if valid.any():
        table.loc[valid, 'p_adj_holm'] = multipletests(
            table.loc[valid, 'p_value'].values, method='holm')[1]

    omnibus = None
    if len(order) > 2:
        complete = wide.dropna()
        if len(complete) > 1:
            stat, pval = scipy.stats.friedmanchisquare(*[complete[c] for c in order])
            omnibus = pd.DataFrame([{
                'test': 'Friedman', 'n_patients': len(complete), 'statistic': stat, 'p_value': pval}])

    return table, omnibus


def print_tests(title, data, group_col, value_col, order):
    table, omnibus = paired_tests(data, group_col, value_col, order)
    print(f'=== {title} ===')
    if omnibus is not None:
        print(omnibus.to_string(index=False, float_format='{:.4g}'.format))
        print()
    print(table.to_string(index=False, float_format='{:.4g}'.format))
    print()


def plot_sv_with_snv(adjacency):
    """Per patient fraction of simple and complex SVs with an SNV within 10 kb."""
    sv_counts = []
    prop_sv_with_snv = []

    for patient_id, d in adjacency.items():
        destruct = d['destruct'].copy()
        close_breakends_snvs = d['close_breakends_snvs']

        destruct['is_snv'] = destruct['prediction_id'].isin(close_breakends_snvs['prediction_id'].unique())
        destruct['snv_class'] = destruct['is_snv'].map({False: 'No close SNV', True: 'Close SNV'})
        destruct['sv_class'] = destruct['is_complex_sv_breakpoint'].map({False: 'Simple SV', True: 'Complex SV'})
        sv_counts.append(
            destruct.groupby('sv_class')
            .agg(n_sv=('prediction_id', 'size'), match_rate=('is_snv', 'mean'))
            .reset_index()
            .assign(patient_id=patient_id)
        )
        prop_sv_with_snv.append(destruct.groupby(['sv_class'])['is_snv'].mean().reset_index().assign(patient_id=patient_id))

    sv_counts = pd.concat(sv_counts, ignore_index=True)
    prop_sv_with_snv = pd.concat(prop_sv_with_snv, axis=0, ignore_index=True)

    sv_wide = sv_counts.pivot(index='patient_id', columns='sv_class', values='match_rate').reset_index()
    sv_wide = sv_wide.merge(
        sv_counts.pivot(index='patient_id', columns='sv_class', values='n_sv').add_prefix('n_').reset_index(),
        on='patient_id',
    )
    sv_wide['n_total_sv'] = sv_wide['n_Simple SV'] + sv_wide['n_Complex SV']
    sv_wide = sv_wide.sort_values('n_Complex SV', ascending=False).reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(3, 5), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    simple_color = '0.65'
    complex_color = '#095256'
    bar_w = 0.38
    x = np.arange(len(sv_wide))

    ax = axes[0]
    ax.bar(x - bar_w / 2, sv_wide['Simple SV'], width=bar_w, color=simple_color, label='Simple')
    ax.bar(x + bar_w / 2, sv_wide['Complex SV'], width=bar_w, color=complex_color, label='Complex')
    ax.set_ylim(0, 1)
    ax.set_ylabel('Proportion with adjacent SNV')
    sns.despine(ax=ax)

    ax = axes[1]
    ax.bar(x - bar_w / 2, sv_wide['n_Simple SV'], width=bar_w, bottom=0.1, color=simple_color)
    ax.bar(x + bar_w / 2, sv_wide['n_Complex SV'], width=bar_w, bottom=0.1, color=complex_color)
    ax.set_yscale('log')
    ax.set_ylim(1, None)
    ax.set_ylabel('SV count')
    ax.set_xlabel('Patient')
    ax.set_xticks(x)
    ax.set_xticklabels(sv_wide['patient_id'], rotation=45, ha='right')
    sns.despine(ax=ax)

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, title='SV Type', frameon=False, loc='lower left', ncol=1, bbox_to_anchor=(0.5, 0.7))

    _common.savefig(fig, 'figures/complex_svs_apobec/sv_with_snv.svg', bbox_inches='tight')

    print_tests(
        'Proportion of SVs with adjacent SNV: simple vs complex',
        prop_sv_with_snv, 'sv_class', 'is_snv', ['Simple SV', 'Complex SV'])


def plot_snv_with_sv(adjacency):
    """Per patient fraction of SNVs of each class with an SV breakend within 10 kb."""
    snv_counts = []
    prop_snv_with_sv = []

    for patient_id, d in adjacency.items():
        close_breakends_snvs = d['close_breakends_snvs']

        snvs = d['snv_data'].copy()
        snvs['is_breakpoint'] = snvs['snv_id'].isin(close_breakends_snvs['snv_id'].unique())

        snvs['snv_class'] = 'Neither'
        snvs.loc[snvs['is_apobec_snv'], 'snv_class'] = 'APOBEC'
        snvs.loc[snvs['is_kataegis_snv'], 'snv_class'] = 'Kataegis'
        snvs.loc[snvs['is_kataegis_apobec_snv'], 'snv_class'] = 'Kataegis+APOBEC'
        snv_counts.append(
            snvs.groupby('snv_class')
            .agg(n_snv=('snv_id', 'size'), match_rate=('is_breakpoint', 'mean'))
            .reset_index()
            .assign(patient_id=patient_id)
        )
        prop_snv_with_sv.append(snvs.groupby('snv_class')['is_breakpoint'].mean().reset_index().assign(patient_id=patient_id))

    snv_counts = pd.concat(snv_counts, ignore_index=True)
    prop_snv_with_sv = pd.concat(prop_snv_with_sv, axis=0, ignore_index=True)

    # Same barplot style as SV panel: fractions (top) and counts (bottom) for SNV classes
    snv_order = ['Neither', 'APOBEC', 'Kataegis', 'Kataegis+APOBEC']
    snv_class_colors = {
        'Neither': '#7f7f7f',
        'APOBEC': '#095256',
        'Kataegis': '#087f8c',
        'Kataegis+APOBEC': '#5aaa95',
    }

    snv_wide_rate = (
        snv_counts.pivot(index='patient_id', columns='snv_class', values='match_rate')
        .reindex(columns=snv_order)
    )
    snv_wide_count = (
        snv_counts.pivot(index='patient_id', columns='snv_class', values='n_snv')
        .reindex(columns=snv_order)
    )
    snv_total = snv_wide_count.sum(axis=1).rename('n_total_snv')

    snv_plot = (
        snv_wide_rate
        .merge(snv_wide_count.add_prefix('n_'), left_index=True, right_index=True)
        .merge(snv_total, left_index=True, right_index=True)
        .reset_index()
        .sort_values('n_total_snv', ascending=False)
        .reset_index(drop=True)
    )
    fig, axes = plt.subplots(2, 1, figsize=(5, 5), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    offsets = np.array([-0.27, -0.09, 0.09, 0.27])
    bar_w = 0.16
    x = np.arange(len(snv_plot))

    ax = axes[0]
    for cls, off in zip(snv_order, offsets):
        ax.bar(
            x + off,
            snv_plot[cls],
            width=bar_w,
            color=snv_class_colors[cls],
            label=cls,
        )
    ax.set_ylim(0, 1)
    ax.set_ylabel('Proportion with adjacent SV')
    sns.despine(ax=ax)

    ax = axes[1]
    for cls, off in zip(snv_order, offsets):
        ax.bar(
            x + off,
            snv_plot[f'n_{cls}'],
            width=bar_w,
            color=snv_class_colors[cls],
            bottom=0.1,
        )
    ax.set_yscale('log')
    ax.set_ylim(1, None)
    ax.set_ylabel('SNV count')
    ax.set_xlabel('Patient')
    ax.set_xticks(x)
    ax.set_xticklabels(snv_plot['patient_id'], rotation=45, ha='right')
    sns.despine(ax=ax)

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, title='SNV Type', frameon=False, loc='lower left', ncol=1, bbox_to_anchor=(0.6, 0.5))

    _common.savefig(fig, 'figures/complex_svs_apobec/snv_with_sv.svg', bbox_inches='tight')

    print_tests(
        'Proportion of SNVs with adjacent SV by SNV class',
        prop_snv_with_sv, 'snv_class', 'is_breakpoint', ['Neither', 'APOBEC', 'Kataegis', 'Kataegis+APOBEC'])


def build_pair_level_match_data(adjacency):
    """Adjacent SV / SNV pairs with the clone sets of each and whether they match."""
    rows = []
    for patient_id, d in adjacency.items():
        snv_data = d['snv_data']

        data = d['close_breakends_snvs'].merge(
            snv_data[['snv_id', 'clusters']], on='snv_id', how='left')
        data = data.merge(
            d['destruct_clusters'].reset_index(), on='prediction_id', how='left')
        data = data[['clusters', 'destruct_clusters']].dropna().copy()
        data['patient_id'] = patient_id
        data['is_match'] = data['clusters'] == data['destruct_clusters']
        rows.append(data)

    return pd.concat(rows, ignore_index=True)


def clonality_match_permutation_test(pair_data, n_perm=10000, seed=0):
    """Observed clone set match rate against random pairing within patients, one sided."""
    rng = np.random.default_rng(seed)

    observed_total_matches = int(pair_data['is_match'].sum())
    observed_total_pairs = len(pair_data)
    observed_rate = observed_total_matches / observed_total_pairs

    null_total_matches = np.zeros(n_perm, dtype=int)

    for patient_id, grp in pair_data.groupby('patient_id', sort=False):
        sv_labels = grp['destruct_clusters'].to_numpy()
        snv_labels = grp['clusters'].to_numpy()

        null_total_matches += np.array([
            np.sum(sv_labels == rng.permutation(snv_labels))
            for _ in range(n_perm)
        ])

    null_rates = null_total_matches / observed_total_pairs
    p_value = (1 + np.sum(null_total_matches >= observed_total_matches)) / (n_perm + 1)

    overall = pd.DataFrame([{
        'n_pairs': observed_total_pairs,
        'observed_match_rate': observed_rate,
        'null_mean_match_rate': float(null_rates.mean()),
        'observed_minus_null_mean': float(observed_rate - null_rates.mean()),
        'null_rate_q025': float(np.quantile(null_rates, 0.025)),
        'null_rate_q975': float(np.quantile(null_rates, 0.975)),
        'p_value_one_sided_greater': float(p_value),
        'n_permutations': int(n_perm),
    }])

    per_patient = (
        pair_data.groupby('patient_id')
        .agg(n_pairs=('is_match', 'size'),
             observed_match_rate=('is_match', 'mean'))
        .reset_index()
        .sort_values('n_pairs', ascending=False)
    )

    return overall, per_patient


def plot_sv_snv_clonality(pair_match_data):
    """Per patient clone set match rate of adjacent SV / SNV pairs, observed and under random pairing."""
    rng = np.random.default_rng(1)
    patient_rows = []
    per_patient_perm = 2000

    for patient_id, grp in pair_match_data.groupby('patient_id', sort=False):
        sv_labels = grp['destruct_clusters'].to_numpy()
        snv_labels = grp['clusters'].to_numpy()

        obs_rate = np.mean(sv_labels == snv_labels)
        rand_rates = np.array([
            np.mean(sv_labels == rng.permutation(snv_labels))
            for _ in range(per_patient_perm)
        ])

        patient_rows.append({
            'patient_id': patient_id,
            'n_pairs': len(grp),
            'observed_rate': obs_rate,
            'random_mean': rand_rates.mean(),
            'random_q025': np.quantile(rand_rates, 0.025),
            'random_q975': np.quantile(rand_rates, 0.975),
        })

    patient_plot_bars = pd.DataFrame(patient_rows).sort_values('n_pairs', ascending=False).reset_index(drop=True)
    random_color = '0.7'
    observed_color = '#095256'
    count_color = '#087f8c'
    bar_w = 0.36
    x = np.arange(len(patient_plot_bars))

    fig, axes = plt.subplots(2, 1, figsize=(3, 5), sharex=True, gridspec_kw={'height_ratios': [2, 1]})

    ax = axes[0]
    ax.bar(
        x - bar_w / 2,
        patient_plot_bars['random_mean'],
        width=bar_w,
        color=random_color,
        label='Random',
    )
    ax.bar(
        x + bar_w / 2,
        patient_plot_bars['observed_rate'],
        width=bar_w,
        color=observed_color,
        label='Observed',
    )

    rand_center = x - bar_w / 2
    rand_yerr = np.vstack([
        patient_plot_bars['random_mean'] - patient_plot_bars['random_q025'],
        patient_plot_bars['random_q975'] - patient_plot_bars['random_mean'],
    ])
    ax.errorbar(
        rand_center,
        patient_plot_bars['random_mean'],
        yerr=rand_yerr,
        fmt='none',
        ecolor='0.3',
        elinewidth=1,
        capsize=2,
        capthick=1,
        zorder=5,
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel('Match rate')
    sns.despine(ax=ax)

    ax = axes[1]
    ax.bar(x, patient_plot_bars['n_pairs'], width=0.58, color=count_color, bottom=0.1)
    ax.set_yscale('log')
    ax.set_ylim(1, None)
    ax.set_ylabel('# Adjacent SNV/SV pairs')
    ax.set_xlabel('Patient')
    ax.set_xticks(x)
    ax.set_xticklabels(patient_plot_bars['patient_id'], rotation=45, ha='right')
    sns.despine(ax=ax)

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, frameon=False, loc='lower left', ncol=1, bbox_to_anchor=(0.6, 0.6))

    _common.savefig(fig, 'figures/complex_svs_apobec/sv_snv_clonality.svg', bbox_inches='tight')


def print_per_patient_clonality_tests(pair_match_data):
    """Per-patient permutation p-values (one-sided: observed > random), with BH-FDR q-values."""
    rng = np.random.default_rng(2)
    per_patient_test_rows = []
    per_patient_test_perm = 10000

    for patient_id, grp in pair_match_data.groupby('patient_id', sort=False):
        sv_labels = grp['destruct_clusters'].to_numpy()
        snv_labels = grp['clusters'].to_numpy()
        obs_rate = np.mean(sv_labels == snv_labels)

        rand_rates = np.array([
            np.mean(sv_labels == rng.permutation(snv_labels))
            for _ in range(per_patient_test_perm)
        ])
        p_one_sided = (1 + np.sum(rand_rates >= obs_rate)) / (per_patient_test_perm + 1)

        per_patient_test_rows.append({
            'patient_id': patient_id,
            'n_pairs': len(grp),
            'observed_rate': obs_rate,
            'random_mean': rand_rates.mean(),
            'effect_observed_minus_random': obs_rate - rand_rates.mean(),
            'p_value_one_sided_greater': p_one_sided,
        })

    per_patient_test = pd.DataFrame(per_patient_test_rows).sort_values('n_pairs', ascending=False).reset_index(drop=True)
    per_patient_test['q_value_bh'] = multipletests(
        per_patient_test['p_value_one_sided_greater'].values, method='fdr_bh')[1]
    per_patient_test['signif_q_lt_0_05'] = per_patient_test['q_value_bh'] < 0.05

    print('=== Per-patient permutation tests (observed > random), BH-FDR corrected ===')
    print(per_patient_test.to_string(index=False, float_format='{:.4g}'.format))


# SV and APOBEC SNV counts (sv_snv.md)

def _residualize(values, covariate):
    X = np.column_stack([np.ones(len(covariate)), covariate])
    beta = np.linalg.lstsq(X, values, rcond=None)[0]
    return values - X @ beta


def partial_spearman(x, y, covariate):
    """Spearman correlation of x and y with the rank of log coverage regressed out of both."""
    xr = scipy.stats.rankdata(x)
    yr = scipy.stats.rankdata(y)
    cr = scipy.stats.rankdata(np.log1p(covariate))
    x_res = _residualize(xr, cr)
    y_res = _residualize(yr, cr)
    return scipy.stats.spearmanr(x_res, y_res)


def sv_snv_counts(project_dir):
    """Per MM patient complex and simple SV counts, SNV counts by class, and mean coverage."""
    patient_info = pd.read_csv(_common.repo_path('metadata/tables/patient_info.csv'))
    patient_info = patient_info[patient_info['stage'].isin(['NDMM', 'RRMM'])]

    coverage_data = pd.read_csv(_common.repo_path('tables/experiments.csv'))
    coverage_data = coverage_data[['isabl_patient_id', 'coverage_filtered']]
    coverage_data = coverage_data.groupby('isabl_patient_id')['coverage_filtered'].mean().reset_index()

    patient_info = patient_info.merge(coverage_data, on='isabl_patient_id', how='left')

    patient_ids = patient_info['isabl_patient_id'].unique().tolist()

    cohort_complex_svs = mmdlp.complexsvs.load_cohort_complex_svs(sorted(patient_ids))

    complex_sv_apobec = pd.read_csv(f'{project_dir}/results/complex_svs/complex_sv_apobec_summary.csv')
    complex_sv_apobec = complex_sv_apobec[complex_sv_apobec['patient_id'].isin(patient_ids)]

    # Non-complex SVs are the filtered breakpoints that do not belong to a complex SV
    noncomplex_sv_counts = {}
    for patient_id in sorted(patient_ids):
        _, patient_sv_breakpoints, _, _ = mmdlp.complexsvs.load_complex_sv_tables(patient_id)
        complex_components = set(cohort_complex_svs.query(f'patient_id == "{patient_id}"')['component_id'])
        noncomplex_sv_counts[patient_id] = int((~patient_sv_breakpoints['component_id'].isin(complex_components)).sum())

    corr_df = complex_sv_apobec.copy()
    corr_df['noncomplex_sv_count'] = corr_df['patient_id'].map(noncomplex_sv_counts).fillna(0).astype(int)

    # Clustered SNVs are within 1 kb of another SNV
    clustered_snv_counts = {}
    total_snv_counts = {}
    for patient_id in sorted(patient_ids):
        sbmclone_adata_filename = f'{project_dir}/data/dlp/anndatas/snvs_{patient_id}.h5'
        snvs = ad.read_h5ad(sbmclone_adata_filename).var[['chromosome', 'position']].copy()
        snvs['position'] = snvs['position'].astype(int)
        snvs = snvs.sort_values(['chromosome', 'position'])
        prev_dist = snvs.groupby('chromosome')['position'].diff().abs()
        next_dist = snvs.groupby('chromosome')['position'].diff(-1).abs()
        adjacent_distance = pd.concat([prev_dist, next_dist], axis=1).min(axis=1).fillna(float('inf'))
        clustered_snv_counts[patient_id] = int((adjacent_distance <= 1000).sum())
        total_snv_counts[patient_id] = int(len(snvs))

    corr_df['clustered_snv_count'] = corr_df['patient_id'].map(clustered_snv_counts).fillna(0).astype(int)
    corr_df['total_snv_count'] = corr_df['patient_id'].map(total_snv_counts).fillna(0).astype(int)
    corr_df['apobec_snv_count'] = corr_df['total_apobec_snv_count']
    corr_df['clustered_and_apobec_snv_count'] = corr_df['clustered_apobec_snv_count']
    corr_df['neither_snv_count'] = (
        corr_df['total_snv_count']
        - (
            corr_df['clustered_snv_count']
            + corr_df['apobec_snv_count']
            - corr_df['clustered_and_apobec_snv_count']
        )
    ).clip(lower=0).astype(int)

    coverage_lookup = (
        patient_info[['isabl_patient_id', 'coverage_filtered']]
        .rename(columns={'isabl_patient_id': 'patient_id'})
        .assign(patient_id=lambda d: d['patient_id'].astype(str))
    )
    corr_df['patient_id'] = corr_df['patient_id'].astype(str)
    corr_df = corr_df.merge(coverage_lookup, on='patient_id', how='left')
    corr_df['coverage_filtered'] = pd.to_numeric(corr_df['coverage_filtered'], errors='coerce')

    return corr_df


def plot_sv_apobec_pairwise_scatter(corr_df):
    """SV counts against SNV counts by class, with coverage adjusted partial Spearman correlations."""
    sv_columns = {
        'complex_sv_count': 'Complex\nSV',
        'noncomplex_sv_count': 'Simple\nSV',
    }
    snv_columns = {
        'clustered_snv_count': 'Clustered\nSNV',
        'apobec_snv_count': 'APOBEC\nSNV',
        'clustered_and_apobec_snv_count': 'Clustered + APOBEC\nSNV',
        'neither_snv_count': 'Neither clustered\nnor APOBEC\nSNV',
    }
    snv_column_order = [
        'clustered_and_apobec_snv_count',
        'clustered_snv_count',
        'apobec_snv_count',
        'neither_snv_count',
    ]

    fig, axes = plt.subplots(
        len(sv_columns), len(snv_column_order), figsize=(7., 3.), sharex='col', sharey='row')

    scientific_formatter = mticker.ScalarFormatter(useMathText=True)
    scientific_formatter.set_scientific(True)
    scientific_formatter.set_powerlimits((0, 0))

    results = []
    for row_idx, sv_col in enumerate(sv_columns):
        for col_idx, snv_col in enumerate(snv_column_order):
            ax = axes[row_idx, col_idx]
            valid = corr_df[[sv_col, snv_col, 'coverage_filtered']].dropna()
            rho, rho_p = partial_spearman(
                valid[sv_col].to_numpy(),
                valid[snv_col].to_numpy(),
                valid['coverage_filtered'].to_numpy(),
            )
            rho_p_2sf = float(f'{rho_p:.1e}')
            p_text = scientific_formatter.format_data(rho_p_2sf)
            results.append({
                'sv': sv_col, 'snv': snv_col, 'n': len(valid),
                'partial_spearman_rho': rho, 'partial_spearman_p': rho_p,
            })

            ax.scatter(corr_df[snv_col], corr_df[sv_col], alpha=0.7, lw=0)
            ax.tick_params(axis='both')
            ax.text(
                0.1,
                0.98,
                f'$ρ={rho:.2f}$\np$={p_text}$',
                transform=ax.transAxes,
                ha='left',
                va='top',
            )
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

    for col_idx, snv_col in enumerate(snv_column_order):
        label = snv_columns[snv_col]
        axes[-1, col_idx].set_xlabel(f'{label} count')
        nudge = axes[-1, col_idx].get_xlim()[1] * 0.03
        axes[-1, col_idx].set_xlim(-nudge, None)

    for row_idx, label in enumerate(sv_columns.values()):
        axes[row_idx, 0].set_ylabel(f'{label} count')

    fig.suptitle('Association between SVs and APOBEC SNVs')
    _common.savefig(fig, 'figures/complex_svs_apobec/sv_apobec_pairwise_scatter.svg', bbox_inches='tight')

    print(pd.DataFrame(results).to_string(index=False))


def main():
    _common.setup(__doc__.split('\n\n')[0])
    project_dir = _common.project_dir()

    # Complex SV stability, computed over all patients, plotted for NDMM and RRMM
    results_dir = os.path.join(project_dir, 'results', 'complex_svs')
    patient_info = pd.read_csv(_common.repo_path('metadata/tables/patient_info.csv'))
    complex_sv_summary = complex_sv_heterogeneity_summary(
        results_dir, patient_info['isabl_patient_id'].astype(str).tolist())
    check_stored_summary(results_dir, complex_sv_summary)
    # Supp Fig 8B shows NDMM and RRMM patients only, like Supp Fig 8C-G
    mm_patient_ids = patient_info.loc[patient_info['stage'].isin(['NDMM', 'RRMM']), 'isabl_patient_id'].astype(str)
    plot_complex_sv_stability(complex_sv_summary[complex_sv_summary['patient_id'].astype(str).isin(mm_patient_ids)])

    # SV / SNV adjacency, in the patients with most complex SVs
    adjacency = load_adjacency_data(project_dir, ADJACENCY_PATIENT_IDS)
    plot_sv_with_snv(adjacency)
    plot_snv_with_sv(adjacency)

    pair_match_data = build_pair_level_match_data(adjacency)
    overall_test, per_patient_summary = clonality_match_permutation_test(
        pair_match_data, n_perm=10000, seed=0)
    print('=== Pair-level permutation test: observed clonality match > random within-patient pairing ===')
    print(overall_test.to_string(index=False, float_format='{:.4g}'.format))
    print()
    print('=== Per-patient pair counts and observed match rates ===')
    print(per_patient_summary.to_string(index=False, float_format='{:.4g}'.format))

    plot_sv_snv_clonality(pair_match_data)
    print_per_patient_clonality_tests(pair_match_data)

    # SV and APOBEC SNV counts, over MM patients
    plot_sv_apobec_pairwise_scatter(sv_snv_counts(project_dir))


if __name__ == '__main__':
    main()
