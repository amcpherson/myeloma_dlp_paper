#!/usr/bin/env python
"""Cell specific CN events relative to each cell's clone: rates, genome profile, and outcome association.

Replaces notebooks/cn_events/explore_clone_cell_events.md. The notebook's
exploratory cells (per patient event heatmaps, single event profiles, the
inconsistent event count) are not saved to any panel and are left out.

Events are merged across patients by merge_clone_cell_events and already
filtered per patient by filter_clone_cell_events (which excludes problem,
outlier and WGD cells and applies the ratio_valid_bins cutoff), in
pipelines/dlp/rules/cohort_cn_events.smk.

Writes:
    figures/clonecellevents/cell_loss_gain_events_profile.svg                   Fig 3
    figures/clonecellevents/cell_loss_gain_events_rates_not_chrom_gains.svg     Fig 3
    figures/clonecellevents/chrom_gain_hyperdiploid_status.svg                  Fig 3
    figures/cnevents/clone_cell_events_progression.svg                          Fig 7
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import itertools  # noqa: E402
import warnings  # noqa: E402

import anndata as ad  # noqa: E402
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats  # noqa: E402
import seaborn as sns  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import mmdlp.cnchanges  # noqa: E402
import mmdlp.cnplots  # noqa: E402
import mmdlp.cohort  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

CHROMOSOMES = [str(a) for a in range(1, 23)] + ['X']

# Seed for seaborn's bootstrapped 95% CI error bars. The notebook left it unset, so its
# error bars changed slightly on every run.
BOOTSTRAP_SEED = 0

# Single cell features in the outcome matrix
MATRIX_COLS = [
    '16q_loss', '1q_gain',
    'arm_gain', 'arm_loss',
    'chromosome_loss', 'chromosome_gain',
    'hyperdiploid_gain', 'non_hyperdiploid_gain',
    'compound_arm_gain', 'compound_arm_loss',
    'compound_segment_gain', 'compound_segment_loss',
    'compound_chromosome_gain', 'compound_chromosome_loss',
    'segment_gain', 'segment_loss',
    'outlier_cell_fraction',
    'wgd_cell_fraction',
]

# Patient level features in the outcome matrix
MATRIX_COLS2 = [
    'hyperdiploid_cell_fraction',
    'stable_complex_sv',
    'unstable_complex_sv',
    'clustered_apobec_snv_count',
    'total_apobec_snv_count',
    'median_fga',
]


def load_patient_info():
    patient_info = mmdlp.cohort.read_patient_info(str(_common.REPO_DIR), clinical_columns=['outcomes', 'PFS_time', 'PFS_code'])

    # Remove 110354 because it has too few cells
    patient_info = patient_info[~patient_info['patient_id'].isin(['110354'])]

    patient_info.loc[patient_info['stage'] == 'RRMM', 'PFS_time'] = 0.
    patient_info.loc[patient_info['stage'] == 'RRMM', 'PFS_code'] = 1

    return patient_info


def load_events(project_dir, patient_ids):
    """Cell specific events in <= 10 cells, analysed cell counts, outlier and WGD cells, bins."""
    problematic_cells = pd.read_csv(_common.repo_path('annotation/dlp/problem_cells.csv'))

    # outlier and WGD cells are pipeline outputs on the data volume, produced by
    # summarize_cell_event_counts. problem_cells.csv above is curated annotation in the repo.
    cn_events_dir = f'{project_dir}/data/dlp/cn_events'

    outlier_cells = pd.read_csv(f'{cn_events_dir}/outlier_cells.csv')
    wgd_cells = pd.read_csv(f'{cn_events_dir}/wgd_cells.csv')

    events = pd.read_csv(
        f'{cn_events_dir}/clone_cell_events.csv.gz', low_memory=False, dtype={'chr': str})

    # Filter to events in <= 10 cells
    events = events[events['cell_count'] <= 10]

    # Cells analysed, the denominator for cohort fractions. Derived from the same filtered
    # population the events come from, so numerator and denominator agree.
    analysed_cells = mmdlp.cohort.filter_cells(
        pd.read_csv(f'{cn_events_dir}/cell_event_counts.csv'),
        problematic_cell_ids=problematic_cells['cell_id'].values,
        outlier_cell_ids=outlier_cells['cell_id'].values,
        wgd_cell_ids=wgd_cells['cell_id'].values,
    )
    cell_counts = mmdlp.cohort.summarize_cell_counts(analysed_cells)

    # Bin annotations, taken from any one patient since the bins are shared
    var_data = ad.read_h5ad(
        f'{project_dir}/data/dlp/reassigned_adatas/reassigned_cna_{patient_ids[0]}.h5').var[[
            'chr', 'start', 'end',
            'gc', 'cyto_band_name',
            'cyto_band_giemsa_stain', 'arm',
            'replication_timing',
        ]]

    return events, cell_counts, outlier_cells, wgd_cells, problematic_cells, var_data


def accumulate_events(bins, patient_ids, events):
    """Number of events covering each bin, per patient."""
    data = pd.DataFrame(0, index=patient_ids, columns=bins.index)
    for idx, row in events.iterrows():
        if row['patient_id'] not in patient_ids:
            continue
        data.loc[
            row['patient_id'],
            (bins['chr'] == row['chr']) &
            (bins['start'] >= row['start']) &
            (bins['end'] <= row['end'])] += 1

    return ad.AnnData(pd.DataFrame(data), var=bins)


def plot_events_profile(events, cell_counts, var_data, ndmm_patient_ids):
    """Mean per patient rate of gain (up) and loss (down) events covering each bin, NDMM."""
    bins = var_data.copy()

    gain_adata = accumulate_events(
        bins,
        ndmm_patient_ids,
        events[events['kind'] == 'gain'])

    loss_adata = accumulate_events(
        bins,
        ndmm_patient_ids,
        events[events['kind'] == 'loss'])

    for adata in (gain_adata, loss_adata):
        adata.obs['total_cell_count'] = cell_counts.set_index('patient_id')['total_cell_count']

    gain_adata.var['score'] = np.nanmean(
        gain_adata.X / gain_adata.obs['total_cell_count'].values[:, np.newaxis],
        axis=0)
    loss_adata.var['score'] = np.nanmean(
        loss_adata.X / loss_adata.obs['total_cell_count'].values[:, np.newaxis],
        axis=0)

    fig, ax = plt.subplots(figsize=(14, 3), dpi=150)

    mmdlp.cnplots.plot_filled_genome_profile(
        gain_adata.var,
        y='score',
        color='#d93838',
        invert=False,
        ax=ax,
        rect_kws=dict(linewidth=0.2, antialiased=False),
        rasterized=True,
    )

    mmdlp.cnplots.plot_filled_genome_profile(
        loss_adata.var,
        y='score',
        color='#383dd9',
        invert=True,
        ax=ax,
        rect_kws=dict(linewidth=0.2, antialiased=False),
        rasterized=True,
    )

    ax.axhline(0, color='k', linewidth=0.7)
    ax.set_ylabel('Score')
    ax.set_xlabel('Genome')
    ax.set_title('Gains up (red) and losses down (blue)')

    max_gain = gain_adata.var['score'].max()
    max_loss = loss_adata.var['score'].max()
    ax.set_ylim(-max_loss * 1.05, max_gain * 1.05)

    sns.despine(ax=ax, trim=False)
    plt.tight_layout()

    _common.savefig(fig, 'figures/clonecellevents/cell_loss_gain_events_profile.svg', bbox_inches='tight', dpi=300)


def event_rates_per_patient(events, cell_counts, ndmm_patient_ids):
    """Per cell rate of each arm and chromosome event, NDMM patients, zero filled."""
    # Omit segments and events on y
    plot_data = events[
        (events['chr'].isin(CHROMOSOMES)) &
        (events['region'] != 'segment')
    ]

    plot_data = (
        plot_data
            .groupby(['patient_id', 'chr', 'region', 'kind'])
            .size().rename('count').reset_index())

    plot_data = plot_data.merge(cell_counts[['patient_id', 'total_cell_count']], on='patient_id', how='left', validate='m:1')

    plot_data['event_name'] = plot_data['kind'].map({'gain': '+', 'loss': '-'})
    plot_data['event_name'] += plot_data['chr']
    plot_data.loc[plot_data['region'] == 'p-arm', 'event_name'] += 'p'
    plot_data.loc[plot_data['region'] == 'q-arm', 'event_name'] += 'q'

    plot_data['rate'] = plot_data['count'] / plot_data['total_cell_count']

    # Expand to include zero counts for missing events
    plot_data = plot_data.set_index(['event_name', 'chr', 'kind', 'region', 'patient_id'])['rate'].unstack(fill_value=0).stack().rename('rate').reset_index()

    # Restrict to NDMM patients
    plot_data = plot_data[plot_data['patient_id'].isin(ndmm_patient_ids)]

    return plot_data


def plot_event_rates_not_chrom_gains(plot_data):
    plot_data2 = plot_data[
        ~((plot_data['region'] == 'chromosome') & (plot_data['kind'] == 'gain'))]

    # Order by event name total count
    event_name_order = plot_data2.groupby('event_name')['rate'].mean().sort_values(ascending=False).index[:10]

    fig = plt.figure(figsize=(4, 3))
    ax = sns.barplot(
        data=plot_data2, x='event_name', y='rate', hue='kind',
        palette={'gain': '#d93838', 'loss': '#383dd9'}, edgecolor='k',
        dodge=False, order=event_name_order, linewidth=0, capsize=0.2,
        err_kws=dict(zorder=0, color='k', linewidth=1), seed=BOOTSTRAP_SEED)
    ax.set_xlabel('Copy number event')
    ax.set_ylabel('Events per cell', ha='center', va='center', rotation=90, labelpad=10)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)
    offset = ax.yaxis.get_offset_text()
    offset.set_position((-0.06, 1.1))
    sns.despine(ax=ax)
    sns.move_legend(ax, loc='upper right', bbox_to_anchor=(1, 1), ncols=1, markerscale=1, frameon=False)

    _common.savefig(fig, 'figures/clonecellevents/cell_loss_gain_events_rates_not_chrom_gains.svg', bbox_inches='tight')


def plot_chrom_gain_hyperdiploid_status(plot_data):
    plot_data = plot_data.copy()
    plot_data['hyperdiploid_chromosome'] = plot_data['chr'].isin(mmdlp.cnchanges.hyperdiploid_chromosomes)

    plot_data2 = plot_data[
        ((plot_data['region'] == 'chromosome') & (plot_data['kind'] == 'gain'))].copy()

    # Remove + as its implied
    plot_data2['event_name'] = plot_data2['chr']

    plot_data2['hyperdiploid_status'] = 'Other'
    plot_data2.loc[plot_data2['hyperdiploid_chromosome'], 'hyperdiploid_status'] = 'Hyperdiploid'

    group_a = plot_data2[plot_data2['hyperdiploid_status'] == 'Hyperdiploid']['rate']
    group_b = plot_data2[plot_data2['hyperdiploid_status'] == 'Other']['rate']
    stat, p_value = scipy.stats.mannwhitneyu(group_a, group_b)
    print(f'chromosome gain rate, hyperdiploid vs other chromosomes: Mann-Whitney U={stat}, p={p_value}')

    fig = plt.figure(figsize=(0.75, 2), dpi=150)
    ax = sns.barplot(
        x='hyperdiploid_status', y='rate', data=plot_data2, color='0.75',
        linewidth=1, capsize=0.2,
        err_kws=dict(zorder=0, color='k', linewidth=1), seed=BOOTSTRAP_SEED)
    ax.set_xlabel('')
    ax.set_ylabel('Chr. gain events per cell', ha='center', va='center', rotation=90, labelpad=10)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)
    offset = ax.yaxis.get_offset_text()
    offset.set_position((-0.4, 1.0))
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_ha('right')
        label.set_rotation_mode('anchor')
    sns.despine(ax=ax)

    _common.savefig(fig, 'figures/clonecellevents/chrom_gain_hyperdiploid_status.svg', bbox_inches='tight')


def patient_features(project_dir, patient_info, patient_ids, events, cell_counts, outlier_cells, wgd_cells, problematic_cells):
    """Per patient event rates and patient level features, and the raw event counts behind them."""
    cn_events_dir = f'{project_dir}/data/dlp/cn_events'

    # These fractions describe how common outlier, WGD and hyperdiploid cells are, so their
    # denominator has to contain them. cell_counts is the analysed population, which has
    # outlier and WGD cells removed, so it is the wrong denominator here. Use every cell that
    # is not a known problem cell instead.
    scored_cells = mmdlp.cohort.filter_cells(
        pd.read_csv(f'{cn_events_dir}/cell_event_counts.csv'),
        problematic_cell_ids=problematic_cells['cell_id'].values)

    scored_cell_counts = (
        mmdlp.cohort.summarize_cell_counts(scored_cells)
            .set_index('patient_id')['total_cell_count'])

    def cell_set_count(cells, name):
        """ Number of each patient's scored cells that fall in the given set. """
        cells = mmdlp.cohort.filter_cells(
            cells, problematic_cell_ids=problematic_cells['cell_id'].values)
        return (
            cells.groupby('patient_id').size()
            .reindex(patient_ids, fill_value=0).rename(name))

    def cell_fraction(cells, name):
        """ Fraction of each patient's scored cells that fall in the given set. """
        return (cell_set_count(cells, name) / scored_cell_counts).dropna().rename(name).reset_index()

    hyperdiploid_calls = pd.read_csv(f'{cn_events_dir}/hyperdiploid_calls.csv')

    hyperdiploid_cell_fractions = cell_fraction(
        hyperdiploid_calls[hyperdiploid_calls['is_hyperdiploid']], 'hyperdiploid_cell_fraction')
    outlier_cell_fractions = cell_fraction(outlier_cells, 'outlier_cell_fraction')
    wgd_cell_fractions = cell_fraction(wgd_cells, 'wgd_cell_fraction')

    # Raw numerators, so the tests can use counts directly.
    outlier_cell_counts = cell_set_count(outlier_cells, 'outlier_cell_count')
    wgd_cell_counts = cell_set_count(wgd_cells, 'wgd_cell_count')

    complex_svs_dir = f'{project_dir}/results/complex_svs'

    complex_sv_summary = pd.read_csv(f'{complex_svs_dir}/complex_sv_heterogeneity_summary.csv')
    complex_sv_rate = (
        complex_sv_summary
            .groupby(['patient_id', 'heterogeneity_status']).size()
            .unstack(fill_value=0).reindex(patient_ids, fill_value=0)
            .rename(columns={'Stable': 'stable_complex_sv', 'Unstable': 'unstable_complex_sv'})
            .reset_index())

    complex_sv_apobec = pd.read_csv(f'{complex_svs_dir}/complex_sv_apobec_summary.csv')

    overview_data = pd.read_csv(f'{cn_events_dir}/patient_overview.csv')
    overview_data['patient_id'] = overview_data['isabl_patient_id']
    overview_data = overview_data[['patient_id', 'median_fga', 'fraction_ne_mode']]

    filtered_events = events.merge(cell_counts[['patient_id', 'total_cell_count']])

    filtered_events = filtered_events[~filtered_events['chr'].isin(['Y'])]

    region = filtered_events['region']
    kind = filtered_events['kind']
    is_arm = region.isin(['p-arm', 'q-arm'])
    is_hyperdiploid_chr = filtered_events['chr'].isin(mmdlp.cnchanges.hyperdiploid_chromosomes)
    is_overlapping = filtered_events['is_overlapping']

    # Generic region/kind categories are not exclusive with the more specific ones below,
    # so for example a 1q gain is counted in both 1q_gain and arm_gain.
    features = {
        'arm_gain': is_arm & (kind == 'gain'),
        'arm_loss': is_arm & (kind == 'loss'),
        'chromosome_gain': (region == 'chromosome') & (kind == 'gain'),
        'chromosome_loss': (region == 'chromosome') & (kind == 'loss'),
        'segment_gain': (region == 'segment') & (kind == 'gain'),
        'segment_loss': (region == 'segment') & (kind == 'loss'),
        '1q_gain': (region == 'q-arm') & (filtered_events['chr'] == '1') & (kind == 'gain'),
        '16q_loss': (region == 'q-arm') & (filtered_events['chr'] == '16') & (kind == 'loss'),
        '16q_gain': (region == 'q-arm') & (filtered_events['chr'] == '16') & (kind == 'gain'),
        'hyperdiploid_gain': (region == 'chromosome') & is_hyperdiploid_chr & (kind == 'gain'),
        'non_hyperdiploid_gain': (region == 'chromosome') & ~is_hyperdiploid_chr & (kind == 'gain'),
        'compound_segment_gain': (region == 'segment') & (kind == 'gain') & is_overlapping,
        'compound_segment_loss': (region == 'segment') & (kind == 'loss') & is_overlapping,
        'compound_arm_gain': is_arm & (kind == 'gain') & is_overlapping,
        'compound_arm_loss': is_arm & (kind == 'loss') & is_overlapping,
        'compound_chromosome_gain': (region == 'chromosome') & (kind == 'gain') & is_overlapping,
        'compound_chromosome_loss': (region == 'chromosome') & (kind == 'loss') & is_overlapping,
    }
    for name, is_event in features.items():
        filtered_events[f'is_{name}'] = is_event

    is_cols = [f'is_{name}' for name in features]

    event_counts = (
        filtered_events
            .groupby('patient_id')[is_cols].sum()
            .reindex(patient_ids, fill_value=0))
    event_counts.columns = list(features)

    # Events per analysed cell.
    analysed_cell_counts = cell_counts.set_index('patient_id')['total_cell_count'].reindex(event_counts.index)
    event_rates = event_counts.div(analysed_cell_counts, axis=0)

    event_rates['stage'] = patient_info.set_index('patient_id')['stage']
    event_rates['outcomes'] = patient_info.set_index('patient_id')['outcomes']
    event_rates['PFS_time'] = patient_info.set_index('patient_id')['PFS_time']
    event_rates['PFS_code'] = patient_info.set_index('patient_id')['PFS_code']

    event_rates = event_rates.merge(hyperdiploid_cell_fractions, on='patient_id', how='left')
    event_rates = event_rates.merge(outlier_cell_fractions, on='patient_id', how='left')
    event_rates = event_rates.merge(wgd_cell_fractions, on='patient_id', how='left')
    event_rates = event_rates.merge(outlier_cell_counts.reset_index(), on='patient_id', how='left')
    event_rates = event_rates.merge(wgd_cell_counts.reset_index(), on='patient_id', how='left')
    event_rates = event_rates.merge(complex_sv_rate, on='patient_id', how='left')
    event_rates = event_rates.merge(complex_sv_apobec, on='patient_id', how='left')
    event_rates = event_rates.merge(overview_data, on='patient_id', how='left')
    event_rates = event_rates.merge(scored_cell_counts.reset_index(), on='patient_id', how='left')

    return event_rates, event_counts, analysed_cell_counts


def bh_qvalues(p):
    """ Benjamini-Hochberg FDR-adjusted q-values. """
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def nb_llf(counts, n_cells, X):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return sm.NegativeBinomial(counts, X, exposure=n_cells).fit(disp=0, maxiter=500).llf


def binomial_llf(k, n, X):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return sm.GLM(np.column_stack([k, n - k]), X, family=sm.families.Binomial()).fit().llf


def glm_permutation_pvalue(llf, y, n, group):
    """ Exact permutation p-value of the likelihood-ratio statistic for group membership. """
    llf_null = llf(y, n, np.ones((len(y), 1)))

    def lr_stat(g):
        try:
            return 2 * (llf(y, n, sm.add_constant(g.astype(float))) - llf_null)
        except (np.linalg.LinAlgError, ValueError):
            return np.nan

    observed = lr_stat(group)
    perm_stats = []
    for idx in itertools.combinations(range(len(group)), group.sum()):
        g = np.zeros(len(group), dtype=int)
        g[list(idx)] = 1
        perm_stats.append(lr_stat(g))
    perm_stats = np.array(perm_stats)
    perm_stats = perm_stats[np.isfinite(perm_stats)]
    return np.mean(perm_stats >= observed - 1e-8)


def outcome_tests(base, all_cols, event_counts, analysed_cell_counts):
    """p and BH q-values for poor vs favorable outcome, one family over all features.

    Outcome tests use only the tested patients, so they do not change when other patients
    are excluded from the cohort. Event counts are tested with a negative-binomial GLM with
    log(n_cells) as the offset, outlier/WGD cell counts with a binomial GLM. The
    likelihood-ratio statistic for outcome is compared to its exact permutation distribution
    over every relabelling of the outcome groups, as asymptotic p-values are overconfident
    with this few patients. Patient-level features have no cell count to adjust for and use
    Mann-Whitney U.
    """
    tested_ids = base['patient_id'].values

    # Raw outlier / WGD cell counts behind the cell fractions, out of the scored cells.
    cell_count_cols = {
        'outlier_cell_fraction': 'outlier_cell_count',
        'wgd_cell_fraction': 'wgd_cell_count',
    }

    outcome_binary = (base['outcomes'].values == 'poor').astype(int)

    pvals_all = np.full(len(all_cols), 1.0)
    for i, c in enumerate(all_cols):
        if c in event_counts.columns:
            pvals_all[i] = glm_permutation_pvalue(
                nb_llf, event_counts.loc[tested_ids, c].values,
                analysed_cell_counts.loc[tested_ids].values, outcome_binary)
        elif c in cell_count_cols:
            pvals_all[i] = glm_permutation_pvalue(
                binomial_llf, base[cell_count_cols[c]].values,
                base['total_cell_count'].values, outcome_binary)
        else:
            vals = base[c].values
            pvals_all[i] = scipy.stats.mannwhitneyu(
                vals[outcome_binary == 1], vals[outcome_binary == 0],
                alternative='two-sided', nan_policy='omit').pvalue
    qvals_all = bh_qvalues(pvals_all)

    return pd.DataFrame({'p': pvals_all, 'q': qvals_all}, index=all_cols)


def make_readable_labels(a):
    a = a.replace('_', ' ').capitalize()
    replacements = {
        'snv': 'SNV',
        'sv': 'SV',
        'Wgd': 'WGD',
        'fga': 'FGA',
        'apobec': 'APOBEC',
    }
    for key, value in replacements.items():
        a = a.replace(key, value)
    return a


def plot_progression(event_rates, event_counts, analysed_cell_counts):
    """Feature matrix for favorable and poor outcome patients, q-value tracks and NDMM swimmer bars."""
    base = event_rates[event_rates['outcomes'].isin(['favorable', 'poor'])].copy()
    base = base[base['PFS_time'].notnull()].copy()
    base['PFS_event'] = base['PFS_code'] == 1

    all_cols = MATRIX_COLS + MATRIX_COLS2

    # Percentile ranks computed jointly across NDMM+RRMM so the color scale is shared.
    ranked_all = base[all_cols].rank(pct=True, method='average')

    # Matrix display normalization: single-cell features use percentile ranks, patient features
    # use raw values scaled to their max. Display only, the tests use the counts.
    display_norm = ranked_all.copy()
    for c in MATRIX_COLS2:
        col_max = base[c].max()
        display_norm[c] = base[c] / col_max if np.isfinite(col_max) and col_max != 0 else 0.0

    df_ndmm = base[base['stage'] == 'NDMM'].sort_values('PFS_time', ascending=False)
    df_rrmm = base[base['stage'] == 'RRMM'].sort_values('PFS_time', ascending=False)

    n_ndmm = len(df_ndmm)
    n_rrmm = len(df_rrmm)

    pq = outcome_tests(base, all_cols, event_counts, analysed_cell_counts)
    print(pq.to_string())

    # Order each feature group by significance (most significant first).
    def order_group(cols):
        return list(pq.loc[cols].sort_values('p').index)

    cols1 = order_group(MATRIX_COLS)
    cols2 = order_group(MATRIX_COLS2)
    n_cols1 = len(cols1)
    n_cols2 = len(cols2)

    VMIN, VMAX = 0.0, 1.0  # shared color scale (joint percentile ranks)
    sig_threshold = -np.log10(0.05)
    # Shared y-limit for both q-value tracks so bar heights are comparable.
    q_ymax = max(-np.log10(np.clip(pq['q'].values, 1e-300, 1.0)).max(), sig_threshold) * 1.35

    fig = plt.figure(figsize=(10, max(4.0, (n_ndmm + n_rrmm) * 0.25 + 2.0)), dpi=150)
    gs = gridspec.GridSpec(
        3, 3,
        height_ratios=[max((n_ndmm + n_rrmm) * 0.35, 4), max(n_ndmm, 1), max(n_rrmm, 1)],
        width_ratios=[n_cols1, n_cols2, 6],
        wspace=0.05, hspace=0.2,
        figure=fig,
    )

    ax_auc1 = fig.add_subplot(gs[0, 0])
    ax_auc2 = fig.add_subplot(gs[0, 1], sharey=ax_auc1)
    ax_mat_ndmm1 = fig.add_subplot(gs[1, 0], sharex=ax_auc1)
    ax_mat_ndmm2 = fig.add_subplot(gs[1, 1], sharex=ax_auc2)
    ax_bar = fig.add_subplot(gs[1, 2])
    ax_mat_rrmm1 = fig.add_subplot(gs[2, 0], sharex=ax_auc1)
    ax_mat_rrmm2 = fig.add_subplot(gs[2, 1], sharex=ax_auc2)

    def _draw_matrix(ax, cols, df_sub, show_xticklabels, show_yticklabels, cmap):
        mat = display_norm.loc[df_sub.index, cols].values
        n, nc = mat.shape
        ax.pcolormesh(mat, cmap=cmap, vmin=VMIN, vmax=VMAX, edgecolors='w', linewidth=0.5)
        if show_yticklabels:
            ax.set_yticks(np.arange(n) + 0.5)
            ax.set_yticklabels(df_sub['patient_id'].values)
        else:
            ax.set_yticks([])
        ax.set_xticks(np.arange(nc) + 0.75)
        ax.set_xticklabels([make_readable_labels(c) for c in cols], rotation=45, ha='right')
        ax.tick_params(axis='x', labelbottom=show_xticklabels)
        ax.set_xlim(0, nc)
        ax.set_ylim(n, 0)
        ax.tick_params(axis='both', length=0)
        for spine in ax.spines.values():
            spine.set_edgecolor('w')

    def _draw_qtrack(ax, cols, title, show_ylabel, show_threshold_label):
        qv = pq.loc[cols, 'q'].values
        neglog_q = -np.log10(np.clip(qv, 1e-300, 1.0))
        nc = len(cols)
        bar_x = np.arange(nc) + 0.5
        ax.bar(bar_x, neglog_q, width=0.8, color='#6a51a3', edgecolor='k', linewidth=0.3)
        ax.axhline(sig_threshold, color='k', linestyle='--', linewidth=0.7)
        if show_threshold_label:
            ax.text(nc, sig_threshold, ' q=0.05', va='center', ha='left', fontsize=11, color='k')
        ax.set_xlim(0, nc)
        ax.set_ylim(0, q_ymax)
        if show_ylabel:
            ax.set_ylabel(r'$-\log_{10}q$')
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis='x', labelbottom=False, length=0)
        ax.tick_params(axis='y', labelleft=show_ylabel, labelsize=7)
        sns.despine(ax=ax)
        # Significance stars above each bar.
        for x, q, h in zip(bar_x, qv, neglog_q):
            stars = '***' if q < 0.001 else '**' if q < 0.01 else '*' if q < 0.05 else ''
            if stars:
                ax.text(x, h, stars, ha='center', va='bottom', fontsize=11)

    _draw_qtrack(ax_auc1, cols1, 'Copy number events and aneuploidy rates', show_ylabel=True, show_threshold_label=False)
    _draw_qtrack(ax_auc2, cols2, 'Heterogeneity and mutational burden', show_ylabel=False, show_threshold_label=True)

    _draw_matrix(ax_mat_ndmm1, cols1, df_ndmm, show_xticklabels=False, show_yticklabels=True, cmap='coolwarm')
    _draw_matrix(ax_mat_ndmm2, cols2, df_ndmm, show_xticklabels=False, show_yticklabels=False, cmap='Greens')
    ax_mat_ndmm1.set_ylabel('NDMM', fontsize=11, labelpad=10)

    _draw_matrix(ax_mat_rrmm1, cols1, df_rrmm, show_xticklabels=True, show_yticklabels=True, cmap='coolwarm')
    _draw_matrix(ax_mat_rrmm2, cols2, df_rrmm, show_xticklabels=True, show_yticklabels=False, cmap='Greens')
    ax_mat_rrmm1.set_ylabel('RRMM', fontsize=11, labelpad=10)

    # Swimmer bars, NDMM only
    y_pos = np.arange(n_ndmm)
    ax_bar.barh(y_pos, df_ndmm['PFS_time'].values, color="#56888c", edgecolor='k', linewidth=0.5, height=0.4)
    for i, (_, row) in enumerate(df_ndmm.iterrows()):
        x = row['PFS_time']
        marker_offset = 1.0
        ax_bar.plot([x, x + marker_offset], [i, i], color='k', linewidth=1)
        if row['PFS_event']:
            ax_bar.plot(x + marker_offset, i, marker='x', color='k', markersize=8, markeredgewidth=2)
        else:
            ax_bar.plot(x + marker_offset, i, marker='>', color='k', markersize=8, markeredgewidth=2)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([])
    ax_bar.set_xlabel('Years on Study')
    ax_bar.set_xlim(left=0)
    ax_bar.set_ylim(n_ndmm - 0.5, -0.5)
    sns.despine(ax=ax_bar)
    legend_elements = [
        Line2D([0], [0], marker='x', color='k', linestyle='None', markersize=8, markeredgewidth=2, label='Progression'),
        Line2D([0], [0], marker='>', color='k', linestyle='None', markersize=8, markeredgewidth=2, label='On-going'),
    ]
    ax_bar.legend(handles=legend_elements, frameon=False, loc='lower left', bbox_to_anchor=(0.75, 0), fontsize=11)

    _common.savefig(fig, 'figures/cnevents/clone_cell_events_progression.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])
    project_dir = _common.project_dir()

    patient_info = load_patient_info()
    patient_ids = patient_info['patient_id'].unique().tolist()
    ndmm_patient_ids = patient_info.loc[patient_info['stage'] == 'NDMM', 'patient_id'].unique()

    events, cell_counts, outlier_cells, wgd_cells, problematic_cells, var_data = load_events(project_dir, patient_ids)

    plot_events_profile(events, cell_counts, var_data, ndmm_patient_ids)

    rates = event_rates_per_patient(events, cell_counts, ndmm_patient_ids)
    plot_event_rates_not_chrom_gains(rates)
    plot_chrom_gain_hyperdiploid_status(rates)

    event_rates, event_counts, analysed_cell_counts = patient_features(
        project_dir, patient_info, patient_ids, events, cell_counts, outlier_cells, wgd_cells, problematic_cells)
    plot_progression(event_rates, event_counts, analysed_cell_counts)


if __name__ == '__main__':
    main()
