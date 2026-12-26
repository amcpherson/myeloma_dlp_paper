import os
import sys
import click
import logging
import scipy
import yaml
import pandas as pd
import seaborn as sns
import scgenome
import matplotlib.pyplot as plt
import anndata as ad
import numpy as np
import panel as pn
import umap
import hdbscan
from sklearn.preprocessing import StandardScaler
import sklearn.decomposition
import sklearn.ensemble

from bokeh.resources import INLINE
from matplotlib.ticker import AutoMinorLocator

pn.extension()

import mmdlp.cnstats

scgenome.refgenome.set_genome_version('grch38')


def threshold_plot(adata, obs_column, layer='state', ascending=True, annotate=None, n_cells=1000, cn_matrix_kws=None):
    if cn_matrix_kws is None:
        cn_matrix_kws = {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 20), dpi=150, sharey=True)
    
    cell_ids = adata.obs.sort_values(obs_column, ascending=ascending).index
    
    if n_cells is not None:
        cell_ids = cell_ids[:n_cells]

    cell_ids = cell_ids[::-1]

    g = scgenome.pl.plot_tcn_heatmap(
        adata[cell_ids],
        layer_name=layer,
        ax=ax1,
        **cn_matrix_kws
    )

    rt_plot_data = g['adata'].obs

    ax2.barh(y=rt_plot_data.index, width=rt_plot_data[obs_column], height=1, color='0.75')
    if annotate is not None:
        ax2.axvline(annotate, ls=':', color='red')
    ax2.invert_yaxis()
    ax2.xaxis.set_minor_locator(AutoMinorLocator())
    ax2.grid(visible=True, which='major', axis='x')
    ax2.grid(visible=True, which='minor', axis='x', linestyle=':', linewidth=0.5)
    ax2.tick_params(which='both', width=2)
    ax2.tick_params(which='major', length=7)
    ax2.tick_params(which='minor', length=4)
    ax2.set_xlabel(obs_column)

    return fig, cell_ids


def compute_variance_stats(adata):

    adata_filtered = adata[:, (~adata.var['is_blacklist']) & (adata.var['chr'].isin(autosomes))].copy()

    # State mean and variance
    adata.obs['state_mean'] = np.array(adata_filtered.to_df('state').mean(axis=1))
    adata.obs['state_var'] = np.array(adata_filtered.to_df('state').var(axis=1))

    # Mean copy state difference
    copy_state_abs_diff = np.absolute(adata_filtered.layers['copy'] - adata_filtered.layers['state']) / adata_filtered.obs['mean_ploidy'].values[:, np.newaxis]
    copy_state_sq_diff = np.square(adata_filtered.layers['copy'] - adata_filtered.layers['state']) / adata_filtered.obs['mean_ploidy'].values[:, np.newaxis]
    adata.obs['mean_copy_state_abs_diff'] = np.array(np.nanmean(copy_state_abs_diff, axis=1))
    adata.obs['mean_copy_state_sq_diff'] = np.array(np.nanmean(copy_state_sq_diff, axis=1))

    # State variance computed after removing bins with above the 90th percentile of mean squared difference
    # between copy and state
    adata_filtered.var['mean_copy_state_sq_diff'] = np.array(np.nanmean(copy_state_sq_diff, axis=0))
    mean_copy_state_sq_diff_threshold = np.percentile(adata_filtered.var['mean_copy_state_sq_diff'].dropna(), 90)
    bins = (adata_filtered.var['mean_copy_state_sq_diff'] < mean_copy_state_sq_diff_threshold)
    adata.obs['state_var2'] = np.array(adata_filtered[:, bins].to_df('state').var(axis=1))

    # Compute pearson dispersion
    states = np.array(adata_filtered.layers['state'])
    states[(states == 0) | (states > 8)] = np.nan
    adata.obs['reads_per_copy'] = np.nanmean(adata_filtered.X / states, axis=1)
    expected_reads = adata_filtered.layers['state'] * adata.obs['reads_per_copy'].values[:, np.newaxis]
    expected_reads[expected_reads == 0] = np.nan
    adata.obs['pearson_dispersion'] = np.nansum(np.square(adata_filtered.X - expected_reads) / expected_reads, axis=1)

    return adata


def compute_s_phase_features(adata):

    # Remove filtered bins
    adata_filtered = adata[:, (~adata.var['is_blacklist'])]

    # Calculate replication timing correlations
    adata.obs['state_rt_spearman'] = np.nan
    adata.obs['copy_rt_spearman'] = np.nan

    for cell_id in adata.obs.index:
        cell_data = adata_filtered[cell_id, (adata_filtered.var['replication_timing'].notnull())]
        adata.obs.loc[cell_id, 'state_rt_spearman'] = scipy.stats.spearmanr(
            cell_data.to_df('state').fillna(0).iloc[0].values,
            cell_data.var['replication_timing'].values).statistic
        adata.obs.loc[cell_id, 'copy_rt_spearman'] = scipy.stats.spearmanr(
            cell_data.to_df('copy').fillna(0).iloc[0].values,
            cell_data.var['replication_timing'].values).statistic

    # Filter high copy regions, from the non-blacklisted bins selected above
    mean_bin_copy = np.nanmean(adata_filtered.layers['copy'], axis=0)
    adata_filtered = adata_filtered[:, mean_bin_copy <= 8]

    changepoint_matrix = mmdlp.cnstats.compute_cn_changepoint_matrix(adata_filtered)

    # Calculate total and unique breakpoints for each cell
    changepoint_cell_count = changepoint_matrix.sum(axis=1)
    adata.obs['n_brk'] = changepoint_matrix.sum(axis=0)
    adata.obs['n_uniq_brk'] = changepoint_matrix.loc[changepoint_cell_count == 1, :].sum(axis=0)

    # Calculate median prevalence of detected changepoints per cell
    changepoint_prevalence = changepoint_matrix.mean(axis=1)
    adata.obs['median_changepoint_prevalence'] = np.nan
    for cell_id in adata.obs.index:
        adata.obs.loc[cell_id, 'median_changepoint_prevalence'] = changepoint_prevalence[changepoint_matrix.loc[:, cell_id]].median()

    return adata


def cluster_cells(adata):

    # Remove filtered bins
    adata_filtered = adata[:, (~adata.var['is_blacklist'])]

    # PCA of raw copy
    scaled_feature_values = StandardScaler().fit_transform(adata_filtered.layers['copy'])
    pca = sklearn.decomposition.PCA(n_components=50, random_state=42)
    embedding = pca.fit_transform(scaled_feature_values)

    adata.obs['PC1'] = embedding[:, 0]
    adata.obs['PC2'] = embedding[:, 1]

    # UMAP of PCA embedding
    embedding2 = umap.UMAP(n_components=2, random_state=42).fit_transform(embedding)

    adata.obs['UMAP1'] = embedding2[:, 0]
    adata.obs['UMAP2'] = embedding2[:, 1]

    # HDBSCAN clustering on UMAP embedding
    clusterer = hdbscan.HDBSCAN(min_cluster_size=10)
    clusterer.fit(embedding2)
    adata.obs['umap_hdbscan_cluster'] = clusterer.labels_
    adata.obs['umap_hdbscan_cluster'] = adata.obs['umap_hdbscan_cluster'].astype(str).astype('category')

    return adata


features = [
    'effective_depth_of_coverage',
    'effective_reads_per_1Mbp',
    'est_cnv_resolution_mb',
    'frac_mapped_duplicates',
    'is_high_dimapd',
    'is_noisy',
    'normalized_dimapd',
    'normalized_mapd',
    'ploidy_confidence',
    'raw_dimapd',
    'raw_mapd',
    'state_var',
    'state_var2',
    'pearson_dispersion',
    'mean_copy_state_abs_diff',
    'mean_copy_state_sq_diff',
    'state_rt_spearman',
    'copy_rt_spearman',
    'n_brk',
    'n_uniq_brk',
    'median_changepoint_prevalence',
    'longest_135_segment',
]


def qc_classify_cells(adata, qc_training_csv):
    """ Classify cells based on QC training data.
    """

    training = pd.read_csv(qc_training_csv)

    X = training[features].fillna(0)
    y = training["label"]

    rf = sklearn.ensemble.RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        class_weight={
            'HighQual': 0.5,
            'LowQual': 0.4,
            'Doubled': 0.1,
        },
        random_state=42,
    )

    rf.fit(X, y)

    labels = rf.predict(X=adata.obs[features].fillna(0))
    probs = pd.DataFrame(rf.predict_proba(X=adata.obs[features].fillna(0)), columns=rf.classes_)

    adata.obs['qc_label'] = labels
    adata.obs['qc_prob_hq'] = probs['HighQual'].values

    return adata


autosomes = set([f'chr{a}' for a in range(1, 23)])


def annotate_cells(adata, qc_training_csv, patient_sex):
    """ Annotate cells with various features.
    """

    # Filtered bins
    adata.var['is_blacklist'] = ((~adata.var['is_mappable']) | (~(adata.var['gc'] > 0)))

    adata = compute_variance_stats(adata)

    # Compute features for s phase classification
    adata = compute_s_phase_features(adata)

    # Additional segment stats for ploidy quality
    adata = mmdlp.cnstats.calculte_longest_segment_stats(adata, 'longest_135_segment', lambda d: d['state'].isin([1, 3, 5]))

    # Additional stats for normal cell identification
    def is_non_diploid(d):
        if patient_sex == 'MALE':
            return ((d['chr'] != 'chrX') & (d['state'] != 2)) | ((d['chr'] == 'chrX') & (d['state'] != 1))
        else:
            return d['state'] != 2
    adata = mmdlp.cnstats.calculte_longest_segment_stats(adata, 'longest_non_diploid_segment', is_non_diploid)

    # Cluster cells
    adata = cluster_cells(adata)

    # Classify cells
    adata = qc_classify_cells(adata, qc_training_csv)

    # Sort cells for visualization
    adata = scgenome.tl.sort_cells(adata, layer_name=['copy'])

    return adata


default_thresholds = {
    'state_mean_min': 1.25,
    'total_num_reads_min': 100000,
    'longest_non_diploid_segment_min': 20e6,
}

def filter_cells(adata, thresholds, qc_html):

    adata.obs['is_filtered'] = False

    # Filter cells with haploid genomes
    adata.obs['is_filtered'] |= (adata.obs['state_mean'] < thresholds['state_mean_min'])

    # Filter for cells with at least 100k reads
    adata.obs['is_filtered'] |= (adata.obs['total_num_reads'] < thresholds['total_num_reads_min'])

    # 10x filtering
    adata.obs['is_filtered'] |= (adata.obs['is_high_dimapd'] != 0)
    adata.obs['is_filtered'] |= (adata.obs['is_noisy'] != 0)

    # Classifier filtering
    adata.obs['is_filtered'] |= (adata.obs['qc_label'] != 'HighQual')

    # Classify normal cells
    adata.obs['is_normal'] = adata.obs['longest_non_diploid_segment'] < thresholds['longest_non_diploid_segment_min']

    # Compute ploidy clusters
    ploidies = adata.obs.loc[(adata.obs['is_normal'] == False) & (adata.obs['is_filtered'] == False), 'mean_ploidy']
    if not ploidies.empty:
        dominant_ploidy = np.percentile(ploidies, 50)
    else:
        dominant_ploidy = 2
    wgd_ploidy = dominant_ploidy * 2

    bins = [0, dominant_ploidy-0.5, dominant_ploidy+0.5, wgd_ploidy-0.5, wgd_ploidy+0.5, wgd_ploidy+adata.obs['mean_ploidy'].max()+1]
    labels = ['low', 'dominant', 'intermediate', 'wgd', 'high']

    adata.obs['ploidy_cluster'] = pd.cut(adata.obs['mean_ploidy'], bins, labels=labels)
    adata.obs['ploidy_cluster'] = adata.obs['ploidy_cluster'].astype('category')

    # QC plot
    pane_dpi = 300

    column = pn.Column(scroll=True)

    fig = plt.figure(figsize=(20, 20))
    g = scgenome.pl.plot_tcn_heatmap_fig(
        adata[:, adata.var['gc'] > 0],
        layer_name='state',
        annotation_fields=['is_normal', 'ploidy_cluster', 'qc_label', 'is_filtered', 'qc_prob_hq', 'longest_non_diploid_segment'],
        obs_order_fields=['is_normal', 'ploidy_cluster', 'qc_label', 'is_filtered', 'cell_order'],
        fig=fig,
    )
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = 1200
    column.append(pfig)
    plt.close()

    fig = plt.figure()
    sns.scatterplot(x='UMAP1', y='UMAP2', hue='umap_hdbscan_cluster', data=adata.obs, s=4)
    sns.move_legend(plt.gca(), loc='lower left', bbox_to_anchor=(1., 0.), frameon=False)
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = 600
    column.append(pfig)
    plt.close()

    column.save(qc_html, resources=INLINE)

    return adata



@click.command()
@click.argument('adata_h5')
@click.argument('thresholds_yaml')
@click.argument('qc_html')
@click.argument('output_adata_h5')
@click.argument('qc_training_csv')
@click.argument('patient_sex')
def filter_hmmcopy(
        adata_h5,
        thresholds_yaml,
        qc_html,
        output_adata_h5,
        qc_training_csv,
        patient_sex,
    ):

    assert patient_sex in ('MALE', 'FEMALE')

    adata = ad.read_h5ad(adata_h5)

    dataset_id = adata.obs['dataset_id'].unique()
    assert len(dataset_id) == 1
    dataset_id = dataset_id[0]

    if os.path.exists(thresholds_yaml):
        thresholds = yaml.safe_load(open(thresholds_yaml))
    else:
        thresholds = default_thresholds

    adata = annotate_cells(adata, qc_training_csv, patient_sex)
    adata = filter_cells(adata, thresholds, qc_html)

    adata.write(output_adata_h5)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    filter_hmmcopy()

