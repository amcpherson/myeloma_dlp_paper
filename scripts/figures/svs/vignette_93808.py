#!/usr/bin/env python
"""93808 high resolution CN subclusters on chromosomes 16 and 17: subcluster entropy per clone, cell CN matrix, and subcluster profiles.

Replaces the panel part of notebooks/vignettes/93808_svs/04_figures.md. Its
UMAPs, subcluster heatmaps and clone/subcluster clustermap are not panels and
are left out.

The inputs in data/dlp/vignette/93808_svs are written by the notebooks
01_calc_bias.md (bin bias), 02_cluster_cells.md (high resolution CN and
subclusters) and 03_hmm.md (subcluster HMM states) in the same folder; this
script only reads them.

The notebook subsampled cells for the entropy panel without a seed, so that
panel changed on every run. This script seeds the subsampling, and leaves out
the one cell that has had no clone since the 10-13 DLP rerun, on which the
notebook now fails.

Writes, in figures/bespoke/93808_svs/:
    entropy_subclusters.svg                     Fig 6
    full_cn_matrix.svg                          Fig 6
    cn_clusters_chr16_chr17_combined.svg        Fig 6
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import anndata as ad  # noqa: E402
import colorcet as cc  # noqa: E402
import matplotlib.colors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scgenome  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import entropy  # noqa: E402

PATIENT_ID = '93808'

CLONE_CMAP = {
    2: '#2278b5',
    3: '#d62a28',
    5: '#d87ab2',
    6: '#1fbfd0',
}

# Seed for subsampling cells in the entropy panel
SUBSAMPLE_SEED = 0

# Subclusters with the chr16 amplification, shown as profiles and marked in the matrix
SELECTED_SUBCLUSTERS = ['40', '73', '60', '63', '45']


def load_data(project_dir):
    """Subcluster HMM CN, and cell high resolution CN with clone and subcluster."""
    vignette_dir = f'{project_dir}/data/dlp/vignette/{PATIENT_ID}_svs'

    cl_adata = ad.read_h5ad(f'{vignette_dir}/highres_cn_hmm.h5ad')
    highres_adata = ad.read_h5ad(f'{vignette_dir}/highres_cn_clustering.h5ad')

    reassigned_adata_filename = f'{project_dir}/data/dlp/reassigned_adatas/corrected_reassigned_snv_{PATIENT_ID}.h5'
    reassigned_adata = ad.read_h5ad(reassigned_adata_filename)

    highres_adata.obs['reassigned'] = reassigned_adata.obs['reassigned']

    return cl_adata, highres_adata


def plot_entropy_subclusters(highres_adata):
    """Entropy of the subcluster mix in 50 cell subsamples of each clone."""
    # Cells without a clone are left out. Since the 10-13 DLP rerun one of the 668 cells has
    # none, and the notebook failed on its empty group.
    clusters = highres_adata.obs[['reassigned', 'cluster_id']].dropna(subset=['reassigned'])

    n_samples = 50
    n_iterations = 100

    rng = np.random.RandomState(SUBSAMPLE_SEED)

    entropy_results = []
    for reassigned_cat in clusters['reassigned'].unique():
        subset = clusters[clusters['reassigned'] == reassigned_cat]

        for i in range(n_iterations):
            if len(subset) >= n_samples:
                sampled = subset.sample(n=n_samples, replace=False, random_state=rng)
            else:
                sampled = subset.sample(n=n_samples, replace=True, random_state=rng)

            counts = sampled['cluster_id'].value_counts(normalize=True)
            ent = entropy(counts)
            entropy_results.append({
                'reassigned': reassigned_cat,
                'iteration': i,
                'entropy': ent
            })

    entropy_df = pd.DataFrame(entropy_results)

    fig, ax = plt.subplots(figsize=(1.5, 2))
    sns.barplot(
        data=entropy_df, x='reassigned', y='entropy', hue='reassigned', ax=ax, errorbar='sd',
        palette=CLONE_CMAP, capsize=.4,
        err_kws={"color": "k", "linewidth": 1})
    ax.set_xlabel('Clone')
    ax.set_ylabel('Entropy of subclusters')
    plt.xticks(rotation=0, ha='center')
    sns.despine()
    plt.tight_layout()
    plt.gca().legend_.remove()

    _common.savefig(fig, f'figures/bespoke/{PATIENT_ID}_svs/entropy_subclusters.svg', bbox_inches='tight')

    print(entropy_df.groupby('reassigned')['entropy'].agg(['mean', 'std']).reset_index().to_string(index=False))


def plot_full_cn_matrix(highres_adata):
    """High resolution CN of cells in subclusters of >= 5 cells on chr16 and chr17."""
    highres_adata = highres_adata[highres_adata.obs['cluster_size'] >= 5, highres_adata.var['chr'].isin(['13', '16', '17'])].copy()

    # Since the 10-13 DLP rerun one cell has no clone, which turned the clones into floats
    # and added a "nan" clone to the legend. Leave it out and keep the clones categorical.
    highres_adata = highres_adata[highres_adata.obs['reassigned'].notna()].copy()
    highres_adata.obs['reassigned'] = highres_adata.obs['reassigned'].astype(int).astype('category')

    highres_adata = scgenome.tl.sort_clusters(
        highres_adata,
        layer_name='corrected_scaled',
        agg_layers={'corrected_scaled': np.nanmean})

    highres_adata = scgenome.tl.sort_cells(
        highres_adata,
        layer_name='corrected_scaled')

    # Subclusters with the chr16 11-12 Mb amplification are ordered after the rest
    highres_adata.obs['amp'] = highres_adata[:,
        (highres_adata.var['chr'] == '16') &
        (highres_adata.var['start'] >= 11000000) &
        (highres_adata.var['start'] <= 12000000)].layers['corrected_scaled'].mean(axis=1)

    highres_adata.obs.loc[highres_adata.obs['amp'] > 2.5, 'cluster_order'] += 100

    highres_adata.obs['selected'] = False
    highres_adata.obs.loc[highres_adata.obs['cluster_id'].isin(['40', '60', '73', '45', '63']), 'selected'] = True

    highres_adata = highres_adata[highres_adata.obs.sort_values(['reassigned', 'cluster_order', 'cell_order'], ascending=False).index]

    cluster_cmap = {}
    for i, cluster_id in enumerate(highres_adata.obs['cluster_id'].unique()):
        cluster_cmap[cluster_id] = matplotlib.colors.to_hex(cc.glasbey_bw[i])

    fig = plt.figure(figsize=(3, 3.5), dpi=300)
    scgenome.pl.plot_heatmap_fig(
        highres_adata[:, highres_adata.var['chr'].isin(['16', '17'])],
        layer_name='corrected_scaled',
        vmin=0,
        vmax=6,
        style='white',
        annotation_fields=['reassigned', 'cluster_id', 'selected'],
        annotation_cmap={'cluster_id': cluster_cmap},
        cmap='coolwarm',
        fig=fig)

    _common.savefig(fig, f'figures/bespoke/{PATIENT_ID}_svs/full_cn_matrix.svg', bbox_inches='tight')


def plot_cn_clusters_chr16_chr17(cl_adata):
    """CN profile of each selected subcluster over chr16 0-40 Mb and chr17 from 23 Mb."""
    chr16_start = 0
    chr16_end = cl_adata.var[(cl_adata.var['chr'] == '16') & (cl_adata.var['end'] < 40000000)]['end'].max() + 2000000
    chr17_start = cl_adata.var[(cl_adata.var['chr'] == '17') & (cl_adata.var['end'] > 23000000)]['start'].min() - 2000000
    chr17_end = cl_adata.var.groupby(['chr'])['end'].max()['17']

    chr16_len = chr16_end - chr16_start
    chr17_len = chr17_end - chr17_start

    # Width ratios and figure width follow the plotted lengths
    width_ratios = [chr16_len, chr17_len]
    row_height = 0.75
    total_width = 4 * (chr16_len + chr17_len) / 100_000_000

    fig, axes = plt.subplots(
        nrows=len(SELECTED_SUBCLUSTERS),
        ncols=2,
        figsize=(total_width, row_height * len(SELECTED_SUBCLUSTERS)),
        dpi=300,
        sharex='col',
        sharey='row',
        gridspec_kw={'width_ratios': width_ratios, 'hspace': 0.3, 'wspace': 0.15}
    )

    for row_idx, cluster_id in enumerate(SELECTED_SUBCLUSTERS):
        plot_data = scgenome.tl.get_obs_data(cl_adata, cluster_id, layer_names=['corrected_scaled', 'state'])
        cluster_size = cl_adata.obs.query('cluster_id == @cluster_id')['cluster_size'].values[0]

        ax_chr16 = axes[row_idx, 0]
        region_mapper = scgenome.pl.RegionMapper.for_chromosome(chromosome='16', start=chr16_start, end=chr16_end, genome='hg19', major_spacing=2e7, minor_spacing=2e7)
        scgenome.pl.plot_profile(plot_data, 'corrected_scaled', ax=ax_chr16, hue='state', s=3, region_mapper=region_mapper, rasterized=True)
        ax_chr16.set_ylim((0, 9))
        ax_chr16.get_legend().remove()
        ax_chr16.set_ylabel(f'clone {cluster_id}\n(n={cluster_size})', rotation=0, ha='right', va='center')

        ax_chr17 = axes[row_idx, 1]
        region_mapper = scgenome.pl.RegionMapper.for_chromosome(chromosome='17', start=chr17_start, end=chr17_end, genome='hg19', major_spacing=2e7, minor_spacing=2e7)
        scgenome.pl.plot_profile(plot_data, 'corrected_scaled', ax=ax_chr17, hue='state', s=3, region_mapper=region_mapper, rasterized=True)
        ax_chr17.set_ylim((0, 9))
        ax_chr17.get_legend().remove()
        ax_chr17.set_ylabel('')

    axes[0, 0].set_title('16p')
    axes[0, 1].set_title('17q')

    sns.despine()
    _common.savefig(fig, f'figures/bespoke/{PATIENT_ID}_svs/cn_clusters_chr16_chr17_combined.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])

    cl_adata, highres_adata = load_data(_common.project_dir())

    plot_entropy_subclusters(highres_adata)
    plot_full_cn_matrix(highres_adata)
    plot_cn_clusters_chr16_chr17(cl_adata)


if __name__ == '__main__':
    main()
