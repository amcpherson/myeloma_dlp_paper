#!/usr/bin/env python
"""Subclonal deletions in 96548 on chromosomes X and 22: CN matrix, clone profiles with SV arcs and SNV spacing, and breakpoint read support.

Replaces notebooks/vignettes/apobec_svs/subclonal_dels_96548.md, which was
rerun by hand with chromosome and cluster_id edited. PANELS lists the runs
behind the figure panels. The notebook's unsaved total CN state matrix is
left out.

The 10-13 DLP rerun renumbered the 96548 clones. Panel filenames keep the
first-submission clone numbers, so figures/panels/README.md still names the
same panels and no new name reuses an old one for a different clone; plot
titles show the current clone. First-submission clones
3, 5 and 7 are now clones 1, 3 and 5. Old clone 7's cells split between new
clones 5 and 6, but its private SNVs went to new clone 5, so clone 5 takes
its place.

Writes, in figures/bespoke/apobec_svs/:
    subclonal_dels_matrix_96548_chromosome_{X,22}.svg                   Fig 6
    subclonal_dels_96548_cluster_{3,5}_chromosome_X.svg                 Fig 6
    subclonal_dels_96548_cluster_{5,7}_chromosome_22.svg                Fig 6
    subclonal_dels_96548_cluster_7_chromosome_{X,22}_brkevidence.svg    Fig 6
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import warnings  # noqa: E402

import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import scgenome  # noqa: E402
import seaborn as sns  # noqa: E402
import wgs_analysis.annotation.position  # noqa: E402

import mmdlp.clones  # noqa: E402
import mmdlp.plots  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

PATIENT_ID = '96548'

# Per chromosome: clones whose profile is a panel, and the clone whose SV breakpoints
# are shown in the breakpoint read support heatmap. Each entry maps the clone number
# in the panel filename (first-submission numbering) to the current clone.
PANELS = {
    'X': {'profile_clusters': {'3': '1', '5': '3'}, 'brkevidence_cluster': {'7': '5'}},
    '22': {'profile_clusters': {'5': '3', '7': '5'}, 'brkevidence_cluster': {'7': '5'}},
}

# Clones in the breakpoint read support heatmap, rows in first-submission order
# (old clones 3, 5, 6, 7)
BRKEVIDENCE_CLONES = [1, 3, 6, 5]

# Chromosome length that gets the base figure width
REFERENCE_CHR_LEN = 155500000

STRAND_COLORS = {
    ('+', '+'): '#023eff',
    ('+', '-'): '#ff7c00',
    ('-', '+'): '#1ac938',
    ('-', '-'): '#e8000b',
    ('+', '?'): '#8b2be2',
    ('-', '?'): '#9f4800',
}


def load_data(project_dir):
    """CN, SNV and SV data of 96548, with clones from the reassigned adata."""
    patient_id = PATIENT_ID

    signals_filename = f'{project_dir}/data/dlp/signals/signals_{patient_id}.h5'
    adata = ad.read_h5ad(signals_filename)

    snv_adata_filename = f'{project_dir}/data/dlp/anndatas/snvs_{patient_id}.h5'
    snv_adata = ad.read_h5ad(snv_adata_filename)

    reassigned_adata_filename = f'{project_dir}/data/dlp/reassigned_adatas/corrected_reassigned_snv_{patient_id}.h5'
    reassigned_adata = ad.read_h5ad(reassigned_adata_filename)

    destruct_filename = f'{project_dir}/data/dlp/destruct/destruct_breakpoints_{patient_id}.csv'
    destruct = pd.read_csv(destruct_filename, sep='\t', low_memory=False, dtype={'chromosome_1': str, 'chromosome_2': str})

    destruct_counts_filename = f'{project_dir}/data/dlp/destruct/destruct_counts_{patient_id}.csv.gz'
    destruct_counts = pd.read_csv(destruct_counts_filename)

    destruct_counts = destruct_counts.merge(
        reassigned_adata.obs.reset_index(drop=True).rename(columns={'brief_cell_id': 'cell_id'})[['cell_id', 'reassigned']])
    destruct_counts = destruct_counts.groupby(['prediction_id', 'reassigned'])['read_count'].sum().reset_index()

    adata.obs['reassigned'] = reassigned_adata.obs['reassigned']
    snv_adata.obs['reassigned'] = reassigned_adata.obs['reassigned']
    adata = adata[adata.obs['reassigned'].notnull()]

    clust_snv_adata = mmdlp.clones.aggregate_clone_snvs(snv_adata)

    snvs = snv_adata.var.copy()
    snvs['chrom'] = snvs['chromosome']
    snvs['coord'] = snvs['position']
    snvs = wgs_analysis.annotation.position.annotate_adjacent_distance(snvs)
    snvs['start'] = snvs['coord']
    snvs['chr'] = snvs['chromosome']

    cl_adata = scgenome.tl.aggregate_clusters(
        adata,
        agg_layers={
            'copy': 'mean',
            'state': 'median'},
        cluster_field='reassigned')

    return dict(
        adata=adata,
        cl_adata=cl_adata,
        clust_snv_adata=clust_snv_adata,
        snvs=snvs,
        destruct=destruct,
        destruct_counts=destruct_counts,
    )


def plot_matrix(data, chromosome, chr_len):
    """Copy number of every cell on the chromosome, ordered by clone."""
    adata = data['adata']

    fig = plt.figure(figsize=(2 * chr_len / REFERENCE_CHR_LEN, 3), dpi=300)

    scgenome.pl.plot_heatmap_fig(
        adata[:, adata.var['chr'] == chromosome],
        layer_name='copy',
        annotation_fields=['reassigned'],
        obs_order_fields=['reassigned'],
        cmap='coolwarm',
        vmin=0,
        vmax=4,
        style='white',
        fig=fig)

    _common.savefig(fig, f'figures/bespoke/apobec_svs/subclonal_dels_matrix_{PATIENT_ID}_chromosome_{chromosome}.svg')


def select_breakpoints(data, chromosome, cluster_id):
    """Breakpoints on the chromosome with >= 10 reads, >= 5 of them from the clone."""
    brks = data['destruct'].merge(data['destruct_counts'].query(f'reassigned == {cluster_id}'), on='prediction_id')
    brks = brks.query(f'chromosome_1 == "{chromosome}" or chromosome_2 == "{chromosome}"').query('num_reads >= 10').query('read_count >= 5')
    return brks


def plot_clone_profile(data, chromosome, chr_len, cluster_id, panel_label):
    """Clone CN with arcs of its breakpoints, above the distance of its SNVs to their neighbours."""
    cl_adata = data['cl_adata']
    snvs = data['snvs']

    brks = select_breakpoints(data, chromosome, cluster_id)

    fig, axes = plt.subplots(nrows=2, height_ratios=[2, 1], figsize=(2.5 * chr_len / REFERENCE_CHR_LEN + 0.5, 1.25), dpi=300, sharex=True, sharey=False)

    ax = axes[0]
    scgenome.pl.plot_tcn_profile(
        cl_adata, obs_id=cluster_id, value_layer_name='copy', state_layer_name='state',
        ax=ax, s=5, chromosome=chromosome,
        rasterized=True,
    )
    ax.set_ylim((-0.1, 3))
    ax.set_ylabel('CN', rotation=0, ha='right')
    sns.despine()
    ax.get_legend().remove()

    scgenome.plotting.cn.plot_rearrangement_arcs(
        brks,
        ax=ax,
        chromosome=chromosome,
        height_diff_strand=0.2,
        height_same_strand=0.4,
        height_out_of_view=0.6,
        show_rail_labels=True,
        label_fontsize=6,
        strand_colors=STRAND_COLORS,
    )

    # SNVs present in the clone (VAF > 0.02)
    selected_snvs = data['clust_snv_adata'].to_df('vaf').loc[cluster_id]
    selected_snvs = selected_snvs[selected_snvs > 0.02]

    clone_snvs = snvs.loc[selected_snvs.index]
    clone_snvs = wgs_analysis.annotation.position.annotate_adjacent_distance(clone_snvs)

    ax = axes[1]
    scgenome.pl.plot_profile(
        clone_snvs, y='adjacent_distance', hue='is_apobec_snv',
        ax=ax, chromosome=chromosome, s=5, rasterized=True,
        palette={True: "#ff4545", False: "#C1C1C1"})
    ax.set_yscale('log')
    ax.set_ylabel('Adj.\ndist.', rotation=0, ha='right')
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1))

    cluster_size = cl_adata.obs.loc[cluster_id, 'cluster_size']
    plt.suptitle(f'clone {cluster_id}\n(n={cluster_size})', size=8)
    plt.subplots_adjust(top=0.65)

    _common.savefig(fig, f'figures/bespoke/apobec_svs/subclonal_dels_{PATIENT_ID}_cluster_{panel_label}_chromosome_{chromosome}.svg')


def plot_brkevidence(data, chromosome, cluster_id, panel_label):
    """Reads per clone supporting each of the clone's breakpoints, normalized by clone coverage."""
    adata = data['adata']
    brks = select_breakpoints(data, chromosome, cluster_id)

    plot_data = data['destruct_counts'].set_index(['prediction_id', 'reassigned'])['read_count'].unstack().loc[brks['prediction_id'].values]
    plot_data = plot_data / adata.obs.groupby('reassigned')['coverage_depth'].sum()

    fig = mmdlp.plots.plot_breakpoint_evidence(plot_data, figsize=(6, 2), clones=BRKEVIDENCE_CLONES)

    _common.savefig(fig, f'figures/bespoke/apobec_svs/subclonal_dels_{PATIENT_ID}_cluster_{panel_label}_chromosome_{chromosome}_brkevidence.svg')


def main():
    _common.setup(__doc__.split('\n\n')[0])

    data = load_data(_common.project_dir())

    for chromosome, panels in PANELS.items():
        chr_len = data['adata'].var.loc[data['adata'].var['chr'] == chromosome, 'end'].max()

        plot_matrix(data, chromosome, chr_len)
        for panel_label, cluster_id in panels['profile_clusters'].items():
            plot_clone_profile(data, chromosome, chr_len, cluster_id, panel_label)
        for panel_label, cluster_id in panels['brkevidence_cluster'].items():
            plot_brkevidence(data, chromosome, cluster_id, panel_label)


if __name__ == '__main__':
    main()
