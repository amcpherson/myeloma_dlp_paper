#!/usr/bin/env python
"""CN heatmaps for the figure panels, one SVG per entry in cn_heatmaps.yaml.

Replaces the heatmap cells of notebooks/figures/example_heatmaps.md, which was
rerun by hand once per patient, and the clone heatmap in
notebooks/cn_events/multi_allele_events.md.

    python scripts/figures/cn_profiles/cn_heatmaps.py [--patient ID ...] [--outdir DIR]

Each CN matrix also writes legend_clones_{patient}.svg beside it. Clone colours
follow the clone tree's leaf order, so they stay fixed when cells are
reassigned. The CN and allele CN legends are not drawn here yet.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import anndata as ad  # noqa: E402
import matplotlib.colors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scgenome  # noqa: E402
import seaborn as sns  # noqa: E402
import yaml  # noqa: E402

import mmdlp.clones  # noqa: E402
import mmdlp.dataload  # noqa: E402
import mmdlp.plots  # noqa: E402

MANIFEST = Path(__file__).with_name('cn_heatmaps.yaml')

# SNV VAF matrix, measured on Fig 1A: (left, top, width, height) in points
SNV_FIGSIZE_PT = np.array([160, 160])
SNV_HEATMAP_PT = (15, 5, 100.9, 120.3)
SNV_CLONES_PT = (15, 127.1, 100.9, 3.5)         # clone colour strip below the heatmap
SNV_COLORBAR_PT = (122.7, 22.4, 6.3, 37.8)
SNV_FONT_SIZE = 7


def save_clone_legend(colors, output, patient_id):
    """legend_clones_{patient}.svg next to the CN matrix ``output``."""
    fig, ax = plt.subplots()
    mmdlp.plots.generate_color_legend(colors, ax=ax, title='Clone')
    _common.savefig(fig, str(Path(output).with_name(f'legend_clones_{patient_id}.svg')))


def load_cells(patient_id):
    """Per-cell CN for a patient, without problem cells and WGD cells."""
    project_dir = _common.project_dir()
    patient_data = mmdlp.dataload.load_patient_data(project_dir, str(_common.REPO_DIR), patient_id)
    adata = patient_data['adata']

    problematic_cells = pd.read_csv(_common.repo_path('annotation/dlp/problem_cells.csv'))
    wgd_cells = pd.read_csv(f'{project_dir}/data/dlp/cn_events/wgd_cells.csv')

    adata = adata[~adata.obs.index.isin(problematic_cells['cell_id']), :].copy()
    adata = adata[~adata.obs.index.isin(wgd_cells['cell_id']), :].copy()

    return adata


def load_clones(patient_id):
    """Per-clone CN for a patient: medians over all cells of each clone.

    Unlike load_cells, problem and WGD cells are not removed first, matching
    multi_allele_events.md. Clones of a single cell are dropped.
    Rows are ordered by the clone tree in clone_cn_matrix.
    """
    project_dir = _common.project_dir()
    patient_data = mmdlp.dataload.load_patient_data(project_dir, str(_common.REPO_DIR), patient_id)
    adata = patient_data['adata']

    adata_clusters = mmdlp.clones.aggregate_clone_cn(adata, 'reassigned')
    adata_clusters.obs.index = 'clone_' + adata_clusters.obs.index

    adata_clusters = adata_clusters[adata_clusters.obs['cluster_size'] > 1].copy()

    adata_clusters = scgenome.tl.sort_cells(adata_clusters, layer_name=['A', 'B', 'state'])

    adata_clusters = mmdlp.plots.add_allele_state_layer(adata_clusters)

    return adata_clusters


def draw_clone_bar(ax, clone_labels, clone_rgba):
    """Clone colour column, one row per heatmap row, with the clone numbers to its right."""
    ax.imshow(clone_rgba, aspect='auto', interpolation='none')
    ax.grid(False)
    ax.set_xticks([0.0], ['Clone'], rotation=0, ha='center')

    # Clone numbers right of the bar, centred on each run of rows (as Fig 2C)
    run_starts = np.flatnonzero(np.r_[True, clone_labels[1:] != clone_labels[:-1]])
    run_ends = np.r_[run_starts[1:], len(clone_labels)]
    ax.yaxis.tick_right()
    ax.set_yticks(
        (run_starts + run_ends - 1) / 2,
        [str(clone_labels[i]).removeprefix('clone_') for i in run_starts],
    )
    ax.tick_params(axis='y', left=False, right=False, pad=2)
    [i.set_visible(False) for i in ax.spines.values()]


def plot_cn_matrix(adata, clone_colors, clone_annotation, figsize, cell_order_fields,
                   font_size=6, tick_length=3.5, tick_pad=3.5, line_width=0.5):
    """Total CN, allele-specific CN and a clone column, side by side.

    ``clone_annotation(g)`` returns the clone label of each row in plot order,
    given the result of the total CN plot.
    """
    adata = mmdlp.plots.add_allele_state_layer(adata)

    # Smaller figures get more dpi, so the heatmaps keep the pixels of an 8 inch wide one
    fig, axes = plt.subplots(ncols=3, width_ratios=[2, 2, 0.05], figsize=figsize, dpi=300 * 8 / figsize[0])

    ax = axes[0]
    total_kwargs = dict(obs_order_fields=cell_order_fields) if cell_order_fields else {}
    g = scgenome.pl.plot_tcn_heatmap(
        adata[:, adata.var['has_allele_cn']],
        layer_name='state',
        ax=ax,
        **total_kwargs,
        style='white',
    )
    ax.set_xlabel('')
    mmdlp.plots.remove_xticklabels(ax, mmdlp.plots.HIDDEN_CHROMOSOME_LABELS)

    ax = axes[1]
    scgenome.pl.plot_heatmap(
        adata[g['adata'].obs.index, adata.var['has_allele_cn']],
        layer_name='allele_state',
        cmap=mmdlp.plots.allele_state_cmap,
        ax=ax,
        style='white',
        rasterized=True,
    )
    ax.set_xlabel('')
    mmdlp.plots.remove_xticklabels(ax, mmdlp.plots.HIDDEN_CHROMOSOME_LABELS)

    ax = axes[2]
    clone_labels = np.asarray(clone_annotation(adata, g)).ravel()
    _, clone_rgba = scgenome.pl.map_categorical_colors(clone_annotation(adata, g), cmap=clone_colors)
    draw_clone_bar(ax, clone_labels, clone_rgba)

    for ax in axes:
        ax.tick_params(labelsize=font_size, length=tick_length)
        ax.tick_params(axis='x', width=line_width, pad=tick_pad)
        for divider in ax.lines:
            divider.set_linewidth(line_width)

    plt.subplots_adjust(wspace=0.05)

    return fig


def cell_clone_colors(patient_id, adata):
    """Colour per clone, keyed by the reassigned column's own values (ints), which also set the row order."""
    clones = {str(c): c for c in adata.obs['reassigned'].unique()}
    return {clones[c]: v for c, v in _common.clone_colors(patient_id, clones).items() if c in clones}


def cell_cn_matrix(patient_id, output, figsize=(8, 3), **style):
    adata = load_cells(patient_id)
    colors = cell_clone_colors(patient_id, adata)

    fig = plot_cn_matrix(
        adata, colors,
        clone_annotation=lambda adata, g: adata[g['adata'].obs.index, adata.var['has_allele_cn']].obs[['reassigned']].copy().values,
        figsize=figsize,
        cell_order_fields=['reassigned', 'cell_order'],
        **style,
    )
    _common.savefig(fig, output, bbox_inches='tight')
    save_clone_legend(colors, output, patient_id)


def cell_tcn_matrix(patient_id, output, heatmap_pt, clone_bar_pt, font='Arial', font_size=7, line_width=0.475):
    """Total CN and clone column of cell_cn_matrix, at the panel's size.

    In points, ``heatmap_pt`` is the heatmap's [width, height] and
    ``clone_bar_pt`` the clone column's [gap from the heatmap, width].
    """
    adata = load_cells(patient_id)
    colors = cell_clone_colors(patient_id, adata)
    width, height = heatmap_pt
    bar_gap, bar_width = clone_bar_pt
    total_width = width + bar_gap + bar_width

    rc = {'font.family': font, 'xtick.major.size': 2.05, 'xtick.major.width': line_width, 'xtick.major.pad': 1.8,
          'ytick.major.size': 0}
    with plt.rc_context(rc):
        # The axes fill the figure; bbox_inches='tight' makes room for the labels
        fig = plt.figure(figsize=(total_width / 72, height / 72), dpi=300)

        ax = fig.add_axes([0, 0, width / total_width, 1])
        g = scgenome.pl.plot_tcn_heatmap(
            adata[:, adata.var['has_allele_cn']],
            layer_name='state',
            ax=ax,
            obs_order_fields=['reassigned', 'cell_order'],
            style='white',
        )
        ax.set_xlabel('')
        mmdlp.plots.remove_xticklabels(ax, mmdlp.plots.HIDDEN_CHROMOSOME_LABELS)
        ax.tick_params(axis='x', labelsize=font_size)
        for line in ax.lines:
            line.set_linewidth(line_width)

        ax = fig.add_axes([(width + bar_gap) / total_width, 0, bar_width / total_width, 1])
        clone_labels = g['adata'].obs[['reassigned']].values
        _, clone_rgba = scgenome.pl.map_categorical_colors(clone_labels, cmap=colors)
        draw_clone_bar(ax, clone_labels.ravel(), clone_rgba)
        ax.tick_params(labelsize=font_size)

        _common.savefig(fig, output, bbox_inches='tight')
    save_clone_legend(colors, output, patient_id)


def clone_cn_matrix(patient_id, output):
    adata = load_clones(patient_id)

    clones = set(adata.obs.index)
    colors = {c: v for c, v in _common.clone_colors(patient_id, clones, prefix='clone_').items() if c in clones}

    # Rows top to bottom in the clone tree's left to right leaf order (colors
    # is in that order), as in the tree figures
    tree_rank = {c: i for i, c in enumerate(colors)}
    adata.obs['tree_order'] = adata.obs.index.map(tree_rank).astype(int)

    fig = plot_cn_matrix(
        adata, colors,
        clone_annotation=lambda adata, g: g['adata'].obs.reset_index()[['reassigned']],
        figsize=(8, 1),
        cell_order_fields=['tree_order'],
    )
    _common.savefig(fig, output, bbox_inches='tight')
    save_clone_legend(colors, output, patient_id)


def snv_vaf_matrix(patient_id, output):
    """Pseudobulk VAF of every SNV in each clone, at the size and in the layout of Fig 1A."""
    project_dir = _common.project_dir()
    pseudobulk = ad.read_h5ad(project_dir + f'/data/dlp/recluster_snvs/pyro/pseudobulk/pseudobulk_{patient_id}-reassigned.h5ad')
    tree = _common.clone_tree(patient_id)

    # SNVs the reclustering put on its null branch (best explained as absent) are not in the tree
    pseudobulk = pseudobulk[:, pseudobulk.var['pyro_branch'].astype(str) != 'null']

    # Clones (columns) in the left to right leaf order of the clone tree figure,
    # SNVs (rows) grouped by tree branch, top to bottom in the same traversal
    clone_order = [c.name.removeprefix('clone_') for c in tree.get_terminals()]
    branch_rank = {c.name: i for i, c in enumerate(tree.find_clades())}
    assert set(clone_order) == set(pseudobulk.obs.index.astype(str))
    assert pseudobulk.var['pyro_branch'].astype(str).isin(branch_rank).all()
    snv_order = np.argsort(pseudobulk.var['pyro_branch'].astype(str).map(branch_rank).values, kind='stable')

    plot_df = pseudobulk.to_df('VAF').iloc[:, snv_order].T
    plot_df.columns = plot_df.columns.astype(str)
    plot_df = plot_df[clone_order]

    colors = _common.clone_colors(patient_id)
    text = dict(fontsize=SNV_FONT_SIZE)

    fig = plt.figure(figsize=SNV_FIGSIZE_PT / 72, dpi=600)

    def add_axes(left, top, width, height):
        """Axes at a position in points from the figure's top left corner."""
        w, h = SNV_FIGSIZE_PT
        return fig.add_axes([left / w, 1 - (top + height) / h, width / w, height / h])

    ax = add_axes(*SNV_HEATMAP_PT)
    cbar_ax = add_axes(*SNV_COLORBAR_PT)
    sns.heatmap(plot_df, ax=ax, cbar_ax=cbar_ax, cmap='Reds', xticklabels=False, yticklabels=False, rasterized=True)
    ax.set_xlabel('')
    ax.set_ylabel('SNV', labelpad=4, **text)

    cbar_ax.set_title('VAF', loc='left', pad=9, **text)
    cbar_ax.tick_params(length=0, pad=3.3, labelsize=SNV_FONT_SIZE)
    cbar_ax.set_yticks([0, 0.5, 1], ['0.0', '0.5', '1.0'])
    # The end labels stay within the height of the bar
    for label, va in zip(cbar_ax.get_yticklabels(), ['bottom', 'center', 'top']):
        label.set_verticalalignment(va)

    ax = add_axes(*SNV_CLONES_PT)
    ax.imshow([[matplotlib.colors.to_rgb(colors[c]) for c in clone_order]], aspect='auto', interpolation='none')
    ax.set_xticks(range(len(clone_order)), clone_order, **text)
    ax.set_yticks([])
    ax.tick_params(axis='x', length=1.7, width=0.8, pad=2.5)
    ax.set_xlabel('Clone', labelpad=1, **text)
    ax.spines[:].set_visible(False)

    _common.savefig(fig, output, bbox_inches='tight')


PLOTS = {
    'cell_cn_matrix': cell_cn_matrix,
    'cell_tcn_matrix': cell_tcn_matrix,
    'clone_cn_matrix': clone_cn_matrix,
    'snv_vaf_matrix': snv_vaf_matrix,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--patient', action='append', default=None,
                        help='only plot entries for this patient (repeatable)')
    args = _common.setup(parser=parser)

    entries = yaml.safe_load(MANIFEST.read_text())['heatmaps']
    if args.patient:
        entries = [e for e in entries if e['patient_id'] in args.patient]
        if not entries:
            sys.exit(f'no manifest entries for {args.patient}')

    for entry in entries:
        options = {k: v for k, v in entry.items() if k not in ('kind', 'patient_id', 'output')}
        PLOTS[entry['kind']](entry['patient_id'], entry['output'], **options)


if __name__ == '__main__':
    main()
