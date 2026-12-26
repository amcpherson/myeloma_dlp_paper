#!/usr/bin/env python
"""Reads supporting each patient's canonical IG translocation per clone, next to the clone tree.

Replaces notebooks/variants/ig_svs_igcaller.md. Calls are IGCaller's oncogenic
IG rearrangements in data/dlp/igcaller; read counts are normalized by each
clone's total coverage depth. MAYO_003 (poor quality) and MAYO_002 (single
clone) are left out, as are patients without a canonical translocation.

Writes:
    figures/ig_svs_igcaller/cohort_igcaller_svs.svg     Fig 1
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import os  # noqa: E402

import anndata as ad  # noqa: E402
import Bio.Phylo  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SHOW_UNASSIGNED = False  # reads from cells with no clone assignment, as a row above each heatmap
NCOLS = 4

# fixed physical dimensions (inches) so heatmap cell size is constant across patients
CELL = 0.22       # heatmap cell size
TREE_W = 1.15     # tree axes width
GAP = 0.06        # tree to heatmap gap
TITLE_H = 0.3     # room for panel title
XLABEL_H = 0.28   # room for the 'IG SV' label
COL_GAP = 0.55
ROW_GAP = 0.35
MARGIN = 0.1


def load_patient_info():
    patient_info = pd.read_csv(_common.repo_path('metadata/tables/patient_info.csv'))

    # Remove MAYO_003 (poor quality) and MAYO_002 (single clone)
    patient_info = patient_info[~patient_info['isabl_patient_id'].isin(['MAYO_003', 'MAYO_002'])]

    return patient_info


def load_patient_sv_counts(project_dir, patient_info, patient_id):
    """ Clone tree and per clone read counts supporting the canonical translocation.
    """
    tx_type = patient_info.set_index('isabl_patient_id').loc[patient_id, 'canonical_translocation']

    ig_rearrangements = pd.read_csv(os.path.join(
        project_dir, f'data/dlp/igcaller/{patient_id}/results/oncogenic_IG_rearrangements.tsv'), sep='\t')
    ig_rearrangements_barcodes = pd.read_csv(os.path.join(
        project_dir, f'data/dlp/igcaller/{patient_id}/results/oncogenic_IG_rearrangements_barcodes.tsv'), sep='\t')

    tree = Bio.Phylo.read(os.path.join(
        project_dir, f'data/dlp/recluster_snvs/pyro/trees/tree_{patient_id}-reassigned.newick'), 'newick')

    event_ids = ig_rearrangements.loc[ig_rearrangements['Rearrangement'] == tx_type, 'Event_ID'].values
    tx_barcodes = ig_rearrangements_barcodes[ig_rearrangements_barcodes['Event_ID'].isin(event_ids)]

    cna_adata = ad.read_h5ad(os.path.join(
        project_dir, f'data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5'))

    if 'reassigned' not in cna_adata.obs.columns:
        cna_adata.obs['reassigned'] = cna_adata.obs['phertilizer_cluster']
    cna_adata.obs['reassigned'] = cna_adata.obs['reassigned'].astype(str)

    snv_adata = ad.read_h5ad(os.path.join(
        project_dir, f'data/dlp/reassigned_adatas/reassigned_snv_{patient_id}.h5'))

    if 'reassigned' not in snv_adata.obs.columns:
        snv_adata.obs['reassigned'] = snv_adata.obs['phertilizer_cluster']

    clusters = snv_adata.obs['reassigned'].astype(str).unique().tolist() + ['nan']
    tx_barcodes = tx_barcodes.merge(
        snv_adata.obs, left_on='Cell_barcode', right_on='brief_cell_id', how='left')
    tx_barcodes['reassigned'] = tx_barcodes['reassigned'].astype(str)
    matrix = (
        tx_barcodes.groupby(['Event_ID', 'reassigned']).size()
        .unstack(fill_value=0).reindex(columns=clusters, fill_value=0))

    # sum read counts across the events supporting the canonical translocation
    matrix = matrix.sum(axis=0).rename('sv').to_frame().T

    # clones in tree leaf order so heatmap rows line up with the tree tips
    leaf_clones = [c.name.split('_')[1] for c in tree.get_terminals()]
    clone_cols = [c for c in matrix.columns if c != 'nan']
    clones = [str(c) for c in leaf_clones if str(c) in clone_cols]

    # coverage depth for normalization
    coverage_depth = cna_adata.obs.groupby('reassigned')['coverage_depth'].sum()

    return dict(
        patient_id=patient_id,
        tx_type=tx_type,
        tree=tree,
        clones=clones,
        counts=matrix[clones].T.values,
        unassigned=matrix[['nan']].T.values if 'nan' in matrix.columns else None,
        coverage_depth=coverage_depth[clones].values,
    )


def plot_cohort_ig_svs(panels):
    """Grid of tree and normalized read count heatmap per patient, one shared colorbar."""
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_under('steelblue')

    # one colour scale shared by every panel and by the single common colorbar
    norm = Normalize(vmin=1e-10, vmax=.5)

    n_events = 1
    heat_w = n_events * CELL
    panel_w = TREE_W + GAP + heat_w

    for p in panels:
        p['nrows'] = len(p['clones'])
        p['height'] = p['nrows'] * CELL + (
            CELL if SHOW_UNASSIGNED and p['unassigned'] is not None else 0.)

    # one grid slot per patient, plus a trailing slot for the shared legend
    nrows_grid = int(np.ceil((len(panels) + 1) / NCOLS))
    row_heights = [
        max([p['height'] for p in panels[r * NCOLS:(r + 1) * NCOLS]] or [0.])
        for r in range(nrows_grid)]

    fig_w = 2 * MARGIN + NCOLS * panel_w + (NCOLS - 1) * COL_GAP
    fig_h = 2 * MARGIN + sum(row_heights) + nrows_grid * (TITLE_H + XLABEL_H) + (nrows_grid - 1) * ROW_GAP

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)

    def slot_origin(idx):
        """ Top left corner (inches from the left/top of the figure) of grid slot idx.
        """
        row, col = divmod(idx, NCOLS)
        x = MARGIN + col * (panel_w + COL_GAP)
        y = MARGIN + sum(row_heights[:row]) + row * (TITLE_H + XLABEL_H + ROW_GAP)
        return x, y

    def add_axes(x, y, w, h):
        """ Axes placed in inches from the left/top of the figure.
        """
        return fig.add_axes([x / fig_w, 1 - (y + h) / fig_h, w / fig_w, h / fig_h])

    for idx, p in enumerate(panels):
        x, y = slot_origin(idx)
        y += TITLE_H

        has_nan = SHOW_UNASSIGNED and p['unassigned'] is not None
        nan_h = CELL if has_nan else 0.
        heat_h = p['nrows'] * CELL

        ax_tree = add_axes(x, y + nan_h, TREE_W, heat_h)
        ax_heat = add_axes(x + TREE_W + GAP, y + nan_h, heat_w, heat_h)

        # tree (horizontal, Bio.Phylo default)
        Bio.Phylo.draw(
            p['tree'], axes=ax_tree, do_show=False,
            label_func=lambda c: c.name.replace('clone_', '') if c.is_terminal() else '')
        ax_tree.set_ylabel('')
        ax_tree.set_xlabel('')
        ax_tree.set_ylim(p['nrows'] + 0.5, 0.5)
        for spine in ax_tree.spines.values():
            spine.set_visible(False)
        ax_tree.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)

        # heatmap (rows=clones aligned to tree leaves)
        y_edges = np.arange(p['nrows'] + 1) + 0.5
        x_edges = np.arange(n_events + 1)
        ax_heat.pcolormesh(
            x_edges, y_edges, p['norm_counts'], cmap=cmap, norm=norm, edgecolors='w', linewidth=0.5)
        ax_heat.set_ylim(p['nrows'] + 0.5, 0.5)
        ax_heat.set_xlim(0, n_events)
        ax_heat.set_xticks([])
        ax_heat.set_yticks([])
        ax_heat.set_xlabel('IG SV')
        ax_heat.tick_params(length=0)
        for spine in ax_heat.spines.values():
            spine.set_edgecolor('w')

        # reads from unassigned cells, as a row above the heatmap
        if has_nan:
            ax_nan = add_axes(x + TREE_W + GAP, y, heat_w, nan_h)
            ax_nan.pcolormesh(
                x_edges, [0, 1], p['unassigned'], cmap=cmap, norm=norm, edgecolors='w', linewidth=0.5)
            ax_nan.set_ylim(1, 0)
            ax_nan.set_xlim(0, n_events)
            ax_nan.set_xticks([])
            ax_nan.set_yticks([0.5])
            ax_nan.set_yticklabels(['unassigned'])
            ax_nan.tick_params(length=0, bottom=False, labelbottom=False)
            for spine in ax_nan.spines.values():
                spine.set_edgecolor('w')

        ax_tree.set_title(
            f'Patient {p["patient_id"]} {p["tx_type"]}', fontsize=8,
            x=(panel_w / 2) / TREE_W, y=1., pad=6)

    # colorbar common to all panels, in the first free grid slot
    x, y = slot_origin(len(panels))
    cax = add_axes(x + 0.35, y + TITLE_H, 0.12, 0.7)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label('Num. reads', fontsize=8)
    cb.ax.tick_params(labelsize=8)

    # annotate the "under" colour used for zero reads
    zero_patch = Patch(facecolor='steelblue', edgecolor='k', linewidth=0.)
    cb.ax.legend(
        [zero_patch], ['0'], loc='upper left', bbox_to_anchor=(-0.2, -0.15),
        fontsize=8, frameon=False, handlelength=1, handleheight=1)

    _common.savefig(fig, 'figures/ig_svs_igcaller/cohort_igcaller_svs.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])
    project_dir = _common.project_dir()

    patient_info = load_patient_info()
    patient_ids = (
        patient_info.loc[~patient_info['canonical_translocation'].isnull(), 'isabl_patient_id']
        .astype(str).tolist())

    panels = [load_patient_sv_counts(project_dir, patient_info, patient_id) for patient_id in patient_ids]

    # tallest trees first so the panel grid packs tightly
    panels = sorted(panels, key=lambda p: -len(p['clones']))

    for p in panels:
        p['norm_counts'] = p['counts'] / p['coverage_depth'][:, np.newaxis]

    plot_cohort_ig_svs(panels)


if __name__ == '__main__':
    main()
