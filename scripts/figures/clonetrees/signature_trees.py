#!/usr/bin/env python
"""Clone trees with branch lengths split by SNV signature, and the ancestral fraction of age associated SNVs.

Replaces notebooks/figures/plot_signature_trees.md. The notebook's
root_fraction_summary, SBS9 table and 99952 mutation spectra are not panels
and are left out.

Writes:
    figures/clonetrees/clonetrees.svg           Fig 2, 4, Supp Fig 4
    figures/clonetrees/root_fraction_bar.svg    Fig 2
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import copy  # noqa: E402
import warnings  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import mmdlp.dataload  # noqa: E402
import mmdlp.sigtreeplot  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

STAGE_COLORS = {'NDMM': '#9BBB59', 'RRMM': "#59B4BB", 'SMM': '#8064A2', 'MGUS': '#F79646'}

# Stages in the root fraction plot, in order
STAGE_ORDER = ['NDMM', 'RRMM']


def load_trees(project_dir, patient_info):
    """Signature annotated tree, clone sizes and signature matrix per patient; sets n_clones."""
    repo_dir = str(_common.REPO_DIR) + '/'

    data = {}
    patient_info['n_clones'] = None

    for patient_id in patient_info['isabl_patient_id'].unique().tolist():
        print(patient_id)
        patient_data = mmdlp.dataload.load_patient_data(
            project_dir, repo_dir, patient_id)
        tree, clone_sizes, sig_matrix = mmdlp.sigtreeplot.preprocess_tree_data(patient_data)
        data[patient_id] = {
            'tree': tree,
            'clone_sizes': clone_sizes,
            'sig_matrix': sig_matrix,
        }

        patient_info.loc[patient_info['isabl_patient_id'] == patient_id, 'n_clones'] = len(clone_sizes)

    return data


def layout_rows_fixed_unit_width(
    row_widths_all,
    *,
    in_per_unit=0.22,        # inches per "clone unit" (controls bar width consistency)
    wspace_in=0.15,          # inches between panels
    row_height_in=4.0,       # inches per row axes height
    hspace_in=0.25,          # inches between rows
    outer_lr_in=(1.2, 0.3),  # (left,right) outer margins in inches (left bigger for row labels)
    outer_tb_in=(0.6, 0.8),  # (bottom,top) outer margins in inches
    align="left",            # "left" or "center"
    dpi=100,
):
    """Figure with rows of axes whose widths are proportional to clone counts, same scale in every row."""
    nrows = len(row_widths_all)
    max_units = max((sum(row) for row in row_widths_all), default=0)
    max_npanels = max((len(row) for row in row_widths_all), default=0)

    fig_w = outer_lr_in[0] + (max_units * in_per_unit) + (max(0, max_npanels - 1) * wspace_in) + outer_lr_in[1]
    fig_h = outer_tb_in[1] + (nrows * row_height_in) + (max(0, nrows - 1) * hspace_in) + outer_tb_in[0]

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)

    def fx(x_in): return x_in / fig_w
    def fy(y_in): return y_in / fig_h

    left = fx(outer_lr_in[0])
    right = 1 - fx(outer_lr_in[1])
    top = 1 - fy(outer_tb_in[1])

    row_h = fy(row_height_in)
    row_gap = fy(hspace_in)
    wspace = fx(wspace_in)
    unit_w = fx(in_per_unit)

    axs_by_row = []
    for r, widths in enumerate(row_widths_all):
        y = top - (r + 1) * row_h - r * row_gap

        row_units = sum(widths)
        npan = len(widths)
        row_total_w = row_units * unit_w + max(0, npan - 1) * wspace

        if align == "left":
            x0 = left
        elif align == "center":
            x0 = left + 0.5 * ((right - left) - row_total_w)
        else:
            raise ValueError("align must be 'left' or 'center'")

        x = x0
        row_axes = []
        for u in widths:
            w = u * unit_w
            ax = fig.add_axes([x, y, w, row_h])
            row_axes.append(ax)
            x += w + wspace
        axs_by_row.append(row_axes)

    return fig, axs_by_row


def plot_clonetrees(patient_info, data):
    # MM patients split over two rows, then SMM and MGUS
    mm_patients = patient_info[patient_info['stage'].isin(['NDMM', 'RRMM'])].reset_index(drop=True)
    smm_patients = patient_info[patient_info['stage'] == 'SMM'].reset_index(drop=True)
    mgus_patients = patient_info[patient_info['stage'] == 'MGUS'].reset_index(drop=True)

    n_mm = len(mm_patients)
    row1_mm = mm_patients.iloc[:n_mm//2]
    row2_mm = mm_patients.iloc[n_mm//2:]
    row3_patients = pd.concat([smm_patients, mgus_patients], ignore_index=True)

    # Widths per panel (in clone units)
    row_data = [
        ('MM (Row 1)', row1_mm, row1_mm['n_clones'].tolist()),
        ('MM (Row 2)', row2_mm, row2_mm['n_clones'].tolist()),
        ('SMM + MGUS', row3_patients, row3_patients['n_clones'].tolist()),
    ]

    row_widths_all = [w for (_, _, w) in row_data]

    fig, axs_by_row = layout_rows_fixed_unit_width(
        row_widths_all,
        in_per_unit=0.22,         # inches per clone
        wspace_in=0.75,           # inches between panels
        row_height_in=2.5,        # inches per row
        hspace_in=0.75,           # inches between rows
        outer_lr_in=(1.4, 0.3),   # extra left margin for row labels
        outer_tb_in=(0.6, 1.0),   # extra top for overall title
        align="left",
    )

    fig.suptitle('Patient Signature Trees by Clinical Category', fontsize=14)

    for r, (row_label, row_patients, widths) in enumerate(row_data):
        # Row label in the left margin, aligned with row center
        pos0 = axs_by_row[r][0].get_position()
        y_center = pos0.y0 + pos0.height / 2
        fig.text(0.01, y_center, row_label, ha='left', va='center', fontsize=12)

        for ax, (_, patient_row) in zip(axs_by_row[r], row_patients.iterrows()):
            patient_id = patient_row['isabl_patient_id']
            n_clones = int(patient_row['n_clones'])

            mmdlp.sigtreeplot.plot_clone_tree(
                data[patient_id]['tree'], data[patient_id]['clone_sizes'], data[patient_id]['sig_matrix'],
                hue_order=mmdlp.sigtreeplot.sig_order,
                palette=mmdlp.sigtreeplot.sig_color,
                ax=ax,
                scale_cell_fraction=0.05)

            ax.set_xticks([])
            ax.set_xlim(-0.5, n_clones - 0.5)
            ax.spines[['top', 'right', 'bottom']].set_visible(False)
            ax.set_title(patient_id, y=1.02)

        # Legends right of the first row's last tree
        if r == 0:
            legend = mmdlp.sigtreeplot.plot_signature_legend(ax, bbox_to_anchor=(1.1, 1.0))
            ax.add_artist(legend)
            legend = mmdlp.sigtreeplot.plot_leaf_legend(ax, bbox_to_anchor=(1.1, 0.5))

    _common.savefig(fig, 'figures/clonetrees/clonetrees.svg', bbox_inches='tight')


def root_fraction(patient_info, data):
    """Per patient depth of the age associated (Aging signature) tree and the root's share of it."""
    for idx, row in patient_info.iterrows():
        patient_id = row['isabl_patient_id']
        tree = data[patient_id]['tree']
        sig_matrix = data[patient_id]['sig_matrix']
        clone_sizes = data[patient_id]['clone_sizes']

        # Scale each branch to its age associated SNVs
        aging_tree = copy.deepcopy(tree)

        for clade in aging_tree.find_clades():
            aging_fraction = sig_matrix.loc[clade.name, 'Aging']
            clade.branch_length *= aging_fraction

        mean_depth = 0
        mean_depth_cells = 0
        n_terminal = 0
        n_cells = 0
        for clade, depth in aging_tree.depths().items():
            if clade.is_terminal():
                mean_depth += depth
                mean_depth_cells += depth * clone_sizes[clade.name]
                n_terminal += 1
                n_cells += clone_sizes[clade.name]

        mean_depth /= n_terminal
        mean_depth_cells /= n_cells
        root_branch_length = aging_tree.clade.branch_length

        patient_info.loc[idx, 'n_cells'] = n_cells
        patient_info.loc[idx, 'root_branch_length'] = root_branch_length
        patient_info.loc[idx, 'mean_terminal_depth'] = mean_depth
        patient_info.loc[idx, 'mean_terminal_depth_cells'] = mean_depth_cells
        patient_info.loc[idx, 'fraction_root_branch'] = root_branch_length / mean_depth
        patient_info.loc[idx, 'fraction_root_branch_cells'] = root_branch_length / mean_depth_cells

    # Sort by stage order then by mean_terminal_depth within each
    patient_info['cat_order'] = patient_info['stage'].map({c: i for i, c in enumerate(STAGE_ORDER)})
    patient_info_sorted = patient_info.sort_values(
        ['cat_order', 'mean_terminal_depth'], ascending=[True, False]).reset_index(drop=True)

    return patient_info_sorted[patient_info_sorted['stage'].isin(STAGE_ORDER)]


def plot_root_fraction_bar(plot_data):
    bar_data = plot_data.sort_values('fraction_root_branch', ascending=False)
    bar_colors = [STAGE_COLORS[s] for s in bar_data['stage']]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(5, 3), sharex=True,
        gridspec_kw={'height_ratios': [2, 1], 'hspace': 0.15})

    ax_top.bar(range(len(bar_data)), bar_data['fraction_root_branch'],
               color=bar_colors, edgecolor='none')
    ax_top.set_ylabel('Ancestral SNV fraction\n(Age associated)')
    sns.despine(ax=ax_top)

    ax_bot.bar(range(len(bar_data)), bar_data['n_cells'],
               color=bar_colors, edgecolor='none')
    ax_bot.set_ylabel('Num. cells')
    sns.despine(ax=ax_bot)

    ax_bot.set_xticks(range(len(bar_data)))
    ax_bot.set_xticklabels(bar_data['isabl_patient_id'], rotation=45, ha='right', fontsize=9)

    cat_handles = [Patch(facecolor=STAGE_COLORS[c], label=c) for c in STAGE_ORDER]
    ax_top.legend(handles=cat_handles, frameon=False, bbox_to_anchor=(1.02, 1), loc='upper left')

    ax_bot.set_xlim((-0.75, bar_data.shape[0] - 0.25))

    plt.tight_layout()

    _common.savefig(fig, 'figures/clonetrees/root_fraction_bar.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])

    patient_info = pd.read_csv(_common.repo_path('metadata/tables/patient_info.csv'))
    data = load_trees(_common.project_dir(), patient_info)

    plot_clonetrees(patient_info, data)
    plot_root_fraction_bar(root_fraction(patient_info, data))


if __name__ == '__main__':
    main()
