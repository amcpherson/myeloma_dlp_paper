#!/usr/bin/env python
"""Single-patient signature trees at the size of Figure 4H, one SVG per entry in patient_trees.yaml.

Each tree is the one in clonetrees.svg, drawn on its own at the scale the
Figure 4H panel uses for MAYO_004 (8.7 pt per clone, 0.033 pt per SNV, 6 pt
text). Leaf circles are filled with the clone colours of the patient's CN
matrix (cn_heatmaps.py), and the Fraction Cells legend uses grey circles
sized with the same rule as the leaves.

    python scripts/figures/clonetrees/patient_trees.py [--patient ID ...] [--outdir DIR]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import matplotlib.lines as mlines  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import yaml  # noqa: E402

import mmdlp.dataload  # noqa: E402
import mmdlp.sigtreeplot  # noqa: E402

MANIFEST = Path(__file__).with_name('patient_trees.yaml')

# Default scale, that of the Figure 4H tree measured on the panel; entries in
# patient_trees.yaml can set their own (pt_per_clone, pt_per_snv, font_size,
# leaf_font_size)
PT_PER_CLONE = 8.69
PT_PER_SNV = 115.45 / 3500
LINE_SCALE = 0.55         # panel line widths relative to clonetrees.svg
FONT_SIZE = 6

# Leaf circle radius as a fraction of the axes height per unit cell fraction
# (clonetrees.svg uses 0.05). An entry's leaf_radius_pt sets instead the
# radius in points of a clone with all the cells.
SCALE_CELL_FRACTION = 0.12
# Fraction Cells legend: the largest three of these not above the largest clone
LEGEND_FRACTION_STEPS = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
LEGEND_GREY = '0.6'

# With legend: right, the Signatures legend's top left corner is this many
# points right of the axes; the Fraction Cells legend always goes
# FRACTION_LEGEND_GAP points below the Signatures legend
RIGHT_LEGEND_GAP = 6
FRACTION_LEGEND_GAP = 2
LEGEND_KWS = dict(frameon=False, borderaxespad=0, borderpad=0, alignment='left',
                  handlelength=1.5, handleheight=0.6, handletextpad=0.8, labelspacing=0.45)

MARGIN_IN = 0.5


def load_tree(patient_id):
    project_dir = _common.project_dir()
    patient_data = mmdlp.dataload.load_patient_data(project_dir, str(_common.REPO_DIR) + '/', patient_id)
    return mmdlp.sigtreeplot.preprocess_tree_data(patient_data)


def legend_anchor(ax, at_pt):
    """bbox_to_anchor, in axes coordinates, for a point given in points from the top left."""
    w_pt, h_pt = (ax.get_position().size * ax.figure.get_size_inches()) * 72
    return (at_pt[0] / w_pt, 1 - at_pt[1] / h_pt)


def legend_fractions(leaf_fractions):
    """Up to three legend values, the largest steps not above the largest clone."""
    steps = [f for f in LEGEND_FRACTION_STEPS if f <= max(leaf_fractions)] or LEGEND_FRACTION_STEPS[:1]
    return steps[-3:]


def plot_tree(patient_id, output, legend='right', pt_per_clone=PT_PER_CLONE, pt_per_snv=PT_PER_SNV,
              font_size=FONT_SIZE, leaf_font_size=None, leaf_radius_pt=None, bar_width_pt=None,
              branch_color=None, line_scale=LINE_SCALE, leaf_style='filled', axis_height_pt=None,
              snv_tick_step=500, font=None, ylabel='#SNVs'):
    tree, clone_sizes, sig_matrix = load_tree(patient_id)
    hue_order, palette = mmdlp.sigtreeplot.sig_order, mmdlp.sigtreeplot.sig_color
    if branch_color:
        # One category that covers the whole of every branch
        hue_order, palette = ['SNVs'], {'SNVs': branch_color}
        sig_matrix = pd.DataFrame(1, index=sig_matrix.index, columns=hue_order)
    if leaf_style == 'outline':
        leaf_kws = dict(facecolor='none', edgecolor='black', linewidth=1 * line_scale)
    else:
        leaf_kws = dict(facecolor=_common.clone_colors(patient_id, prefix='clone_'), edgecolor='none', linewidth=0)
    leaves = [leaf.name for leaf in tree.get_terminals()]
    total = sum(clone_sizes[name] for name in leaves)
    fractions = legend_fractions([clone_sizes[name] / total for name in leaves])

    n_leaves = tree.count_terminals()
    ylim = max(tree.depths().values()) * 1.2
    ax_w = n_leaves * pt_per_clone / 72
    ax_h = (axis_height_pt or ylim * pt_per_snv) / 72
    scale_cell_fraction = leaf_radius_pt / (ax_h * 72) if leaf_radius_pt else SCALE_CELL_FRACTION

    rc = {
        'font.size': font_size, 'axes.labelsize': font_size, 'ytick.labelsize': font_size,
        'legend.fontsize': font_size, 'legend.title_fontsize': font_size,
        'axes.linewidth': 0.8 * line_scale, 'ytick.major.width': 0.8 * line_scale,
        'ytick.major.size': 2 * line_scale / LINE_SCALE,
    }
    if font:
        rc['font.family'] = font
    with plt.rc_context(rc):
        # 300 dpi for layout: the installed Helvetica fails to render below
        # about 8 px, i.e. under 6 pt at the default 100 dpi
        fig = plt.figure(figsize=(ax_w + 2 * MARGIN_IN, ax_h + 2 * MARGIN_IN), dpi=300)
        ax = fig.add_axes([MARGIN_IN / fig.get_figwidth(), MARGIN_IN / fig.get_figheight(),
                           ax_w / fig.get_figwidth(), ax_h / fig.get_figheight()])

        mmdlp.sigtreeplot.plot_clone_tree(
            tree, clone_sizes, sig_matrix,
            hue_order=hue_order,
            palette=palette,
            ax=ax,
            scale_cell_fraction=scale_cell_fraction,
            leaf_kws=dict(
                **leaf_kws, stem_linewidth=0.5 * line_scale, fontsize=leaf_font_size or font_size),
            link_linewidth=1 * line_scale,
            bar_width=bar_width_pt / pt_per_clone if bar_width_pt else 0.5,
        )
        ax.set_xlim(-0.5, n_leaves - 0.5)
        ax.set_yticks(range(0, int(ylim) + 1, snv_tick_step))
        ax.set_ylabel(ylabel)

        if legend == 'none':
            _common.savefig(fig, output, bbox_inches='tight')
            return
        signature_at = (ax_w * 72 + RIGHT_LEGEND_GAP, 0) if legend == 'right' else tuple(legend)

        if branch_color:
            fraction_at = signature_at
        else:
            # Only the signatures this tree has, as in the panel
            present = [sig for sig in mmdlp.sigtreeplot.sig_order
                       if sig in sig_matrix.columns and (sig_matrix[sig] > 0).any()]
            signatures = [mpatches.Patch(facecolor=mmdlp.sigtreeplot.sig_color[sig], linewidth=0, label=sig)
                          for sig in present]
            legend = ax.legend(
                handles=signatures, title='Signatures', loc='upper left',
                bbox_to_anchor=legend_anchor(ax, signature_at), **LEGEND_KWS)
            legend.get_title().set_fontweight('bold')
            ax.add_artist(legend)

            # Top of the Fraction Cells legend: just below the Signatures legend
            fig.canvas.draw()
            sig_bottom_pt = (ax.get_window_extent().y1 - legend.get_window_extent().y0) * 72 / fig.dpi
            fraction_at = (signature_at[0], sig_bottom_pt + FRACTION_LEGEND_GAP)

        # Grey filled circles with the leaves' size rule: radius is
        # fraction * scale_cell_fraction of the axes height
        ax_h_pt = ax_h * 72
        fractions = [
            mlines.Line2D([], [], linestyle='none', marker='o',
                          markersize=2 * f * scale_cell_fraction * ax_h_pt,
                          markerfacecolor='0.47' if branch_color else LEGEND_GREY, markeredgewidth=0, label=str(f))
            for f in fractions]
        if branch_color:
            # As in Fig 1A: plain title on two lines, with room for the larger circles
            title, weight = 'Fraction\ncells', 'normal'
            legend_kws = {**LEGEND_KWS, 'alignment': 'center', 'labelspacing': 0.9}
        else:
            title, weight, legend_kws = 'Fraction Cells', 'bold', LEGEND_KWS
        legend = ax.legend(
            handles=fractions, title=title, loc='upper left',
            bbox_to_anchor=legend_anchor(ax, fraction_at), **legend_kws)
        legend.get_title().set_fontweight(weight)
        legend.get_title().set_multialignment('center')

    _common.savefig(fig, output, bbox_inches='tight')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--patient', action='append', default=None,
                        help='only draw entries for this patient (repeatable)')
    args = _common.setup(parser=parser)

    entries = yaml.safe_load(MANIFEST.read_text())['trees']
    if args.patient:
        entries = [e for e in entries if e['patient_id'] in args.patient]
        if not entries:
            sys.exit(f'no manifest entries for {args.patient}')

    for entry in entries:
        options = {k: v for k, v in entry.items() if k not in ('patient_id', 'output')}
        plot_tree(entry['patient_id'], entry['output'], **options)


if __name__ == '__main__':
    main()
