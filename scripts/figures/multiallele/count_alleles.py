#!/usr/bin/env python
"""Number of cells with each allele specific CN configuration of 1q (52914) and of 1q and 16q (80291).

Replaces the allele count part of notebooks/cn_events/multi_allele_events.md.
That notebook's 89016 clone heatmap is in cn_profiles/cn_heatmaps.py, and its
legends, exploratory tables and cell profiles are not panels.

Each bar is one configuration, drawn under the axis as one circle per copy of
allele A (green) and allele B (purple). A cell's CN of an arm is its mean
allele CN over the arm's bins, rounded.

80291 uses signals_80291_prev.h5, as the notebook does, with problem cells
removed; 52914 uses its reassigned adata with no cells removed.

Writes:
    figures/multiallele/count_1q_alleles_52914.svg          Fig 5
    figures/multiallele/count_1q_16q_alleles_80291.svg      Fig 5
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import warnings  # noqa: E402

import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, DrawingArea  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

COLOR_A = '#579441'  # green for allele A
COLOR_B = '#7b56a3'  # purple for allele B


def add_arm_allele_cn(adata, name, chromosome, arm=None):
    """Add obs columns name_a and name_b, the rounded mean A and B CN over a chromosome or arm."""
    bins = (adata.var['chr'] == chromosome)
    if arm is not None:
        bins &= (adata.var['arm'] == arm)
    adata.obs[f'{name}_a'] = adata[:, bins].to_df('A').mean(axis=1).round().astype(int)
    adata.obs[f'{name}_b'] = adata[:, bins].to_df('B').mean(axis=1).round().astype(int)


def plot_allele_counts(
        cell_cn, sections, fig_height, circle_diameter, circle_spacing, glyph_offset,
        bottom, row_gap=0, row_labels=None, legend_marker_kws=None):
    """Bar per allele CN configuration with a broken y axis, and circle glyphs as x labels.

    Parameters
    ----------
    cell_cn : DataFrame
        Per cell allele CN, with columns <section>_a and <section>_b
    sections : list of str
        Regions drawn top to bottom in each glyph, for example ['1q', '16q']
    fig_height : float
        Figure height in inches; the width is 0.3 inches per configuration
    circle_diameter, circle_spacing : int
        Circle size and spacing between circle centers, in points
    glyph_offset : float
        Gap between the axis and the top of the glyphs, in points
    bottom : float
        Figure bottom margin, as a fraction, left for the glyphs
    row_gap : float
        Gap between sections of a glyph, in points
    row_labels : list of str, optional
        Labels left of each section
    legend_marker_kws : dict, optional
        Extra marker properties for the legend handles
    """
    cols = [col for section in sections for col in (f'{section}_a', f'{section}_b')]

    # Count occurrences of each configuration
    config_counts = cell_cn.groupby(cols).size().reset_index(name='count')
    config_counts = config_counts.sort_values('count', ascending=False).reset_index(drop=True)

    # Break point for broken y-axis: the lower axis shows 0 to just above the
    # second-highest bar, the upper axis just below to above the top bar
    sorted_counts = config_counts['count'].sort_values(ascending=False)
    top_count = sorted_counts.iloc[0]
    second_count = sorted_counts.iloc[1]
    lower_ylim = (0, second_count * 1.3)
    upper_ylim = (top_count * 0.85, top_count * 1.1)

    fig, (ax_upper, ax_lower) = plt.subplots(
        nrows=2, ncols=1, sharex=True,
        figsize=(len(config_counts) * 0.3, fig_height),
        gridspec_kw={'height_ratios': [1, 3], 'hspace': 0.1}
    )

    x_positions = range(len(config_counts))

    for ax in (ax_upper, ax_lower):
        ax.bar(x_positions, config_counts['count'], color='grey', alpha=0.7, width=0.6)
        ax.set_xlim(-0.5, len(config_counts) - 0.5)

    ax_upper.set_ylim(*upper_ylim)
    ax_lower.set_ylim(*lower_ylim)

    # Hide spines between the two axes
    ax_upper.spines['bottom'].set_visible(False)
    ax_lower.spines['top'].set_visible(False)
    ax_upper.tick_params(bottom=False)
    ax_upper.set_xticks(x_positions)
    ax_upper.set_xticklabels([])
    ax_lower.set_xticks(x_positions)
    ax_lower.set_xticklabels([''] * len(config_counts))

    ax_upper.spines[['top', 'right']].set_visible(False)
    ax_lower.spines[['right']].set_visible(False)

    # Break marks, left side only
    d = 0.01
    kwargs = dict(transform=ax_upper.transAxes, color='k', clip_on=False, linewidth=0.8)
    ax_upper.plot((-d, +d), (-d, +d), **kwargs)
    kwargs.update(transform=ax_lower.transAxes)
    ax_lower.plot((-d, +d), (1 - d, 1 + d), **kwargs)

    ax_lower.set_ylabel('Num.\ncells', rotation=0, ha='right')

    # Each section is tall enough for its largest total CN
    section_heights = [
        int((config_counts[f'{section}_a'] + config_counts[f'{section}_b']).max()) * circle_spacing
        for section in sections]
    section_tops = [sum(section_heights[:k]) + k * row_gap for k in range(len(sections))]
    total_height = sum(section_heights) + (len(sections) - 1) * row_gap + 4

    for i, row in config_counts.iterrows():
        width = circle_diameter + 4
        da = DrawingArea(width, total_height, 0, 0)

        # Within each section, allele A circles then allele B, from the top
        for section, section_top in zip(sections, section_tops):
            y_offset = total_height - section_top - circle_diameter // 2 - 2
            for allele_col, color in ((f'{section}_a', COLOR_A), (f'{section}_b', COLOR_B)):
                for j in range(int(row[allele_col])):
                    c = Circle((width / 2, y_offset), circle_diameter / 2,
                               facecolor=color, linewidth=0.0)
                    da.add_artist(c)
                    y_offset -= circle_spacing

        ab = AnnotationBbox(da, (i, 0),
                            xybox=(0, -glyph_offset),
                            xycoords=('data', 'axes fraction'),
                            boxcoords="offset points",
                            box_alignment=(0.5, 1.0),
                            frameon=False,
                            pad=0)
        ax_lower.add_artist(ab)

    if row_labels is not None:
        for label, section_top, section_height in zip(row_labels, section_tops, section_heights):
            ax_lower.annotate(label, xy=(-0.5, 0), xytext=(-10, -glyph_offset - section_top - section_height / 2),
                              xycoords=('data', 'axes fraction'), textcoords='offset points',
                              ha='right', va='center')

    legend_marker_kws = legend_marker_kws or {}
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_A, markersize=10, markeredgewidth=0., label='Allele A', **legend_marker_kws),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_B, markersize=10, markeredgewidth=0., label='Allele B', **legend_marker_kws),
    ]
    ax_upper.legend(handles=legend_elements, loc='lower left', frameon=False, bbox_to_anchor=(1., -4.5))

    fig.subplots_adjust(bottom=bottom)

    return fig


def plot_52914(project_dir):
    patient_id = '52914'

    adata = ad.read_h5ad(f'{project_dir}/data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5')
    add_arm_allele_cn(adata, '1q', '1', 'q')

    fig = plot_allele_counts(
        adata.obs[['1q_a', '1q_b']], ['1q'],
        fig_height=2, circle_diameter=12, circle_spacing=14, glyph_offset=10, bottom=0.25,
        legend_marker_kws=dict(markeredgecolor='black'))

    _common.savefig(fig, f'figures/multiallele/count_1q_alleles_{patient_id}.svg')


def plot_80291(project_dir):
    patient_id = '80291'

    adata = ad.read_h5ad(f'{project_dir}/data/dlp/signals/signals_{patient_id}_prev.h5')

    problematic_cells = pd.read_csv(_common.repo_path('annotation/dlp/problem_cells.csv'))
    adata = adata[~adata.obs.index.isin(problematic_cells['cell_id'].values)].copy()

    add_arm_allele_cn(adata, '1q', '1', 'q')
    add_arm_allele_cn(adata, '16q', '16', 'q')

    fig = plot_allele_counts(
        adata.obs[['1q_a', '16q_a', '1q_b', '16q_b']], ['1q', '16q'],
        fig_height=2.5, circle_diameter=10, circle_spacing=12, glyph_offset=5, bottom=0.35,
        row_gap=8, row_labels=['1q', '16q'])

    _common.savefig(fig, f'figures/multiallele/count_1q_16q_alleles_{patient_id}.svg')


def main():
    _common.setup(__doc__.split('\n\n')[0])
    project_dir = _common.project_dir()
    plot_52914(project_dir)
    plot_80291(project_dir)


if __name__ == '__main__':
    main()
