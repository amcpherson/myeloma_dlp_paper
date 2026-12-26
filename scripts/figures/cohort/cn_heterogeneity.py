#!/usr/bin/env python
"""Per-patient CN heterogeneity overview for Figure 1B: FGA and hyperdiploid fraction.

The hyperdiploid fraction uses the same cell calls as Fig 1H and Supp Fig 4A.

Replaces the figure part of notebooks/cn_events/cn_heterogeneity.md. The
notebook's exploratory P01-066 heatmap is not saved to any panel and is left
out, and so is its mean fraction divergent row, which the panel does not show.

Writes:
    figures/overview/cn_heterogeneity_overview.svg
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402
import _hyperdiploid  # noqa: E402

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

SEX_COLORS = {
    'MALE': '#4F81BD',
    'FEMALE': '#C0504D',
}
STAGE_COLORS = {
    'NDMM': '#9BBB59',
    'RRMM': "#59B4BB",
    'SMM': '#8064A2',
    'MGUS': '#F79646',
}
TRANS_COLORS = {
    'None': "#d8d7d7",
    't(11;14)': '#1f77b4',
    't(4;14)': '#2ca02c',
    't(14;16)': '#d62728',
    't(8;14)': '#9467bd',
    't(14;20)': "#B34E00",
}


def load_overview(project_dir):
    cn_events_dir = f'{project_dir}/data/dlp/cn_events'

    plot_data = pd.read_csv(f'{cn_events_dir}/patient_overview.csv', index_col='isabl_patient_id')
    plot_data['canonical_translocation'] = plot_data['canonical_translocation'].fillna('None')

    # Hyperdiploid cells as for Fig 1H and Supp Fig 4A (_hyperdiploid.call_dlp_cells, without
    # problem and WGD cells): cells called hyperdiploid in a hyperdiploid clone, and cell
    # specific hyperdiploid cells. Noisy cells whose hyperdiploid gains are a small part of
    # genome wide changes are not counted.
    _, cells = _hyperdiploid.call_dlp_cells(project_dir)
    cells['is_counted'] = cells['is_hyperdiploid'] & (cells['in_hyperdiploid_clone'] | cells['is_cell_specific'])
    by_patient = cells.groupby('patient_id')['is_counted']
    plot_data['hyperdiploid_counts'] = by_patient.sum().reindex(plot_data.index, fill_value=0)
    plot_data['fraction_hyperdiploid'] = by_patient.mean().reindex(plot_data.index, fill_value=0)
    print(plot_data[['hyperdiploid_counts', 'fraction_hyperdiploid']].to_string())

    return plot_data


# Panel B of Figure 1, in inches: bar and track heights, gaps, plot width
PLOT_LEFT = 0.75
PLOT_WIDTH = 3.25
BAR_HEIGHT = 0.95
BAR_GAP = 0.17
TRACK_GAP = 0.03
TRACK_HEIGHT = 0.155
LABEL_SPACE = 0.55
LEGEND_HEIGHT = 0.55
FONT_SIZE = 7

# Legend entries filled column by column, so they read across in rows
LEGEND_ORDER = {
    'Sex': ['MALE', 'FEMALE'],
    'Stage': ['NDMM', 'RRMM', 'SMM', 'MGUS'],
    'Translocation': ['t(11;14)', 't(4;14)', 't(14;20)', 't(14;16)', 't(8;14)', 'None'],
}


def plot_overview(plot_data):
    """Median FGA and fraction hyperdiploid per patient, with sex, stage and
    translocation tracks and their legends in a row underneath, laid out as
    panel B of Figure 1."""
    n = len(plot_data.index)
    cat_vars = [
        ('sex', SEX_COLORS, 'Sex', 1),
        ('stage', STAGE_COLORS, 'Stage', 2),
        ('canonical_translocation', TRANS_COLORS, 'Translocation', 2),
    ]

    height = LEGEND_HEIGHT + LABEL_SPACE + 3 * TRACK_HEIGHT + TRACK_GAP + 2 * BAR_HEIGHT + BAR_GAP + 0.05
    width = PLOT_LEFT + PLOT_WIDTH + 0.1

    with plt.rc_context({'font.size': FONT_SIZE, 'axes.labelsize': FONT_SIZE, 'xtick.labelsize': FONT_SIZE,
                         'ytick.labelsize': FONT_SIZE, 'legend.fontsize': FONT_SIZE, 'legend.title_fontsize': FONT_SIZE}):
        fig = plt.figure(figsize=(width, height))

        def add_axes(bottom, h):
            return fig.add_axes([PLOT_LEFT / width, bottom / height, PLOT_WIDTH / width, h / height])

        tracks_bottom = LEGEND_HEIGHT + LABEL_SPACE
        hd_bottom = tracks_bottom + 3 * TRACK_HEIGHT + TRACK_GAP
        fga_bottom = hd_bottom + BAR_HEIGHT + BAR_GAP

        x = range(n)

        ax = add_axes(fga_bottom, BAR_HEIGHT)
        ax.bar(x, plot_data['median_fga'], color='gray', linewidth=0)
        ax.set_ylim((0, 1))
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel('Median FGA')

        ax = add_axes(hd_bottom, BAR_HEIGHT)
        bars = ax.bar(x, plot_data['fraction_hyperdiploid'], color='gray', linewidth=0)
        for bar, count, frac in zip(bars, plot_data['hyperdiploid_counts'], plot_data['fraction_hyperdiploid']):
            if pd.notnull(count) and frac < 0.25 and count > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), int(count),
                        ha='center', va='bottom', fontsize=6)
        ax.set_ylim((0, 1))
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel('Fraction\nHyperdiploid')

        bar_axes = fig.axes
        for ax in bar_axes:
            ax.set_xlim(-0.5, n - 0.5)
            ax.tick_params(axis='x', bottom=False, labelbottom=False)
            sns.despine(ax=ax)
        fig.align_ylabels(bar_axes)

        for i, (col, cmap, label, _) in enumerate(cat_vars):
            ax = add_axes(tracks_bottom + (2 - i) * TRACK_HEIGHT, TRACK_HEIGHT)
            for j, val in enumerate(plot_data[col]):
                ax.add_patch(mpatches.Rectangle((j - 0.45, 0.05), 0.9, 0.9, color=cmap[val], linewidth=0))
            ax.set_xlim(-0.5, n - 0.5)
            ax.set_ylim(0, 1)
            ax.set_yticks([0.5], [label])
            ax.tick_params(axis='y', left=False, pad=2)
            ax.spines[:].set_visible(False)
            if i < 2:
                ax.tick_params(axis='x', bottom=False, labelbottom=False)
            else:
                ax.set_xticks(x, plot_data.index, rotation=45, ha='right', rotation_mode='anchor')
                ax.tick_params(axis='x', length=0, pad=4)

        # Legends in a row under the patient labels
        # Left edge of each legend's swatches, inches from the y axis, as in the panel
        legend_x = {'Sex': -0.22, 'Stage': 0.62, 'Translocation': 2.03}
        for col, cmap, label, ncols in cat_vars:
            handles = [mpatches.Patch(color=cmap[k], label=k, linewidth=0) for k in LEGEND_ORDER[label]]
            legend = fig.legend(
                handles=handles, title=label, ncols=ncols,
                loc='upper left', bbox_to_anchor=((PLOT_LEFT + legend_x[label]) / width, LEGEND_HEIGHT / height),
                frameon=False, alignment='center', borderaxespad=0,
                handlelength=1.8, handleheight=0.9, handletextpad=0.5, columnspacing=0.8, labelspacing=0.25,
            )
            legend.get_title().set_fontweight('bold')

    _common.savefig(fig, 'figures/overview/cn_heterogeneity_overview.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])
    plot_overview(load_overview(_common.project_dir()))


if __name__ == '__main__':
    main()
