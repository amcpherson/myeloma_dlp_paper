import os
import matplotlib.pyplot as plt
import anndata
import matplotlib.patches as patches
import matplotlib.cm as cm
import matplotlib.collections as mc
import seaborn as sns
import anndata as ad

import scgenome
from scgenome.plotting.cn import genome_axis_plot, setup_genome_xaxis_ticks, setup_genome_xaxis_lims
from scgenome.plotting.cn_colors import color_reference

import mmdlp.plots


def get_color_from_colormap(value, min_value, max_value, colormap_name):
    # Normalize the value to the range [0, 1]
    normalized_value = (value - min_value) / (max_value - min_value)
    
    # Get the colormap
    colormap = cm.get_cmap(colormap_name)
    
    # Get the color for the normalized value
    color = colormap(normalized_value)
    
    return color


def plot_filled_genome_profile(
        data,
        obs_id=None,
        ax=None,
        y='state',
        invert=False,
        chromosome=None,
        color=None,
        rect_kws=None,
        rasterized=False,
    ):
    """
    Plot filled genome profile on a genome axis.

    Parameters
    ----------
    data : pandas.DataFrame or anndata.AnnData
        The data containing copy number information.
    obs_id : str, optional
        The observation ID to extract data from an AnnData object (required if data is AnnData).
    ax : matplotlib.axes.Axes, optional
        The axes to plot on. If not provided, the current axes will be used.
    y : str, optional
        The column name in the data to use as the y-coordinate (height) of the rectangles. Default is 'state'.
    invert : bool, optional
        If True, plot rectangles below the x-axis (negative direction). Default is False.
    chromosome : str, optional
        The chromosome to plot. If not provided, all chromosomes will be plotted.
    color : color, optional
        Color value for all rectangles.
    rect_kws : dict, optional
        Additional keyword arguments for patches.Rectangle.
    rasterized : bool, optional
        If True, rasterize the rectangle collection for better performance with large datasets. Default is False

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes object containing the plotted copy number rectangles.
    """

    if ax is None:
        ax = plt.gca()

    if rect_kws is None:
        rect_kws = dict()

    rect_kws.setdefault('linewidth', 0.)

    # Check data is an adata
    if isinstance(data, anndata.AnnData):
        assert obs_id is not None

        data = scgenome.tl.get_obs_data(
            data,
            obs_id,
            layer_names=[y],
        )

    if chromosome is not None:
        data = data[data['chr'] == chromosome]

    data['color'] = color

    def plot_rect(data, ax=None):
        rectangles = []
        for idx, row in data.iterrows():
            if invert:
                lower_left = (row['start'], -row[y])
                width = row['end'] - row['start']
                height=row[y]

            else:
                lower_left = (row['start'], 0)
                width = row['end'] - row['start']
                height=row[y]

            # Create a rectangle patch
            rect = patches.Rectangle(
                lower_left,
                width=width,
                height=height,
                facecolor=row['color'],
                **rect_kws)
            rectangles.append(rect)

        # Create a patch collection with the rectangles and add it to the Axes
        pc = mc.PatchCollection(rectangles, match_original=True, zorder=2, rasterized=rasterized)
        ax.add_collection(pc)

    genome_axis_plot(
        data,
        plot_rect,
        ('start', 'end'),
        ax=ax,
    )

    if invert:
        ax.set_ylim((-data[y].max(), data[y].min()))
    else:
        ax.set_ylim((data[y].min(), data[y].max()))
    setup_genome_xaxis_ticks(ax, chromosome=chromosome)
    setup_genome_xaxis_lims(ax, chromosome=chromosome)

    ax.spines[['right', 'top']].set_visible(False)

    return ax


def plot_tcn_profile(adata, cell_id, ax=None, chromosome=None, start=None, end=None, tick_args={}, **kwargs):
    if ax is None:
        ax = plt.gca()

    plot_data = scgenome.tl.get_obs_data(
        adata,
        cell_id,
        layer_names=['copy', 'state']
    )

    genome_axis_plot(
        plot_data,
        sns.scatterplot,
        ('start',),
        x='start',
        y='copy',
        hue='state',
        palette=color_reference,
        ax=ax,
        linewidth=0,
        **kwargs)

    setup_genome_xaxis_ticks(ax, chromosome=chromosome, start=start, end=end, **tick_args)

    setup_genome_xaxis_lims(ax, chromosome=chromosome, start=start, end=end)

    plt.ylabel('Copy')

    sns.move_legend(
        ax, 'upper left', prop={'size': 8}, markerscale=2, bbox_to_anchor=(1, 1),
        labelspacing=0.4, handletextpad=0, columnspacing=0.5,
        ncol=1, title='CN state', title_fontsize=10, frameon=False)

    ax.spines[['right', 'top']].set_visible(False)

    if chromosome is not None:
        ax.set_xlabel(f'Chr. {chromosome}')

    else:
        ax.set_xlabel('Chromosome')


def plot_ascn_profile(adata, cell_id, ax=None, chromosome=None, start=None, end=None, tick_args={}, **kwargs):

    ascn_state_colors = {
        'A-Gained': '#95c773',
        'A-Hom': '#579541',
        'B-Gained': '#7a55a3',
        'B-Hom': '#482870',
        'Balanced': '#d5d6d4',
    }

    plot_data = scgenome.tl.get_obs_data(
        adata,
        cell_id,
        layer_names=['copy', 'BAF', 'state', 'A', 'B']
    )

    plot_data['ascn_state'] = 'Balanced'
    plot_data.loc[plot_data['A'] > plot_data['B'], 'ascn_state'] = 'A-Gained'
    plot_data.loc[plot_data['B'] > plot_data['A'], 'ascn_state'] = 'B-Gained'
    plot_data.loc[plot_data['B'] == 0, 'ascn_state'] = 'A-Hom'
    plot_data.loc[plot_data['A'] == 0, 'ascn_state'] = 'B-Hom'

    genome_axis_plot(
        plot_data,
        sns.scatterplot,
        ('start',),
        x='start',
        y='BAF',
        hue='ascn_state',
        hue_order=['Balanced', 'A-Gained', 'B-Gained', 'A-Hom', 'B-Hom'],
        palette=ascn_state_colors,
        ax=ax,
        linewidth=0,
        **kwargs)

    setup_genome_xaxis_ticks(ax, chromosome=chromosome, start=start, end=end, **tick_args)

    setup_genome_xaxis_lims(ax, chromosome=chromosome, start=start, end=end)

    plt.ylabel('BAF')

    sns.move_legend(
        ax, 'upper left', prop={'size': 8}, markerscale=2, bbox_to_anchor=(1, 1),
        labelspacing=0.4, handletextpad=0, columnspacing=0.5,
        ncol=1, title='AS CN state', title_fontsize=10, frameon=False)

    ax.spines[['right', 'top']].set_visible(False)

    if chromosome is not None:
        ax.set_xlabel(f'Chr. {chromosome}')

    else:
        ax.set_xlabel('Chromosome')


def setup_chromosome_facets(chromosomes, nrows=1, **kwargs):

    column_widths = scgenome.refgenome.info.chromosome_info.set_index('chr')['chromosome_length'].loc[chromosomes].values
    
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=len(chromosomes),
        width_ratios=column_widths,
        sharex='col',
        **kwargs)

    for row_idx in range(nrows):
        for col_idx in range(len(chromosomes)):
            ax = axes[row_idx, col_idx]
            if col_idx > 0:
                ax.yaxis.set_visible(False)
                ax.spines['left'].set_visible(False)
            
    plt.subplots_adjust(wspace=0.1, hspace=0.1)

    return fig, axes


def plot_chromosome_facets(axes, row_idx, chromosomes, plot_function, *args, **kwargs):
    for col_idx, chromosome in enumerate(chromosomes):
        ax = axes[row_idx, col_idx]
        plot_function(*args, ax=ax, chromosome=chromosome, **kwargs)
        if (col_idx != len(chromosomes) - 1):
            if ax.get_legend():
                ax.get_legend().remove()


def plot_isloh_shaded(adata, obs_id, ax, chromosome=None):
    plot_data = scgenome.tl.get_obs_data(
        adata,
        obs_id,
        layer_names=['A', 'B']
    )

    plot_data['is_loh'] = (plot_data['A'] == 0) | (plot_data['B'] == 0)
    
    plot_data = plot_data[plot_data['chr'] == chromosome]

    def shade_loh_regions(data, ax=None):
        if ax is None:
            ax = plt.gca()
        for start, end in data.query('is_loh')[['start', 'end']].values:
            ax.fill_between([start, end], -0.05, 1, color='0.95')

    genome_axis_plot(
        plot_data,
        shade_loh_regions,
        ('start', 'end'),
        ax=ax)


def plot_cell(patient_id, cell_id):
    project_dir = os.environ['MMDLP_PROJECT_DIR']

    signals_filename = f'{project_dir}/data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5'

    adata = ad.read_h5ad(signals_filename)

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(6, 3), dpi=300, sharex=True)
    scgenome.pl.plot_tcn_profile(adata, cell_id, ax=axes[0], squashy=True)
    scgenome.pl.plot_ascn_profile(adata, cell_id, ax=axes[1])
    fig.suptitle(cell_id)

    return fig, axes

