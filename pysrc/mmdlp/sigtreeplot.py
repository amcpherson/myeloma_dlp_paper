"""
Signature Tree Plotting Module

Visualizes phylogenetic clone trees with mutational signature annotations.
Branches are drawn as stacked bars showing signature proportions, and terminal
nodes have circles sized by cell fraction.
"""

import copy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

from mmdlp.clonetreeplot import assign_plot_locations


# Mapping of signature categories to display colors
sig_color = {
    'Aging': "#88A0DC",
    'ROS': "#7C4B73",
    'SBS8': "#381A61",
    'GC': "#ED968C",
    'APOBEC': "#F9D14A",
    'Melphalan': "#3B3A3E",
    'Platinum': "#898E9F",
}

# Mapping from COSMIC SBS signature IDs to human-readable category names
sig2name = {
    'SBS1': 'Aging',
    'SBS2': 'APOBEC',
    'SBS5': 'Aging',
    'SBS8': 'SBS8',
    'SBS9': 'GC',
    'SBS13': 'APOBEC',
    'SBS18': 'ROS',
    'SBS-MM1': 'Melphalan',
    'SBS31': 'Platinum',
    'SBS35': 'Platinum'
}

# Display order for signatures in plots and legends
sig_order = [
    'Aging',
    'SBS8',
    'APOBEC',
    'ROS',
    'GC',
    'Melphalan',
    'Platinum',
]


def draw_branch_links(ax, clade, bar_width=0.5, linewidth=1):
    """Draw horizontal connector lines between child branches of a clade."""
    if clade.is_terminal():
        return
    child_pos = [child.branch_pos for child in clade.clades]
    if len(child_pos) < 2:
        return
    # Horizontal line spanning from leftmost to rightmost child
    ax.plot(
        [min(child_pos)-bar_width/2., max(child_pos)+bar_width/2.],
        [clade.branch_start + clade.branch_length, clade.branch_start + clade.branch_length],
        color='0.5', ls='-', linewidth=linewidth)


def draw_branch_bars(ax, clade, data, hue_order, palette, bar_width=0.5):
    """Draw stacked signature bars along a branch of the phylogenetic tree."""
    bars = []

    # Build stacked bar segments from bottom to top
    start = clade.branch_start
    for category in hue_order:
        value = data.get(category, 0)
        length = value * clade.branch_length
        bars.append({'start': start, 'length': length, 'color': palette[category]})
        start += length

    for bar in bars:
        rect = mpatches.Rectangle(
            (clade.branch_pos-bar_width/2., bar['start']), bar_width, bar['length'],
            linewidth=0, edgecolor='none', facecolor=bar['color'])
        ax.add_patch(rect)


def add_stem_and_screen_circle(
    ax,
    x0, y0,                   # data coords: start of stem
    label,                    # text label to add below circle
    stem_len_axes=0.01,       # stem length in Axes coords (fraction of axes height)
    radius_axes=0.05,         # circle radius in Axes coords (fraction of axes height)
    stem_kwargs=None,         # kwargs for Line2D
    circle_kwargs=None,       # kwargs for Ellipse
    fontsize=8,               # label font size
):
    """
    Draw a stem from a data point and a visually circular marker at its tip.

    Circle size is defined in Axes coordinates so it stays screen-consistent
    even when x/y data scales differ. A text label is placed below the circle.
    """
    stem_kwargs = {} if stem_kwargs is None else dict(stem_kwargs)
    circle_kwargs = {} if circle_kwargs is None else dict(circle_kwargs)

    # Ensure renderer is ready for accurate axes pixel size
    ax.figure.canvas.draw()
    bbox = ax.get_window_extent()
    w_px, h_px = bbox.width, bbox.height

    # Convert anchor point from data -> axes coords
    xA0, yA0 = ax.transAxes.inverted().transform(ax.transData.transform((x0, y0)))

    # Stem end (tip) in Axes coords
    xA1 = xA0
    yA1 = yA0 - stem_len_axes

    # Stem line drawn in Axes coords
    stem = mlines.Line2D(
        [xA0, xA1], [yA0, yA1],
        transform=ax.transAxes,
        **stem_kwargs
    )
    ax.add_line(stem)

    # Make a visually circular ellipse in Axes coords.
    # Width adjusted for pixel aspect ratio so it renders as a circle.
    height = 2 * radius_axes
    width = height * (h_px / w_px)

    # Position circle so its topmost point touches the stem tip
    cx = xA1
    cy = yA1 - radius_axes

    circ = mpatches.Ellipse(
        (cx, cy),
        width=width,
        height=height,
        transform=ax.transAxes,
        **circle_kwargs
    )
    ax.add_patch(circ)

    # Add text label below circle
    text_distance_axes = 0.01
    cx = xA1
    cy = yA1 - height - text_distance_axes

    ax.text(
        x=cx, y=cy,
        s=label,
        fontsize=fontsize,
        color="black",
        ha="center",
        va="top",
        transform=ax.transAxes)

    return stem, circ


def draw_clone_size(ax, clade, scale_cell_fraction=1, facecolor='none', edgecolor='black',
                    linewidth=1, stem_linewidth=0.5, fontsize=8):
    """Draw a circle indicator at terminal nodes representing clone cell fraction.

    The circle's radius is ``cell_fraction * scale_cell_fraction`` of the axes
    height. ``facecolor`` is a colour, or a dict from clade name to colour.
    """
    if clade.is_terminal():
        branch_end = clade.branch_start + clade.branch_length
        value = clade.cell_fraction * scale_cell_fraction
        add_stem_and_screen_circle(
            ax,
            clade.branch_pos,
            branch_end,
            clade.name.replace('clone_', ''),
            radius_axes=value,
            stem_kwargs=dict(
                color='black',
                linewidth=stem_linewidth),
            circle_kwargs=dict(
                edgecolor=edgecolor,
                facecolor=facecolor[clade.name] if isinstance(facecolor, dict) else facecolor,
                linewidth=linewidth),
            fontsize=fontsize)


def plot_clone_tree(tree, leaf_size, branch_data, hue_order, palette, ax=None, scale_cell_fraction=1,
                    leaf_kws=None, link_linewidth=1, bar_width=0.5):
    """
    Plot a phylogenetic clone tree with mutational signature annotations.

    Parameters
    ----------
    tree : Bio.Phylo tree
        Phylogenetic tree object (will be shallow-copied, not modified).
    leaf_size : dict
        Mapping from leaf/clone name to cell count.
    branch_data : pd.DataFrame
        DataFrame indexed by clade name with signature proportions as columns.
    hue_order : list of str
        Order of signature categories for stacking.
    palette : dict
        Mapping from signature category to color.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure.
    scale_cell_fraction : float
        Scaling factor for terminal node circle sizes.
    leaf_kws : dict, optional
        Styling for the leaf circles, passed to draw_clone_size (facecolor,
        edgecolor, linewidth, stem_linewidth, fontsize).
    link_linewidth : float
        Line width of the horizontal links between sibling branches.
    bar_width : float
        Width of the branches, as a fraction of the space between leaves.

    Returns
    -------
    matplotlib.axes.Axes
    """
    tree = copy.copy(tree)

    # Calculate cell fractions for terminal nodes
    total_cell_count = sum([leaf_size[leaf.name] for leaf in tree.get_terminals()])
    for leaf in tree.get_terminals():
        leaf.cell_count = leaf_size[leaf.name]
        leaf.cell_fraction = leaf_size[leaf.name] / total_cell_count

    assign_plot_locations(tree)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4), dpi=150)

    for clade in tree.find_clades():
        draw_branch_bars(ax, clade, branch_data.loc[clade.name], hue_order, palette, bar_width=bar_width)
        draw_branch_links(ax, clade, bar_width=bar_width, linewidth=link_linewidth)

    ax.set_xticks([])
    ax.set_xlim((-0.5, tree.count_terminals() - 0.5))
    ax.set_ylim((0, max(tree.depths().values()) * 1.2))  # Extra space for circles/labels
    ax.grid(False)
    ax.invert_yaxis()  # Root at top
    ax.spines[['top', 'right', 'bottom']].set_visible(False)

    # Draw clone size circles after axes are configured (needs correct transform)
    for clade in tree.find_clades():
        draw_clone_size(ax, clade, scale_cell_fraction=scale_cell_fraction, **(leaf_kws or {}))

    return ax


def preprocess_tree_data(patient_data, reclustering_method='pyro', method='phertilizer'):
    """
    Extract and preprocess tree, clone sizes, and signature data for plotting.

    Parameters
    ----------
    patient_data : dict
        Dictionary containing adata, tree, pseudobulk, and mmsig data.
    reclustering_method : str
        Method used for reclustering (e.g., 'pyro').
    method : str
        Clustering method: 'phertilizer' or 'sbmclone'.

    Returns
    -------
    tree : Bio.Phylo tree
        Deep copy of the phylogenetic tree.
    clone_sizes : dict
        Mapping from 'clone_{id}' to cell count.
    sig_matrix : pd.DataFrame
        DataFrame indexed by branch name with aggregated signature proportions.
    """
    if method == 'phertilizer':
        # Use reassigned clusters if available, otherwise original clusters
        if 'reassigned' in patient_data['adata'].obs.columns:
            clone_sizes = patient_data['adata'].obs['reassigned'].astype(str).value_counts()
        else:
            clone_sizes = patient_data['adata'].obs['phertilizer_cluster'].astype(str).value_counts()
        tree = copy.deepcopy(patient_data[f'{reclustering_method}_reclustered_reassigned_tree'])
        pseudobulk = patient_data[f'{reclustering_method}_reclustered_reassigned_pseudobulk']
        sigdf = patient_data[f'{reclustering_method}_reclustered_reassigned_mmsig']
    elif method == 'sbmclone':
        clone_sizes = patient_data['adata'].obs['sbmclone_cluster_id'].astype(str).value_counts()
        tree = copy.deepcopy(patient_data[f'{reclustering_method}_reclustered_sbmclone_tree'])
        pseudobulk = patient_data[f'{reclustering_method}_reclustered_sbmclone_pseudobulk']
        sigdf = patient_data[f'{reclustering_method}_reclustered_sbmclone_mmsig']
    else:
        raise ValueError(f'Unrecognized method: {method} (expected "phertilizer" or "sbmclone")')
    
    sig_matrix = sigdf.pivot(index='sample', columns='signature', values='estimate')

    # Build mapping from pyro archetype IDs to branch names
    branch_archetype_map = pseudobulk.var.groupby(['pyro_branch', 'pyro_archetype'], observed=True).size().rename('count').reset_index()
    assert not branch_archetype_map['pyro_branch'].duplicated().any()
    assert not branch_archetype_map['pyro_archetype'].duplicated().any()
    branch_archetype_map = branch_archetype_map.set_index('pyro_archetype')['pyro_branch'].to_dict()

    # Sample names are formatted as "prefix__archetype_id", extract archetype and map to branch
    sig_matrix.index = sig_matrix.reset_index()['sample'].str.split('__', expand=True)[1].astype(int).map(branch_archetype_map)

    # Ensure all branches have entries, fill missing with zeros
    branches = [a.name for a in tree.find_clades()]
    sig_matrix = sig_matrix.reindex(branches, fill_value=0)

    # Aggregate COSMIC signatures into named categories (e.g., SBS1+SBS5 -> Aging)
    sig_matrix.columns = sig_matrix.columns.map(sig2name)
    sig_matrix = sig_matrix.T.groupby(level=0).sum().T

    clone_sizes = {f'clone_{i}': size for i, size in clone_sizes.items()}

    return tree, clone_sizes, sig_matrix


def plot_signature_legend(ax, loc='upper left', bbox_to_anchor=(1, 1)):
    """Add a legend for mutational signature colors to the plot."""
    legend_elements = [mpatches.Patch(facecolor=sig_color[sig], linewidth=0, label=sig) for sig in sig_order]

    legend = ax.legend(
        handles=legend_elements,
        frameon=False,
        fontsize=7,
        title="Signature",
        title_fontsize=7,
        loc=loc,
        bbox_to_anchor=bbox_to_anchor,
        ncols=1,
    )
    legend.get_title().set_fontweight('bold')

    return legend


def plot_leaf_legend(ax, loc='upper left', bbox_to_anchor=(1, 1)):
    """
    Add a legend showing cell fraction circle sizes to the plot.

    Shows three example circles corresponding to fractions 0.2, 0.4, 0.6.
    """
    sizes = [0.2, 0.4, 0.6]
    scale = 300  # Scale factor to match actual plot circle sizes
    size_pts = [s * scale for s in sizes]

    handles = [
        plt.scatter([], [], s=size, edgecolors='k', facecolors='none', label=str(frac), zorder=10)
        for size, frac in zip(size_pts, sizes)
    ]

    legend = ax.legend(
        handles,
        [str(s) for s in sizes],
        title='Fraction Cells',
        scatterpoints=1,
        frameon=False,
        labelspacing=1.1,
        loc=loc,
        bbox_to_anchor=bbox_to_anchor,
        fontsize=7,
        title_fontsize=7,
        borderpad=0.7,
        handletextpad=1,
        columnspacing=1,
        ncols=1,
    )
    legend.get_title().set_fontweight('bold')

    return legend
