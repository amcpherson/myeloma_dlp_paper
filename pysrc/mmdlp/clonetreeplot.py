import copy
import itertools

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd


# assign_plot_locations, draw_branch_links and draw_leaf_tri_size: copied from spectrumanalysis 47efc28,
# pysrc/spectrumanalysis/clonetreeplot.py.

def assign_plot_locations(tree):
    """
    Assign plotting locations to clades
    
    Parameters:
    - tree: A Bio.Phylo tree object
    
    Returns:
    - tree: A Bio.Phylo tree object with assigned values
    """

    def assign_branch_pos(clade, counter):
        """
        Recursive function to traverse the tree and assign values.
        """
        # Base case: if this is a leaf, assign the next value and return it
        if clade.is_terminal():
            clade.branch_pos = next(counter)
            return clade.branch_pos
        
        # Recursive case: assign the average of the child values
        child_values = [assign_branch_pos(child, counter) for child in clade]
        average_value = float(sum(child_values)) / float(len(child_values))
        clade.branch_pos = average_value
        return average_value
    
    assign_branch_pos(tree.clade, itertools.count())

    def assign_branch_start(clade, branch_start):
        """
        Recursive function to traverse the tree and assign values.
        """
        clade.branch_start = branch_start
        for child in clade:
            assign_branch_start(child, branch_start + clade.branch_length)
    
    assign_branch_start(tree.clade, 0)

    return tree


def draw_branch_links(ax, clade, bar_height=0.25):
    if clade.is_terminal():
        return
    child_pos = [child.branch_pos for child in clade.clades]
    if len(child_pos) < 2:
        return
    ax.plot(
        [clade.branch_start + clade.branch_length, clade.branch_start + clade.branch_length],
        [min(child_pos)-bar_height/2., max(child_pos)+bar_height/2.], color='0.5', ls='-', linewidth=1)


def draw_leaf_tri_size(ax, clade, scale_cell_fraction=100):
    if clade.is_terminal():
        branch_end = clade.branch_start+clade.branch_length
        ax.scatter([branch_end], [clade.branch_pos], marker=4, c='k', s=clade.cell_fraction * scale_cell_fraction, linewidth=0)


def draw_branch_apobec_fraction(ax, clade, apobec_fraction, bar_height=0.25):
    bars = []
    start = clade.branch_start
    length = clade.branch_length * (1. - apobec_fraction.get(clade.name, 0))
    bars.append({'start': start, 'length': length, 'color': '0.75'})

    start += length
    length = clade.branch_length * apobec_fraction.get(clade.name, 0)
    bars.append({'start': start, 'length': length, 'color': 'r'})

    for bar in bars:
        rect = patches.Rectangle(
            (bar['start'], clade.branch_pos-bar_height/2.), bar['length'], bar_height, 
            linewidth=0, edgecolor='none', facecolor=bar['color'])
        ax.add_patch(rect)


def plot_clone_tree(tree, branch_lengths, cell_counts, apobec_fraction, ax=None, scale_cell_fraction=100):
    tree = copy.copy(tree)

    for clade in tree.find_clades():
        clade.branch_length = branch_lengths[clade.name]

    total_cell_count = sum([cell_counts[leaf.cluster_id] for leaf in tree.get_terminals()])
    for leaf in tree.get_terminals():
        leaf.cell_count = cell_counts[leaf.cluster_id]
        leaf.cell_fraction = cell_counts[leaf.cluster_id] / total_cell_count

    assign_plot_locations(tree)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4), dpi=150)

    for clade in tree.find_clades():
        draw_branch_apobec_fraction(ax, clade, apobec_fraction)
        draw_branch_links(ax, clade)
        draw_leaf_tri_size(ax, clade, scale_cell_fraction=scale_cell_fraction)

    yticks = list(zip(*[(clade.branch_pos, f'{clade.cluster_id}, n={clade.cell_count}') for clade in tree.get_terminals()]))
    ax.set_yticks(*yticks)
    ax.yaxis.tick_right()
    ax.yaxis.tick_right()
    ax.yaxis.set_ticks_position('right')
    ax.set_ylim((-0.5, tree.count_terminals() - 0.5))

    return ax


def plot_clone_tree_apobec(tree, sbmclone_adata, clade_assignments, apobec_counts, dpi=None):
    cell_counts = sbmclone_adata.obs.groupby('sbmclone_cluster_id').size()
    snv_counts = sbmclone_adata.var.groupby('block_assignment').size()

    branch_lengths = pd.Series(0, [a.name for a in tree.find_clades()])
    apobec_branch_counts = pd.Series(0., [a.name for a in tree.find_clades()])

    for block, clade_name in clade_assignments.items():
        if clade_name == 'unassigned':
            continue
        branch_lengths[clade_name] += snv_counts[block]
        apobec_branch_counts[clade_name] += apobec_counts.get(block, 0)

    apobec_fraction = (apobec_branch_counts + 1) / (branch_lengths + 1)

    for leaf in tree.get_terminals():
        leaf.cluster_id = leaf.name.split('_')[1]

    fig, ax = plt.subplots(figsize=(8, 4), dpi=dpi)

    plot_clone_tree(tree, branch_lengths, cell_counts, apobec_fraction, ax=ax)
    ax.spines['left'].set_visible(False)
    ax.spines['top'].set_visible(False)

    return fig
