from typing import Any
import matplotlib.pyplot as plt
import pandas as pd
import Bio.Phylo
import scgenome
import numpy as np
import matplotlib.colors as mcolors
from sklearn.metrics import adjusted_rand_score
import matplotlib
from copy import deepcopy
import seaborn as sns
import plotly.graph_objects as go
import PIL
import io

import wgs_analysis.snvs.mutsig
import wgs_analysis.plots.snv

import mmdlp.sigtreeplot
from matplotlib.patches import Patch

def read_medicc2_tree(newick_filename):
    tree = Bio.Phylo.read(newick_filename, 'newick')
    tree.clade.name = '_root'
    
    tree = scgenome.tl.prune_leaves(tree, lambda a: a.name == 'diploid')
    
    return tree

## plotting code below
def rebalance_tree(tree, adata, field):
    tree = deepcopy(tree)
    to_visit = set([tree.root])
    while len(to_visit) > 0:
        c = to_visit.pop()
        if len(c.clades) > 1:
            # check proportion clone1 in each subtree
            weight_l = adata.obs.loc[[a.name for a in c.clades[0].get_terminals()], field].astype(int).mean()
            weight_r = adata.obs.loc[[a.name for a in c.clades[1].get_terminals()], field].astype(int).mean()
            n_l = len(c.clades[0].get_terminals())
            if n_l > 1 and weight_l > weight_r:
                c.clades = [c.clades[1], c.clades[0]]
            to_visit.add(c.clades[0])
            to_visit.add(c.clades[1])
        elif len(c.clades) == 1:
            to_visit.add(c.clades[0])
        else:
            assert len(c.clades) == 0
    return tree


def get_block_means(snv_adata, obs_field='sbmclone_cluster_id', var_field='sbmclone_cluster_id'):
    snv_adata.layers['is_present'] = (snv_adata.layers['alt'] > 0) * 1

    snv_adata.var[var_field] = snv_adata.var[var_field].astype(int)
    
    block_means = (snv_adata.to_df('is_present')
        .set_index(snv_adata.obs[obs_field], append=True)
        .groupby(level=1).mean().T
        .set_index(snv_adata.var[var_field], append=True)
        .groupby(level=1).mean().T)

    return block_means

def plot_sv_pseudobulks(cl_adata, svdf, patient_id, pane_dpi=150):
    chr_starts = scgenome.refgenome.info.chromosome_info[['chr', 'chromosome_start']].set_index('chr')
    sharing2color = {'universal':'k', 'shared':'darkgreen', 'clone-specific':'magenta',
                    'present':'k'}

    sharing = []
    clones = [i for i in range(50) if f'clone{i}_reads' in svdf.columns]
    n_clones = len(clones)
    
    for _, r in svdf.iterrows():
        n_clones_with_sv = len([i for i in clones if r[f'clone{i}_supporting_cells'] > 0])
        if n_clones > 1:
            if n_clones_with_sv == n_clones:
                sharing.append('universal')
            elif n_clones > 2 and n_clones_with_sv > 1:
                sharing.append('shared')
            else:
                sharing.append('clone-specific')
        else:
            if n_clones_with_sv > 0:
                sharing.append('present')
            else:
                sharing.append('absent')
    svdf['sharing'] = sharing
    
    
    fig = plt.figure(figsize=(8, 2.5 * n_clones), dpi=pane_dpi)
    
    for i, cl in enumerate(cl_adata.obs.index):
        plt.subplot(n_clones, 1, i + 1)
        scgenome.pl.plot_tcn_profile(cl_adata, obs_id=cl, value_layer_name='copy', state_layer_name='state')
    
        for _, r in svdf[svdf[f'clone{cl}_supporting_cells'] > 0].iterrows():
            x1 = r['position_1'] + chr_starts.loc[str(r['chromosome_1'])].values[0]
            x2 = r['position_2'] + chr_starts.loc[str(r['chromosome_2'])].values[0]
            
            start_bin = cl_adata.var[(cl_adata.var['chr'] == str(r['chromosome_1'])) & 
            (cl_adata.var['start'] <= r['position_1']) & 
            (cl_adata.var['end'] >= r['position_1'])]
            assert len(start_bin) == 1
            start_bin = start_bin.index[0]
            start_y = cl_adata[cl, start_bin].layers['copy'][0][0]
            
            end_bin = cl_adata.var[(cl_adata.var['chr'] == str(r['chromosome_2'])) & 
            (cl_adata.var['start'] <= r['position_2']) & 
            (cl_adata.var['end'] >= r['position_2'])]
            assert len(end_bin) == 1
            end_bin = end_bin.index[0]
    
            arc = matplotlib.patches.Arc(((x1+x2)/2, start_y), 
                                         width=np.abs(x2-x1), height=1, theta1=0, theta2=180,
                                       edgecolor=sharing2color[r['sharing']], linewidth=1)
            plt.gca().add_patch(arc)
        sns.move_legend(plt.gca(), bbox_to_anchor=(1,1), loc='upper left')
        plt.title(f'{patient_id} clone {cl} ({cl_adata.obs.loc[cl, "cluster_size"]} cells)')
    plt.tight_layout()
    return fig

def plot_candidate_move_distances(hmmcopy_adata, block_means, title, min_cn_improvement):
    rows = []
    for c, r in hmmcopy_adata.obs.iterrows():
        for cl in block_means.index:
            rows.append({'cell_id':c,
                         'phertilizer_cluster':r['phertilizer_cluster'],
                         'dest_cluster':cl,
                         'cna_delta':r[f'dist_cluster{cl}_cna_euclidean'] - r[f'dist_cluster{r["phertilizer_cluster"]}_cna_euclidean'],
                        'snv_delta':r[f'dist_cluster{cl}_cosine'] - r[f'dist_cluster{r["phertilizer_cluster"]}_cosine']})
    compdf = pd.DataFrame(rows)
    
    compdf['best'] = 'Neither'
    for c,r  in hmmcopy_adata.obs.iterrows():
        if r['snv_ideal_cluster'] == r['cna_ideal_cluster']:
            compdf.loc[(compdf['cell_id'] == c) & (compdf['dest_cluster'] == r['snv_ideal_cluster']), 'best'] = 'Both'
        else:
            compdf.loc[(compdf['cell_id'] == c) & (compdf['dest_cluster'] == r['snv_ideal_cluster']), 'best'] = 'SNV'
            compdf.loc[(compdf['cell_id'] == c) & (compdf['dest_cluster'] == r['cna_ideal_cluster']), 'best'] = 'CNA'
    compdf['best'] = compdf['best'].astype('category')
    
    my_cmap, _ = scgenome.pl.map_categorical_colors(
                       compdf['phertilizer_cluster'], cmap='tab10')
    
    
    g = sns.FacetGrid(compdf, row='phertilizer_cluster', col='dest_cluster', hue='phertilizer_cluster',
                     palette=my_cmap, height=1.5)
    # seems like FacetGrid.map is incompatible with "style" parameter
    #g.map(sns.scatterplot, "snv_delta", "cna_delta", style='best', markers=['.', '^', 's', 'X'])
    for i, row in enumerate(g.axes):
        for j, ax in enumerate(row):
            sns.scatterplot(data=compdf[(compdf['phertilizer_cluster'] == block_means.index[i]) & 
                            (compdf['dest_cluster'] == block_means.index[j])],
                    x='snv_delta', y='cna_delta', hue='phertilizer_cluster', palette=my_cmap,
                    style='best', markers=['X', '^', '.', 's'], ax=ax)
            
            ax.axvline(x=0, color='k', linewidth=0.5)
            ax.axhline(y=0, color='k', linewidth=0.5)
            ax.axhline(y=-1 * min_cn_improvement, color='k', linestyle=':', linewidth=0.75)
            ax.set_title('')
            if i == len(row) - 1:
                ax.set_xlabel(f'dest={block_means.index[j]}')
            ax.get_legend().remove()
        row[0].set_ylabel(f'orig={block_means.index[i]}')
    g.fig.supxlabel("SNV cosine distance (dest - orig)")
    g.fig.supylabel("CNA Euclidean copy distance (dest - orig)")
    g.fig.suptitle(title)
    plt.tight_layout()
    
    handles, labels = g.axes[0][-1].get_legend_handles_labels()
    labels[2] = "cell's best assignment for..."
    g.axes[0][-1].legend(handles=handles[2:], labels=labels[2:], bbox_to_anchor=(1,1))

    return g.fig

def plot_reassignment_matrix(hmmcopy_adata, title):
    fig = plt.figure(figsize=(5,5), dpi = 150)
    
    plotdf = hmmcopy_adata.obs[['phertilizer_cluster', 'reassigned']].value_counts().reset_index().query(
        'phertilizer_cluster != reassigned', engine='python').pivot(index='phertilizer_cluster', columns='reassigned').fillna(0).astype(int)
    plotdf.columns = plotdf.columns.get_level_values(1)
    plotdf = plotdf[sorted(plotdf.columns)].copy()
    plotdf = plotdf.sort_index()
    if len(plotdf) > 0:
        sns.heatmap(plotdf, annot=plotdf)
        plt.ylabel("orig_cluster")
    plt.title(title)
    return fig

def plot_cluster_pseudobulks(cl_adata, block_means):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3), dpi = 300, width_ratios=[3, 2])
    
    scgenome.pl.plot_tcn_heatmap(cl_adata, layer_name='state', ax=axs[0])
    axs[0].set_yticks(np.arange(len(cl_adata.obs.index)), cl_adata.obs.index)
    axs[0].set_ylabel('phertilizer_cluster')
    axs[0].set_title("Cluster pseuodobulk profiles")
    axs[1].set_title("Block densities")
    
    sns.heatmap(block_means, ax=axs[1], annot=block_means, fmt='.2f', annot_kws={"size": 6})
    return fig

def plot_cn_cluster_variance(hmmcopy_adata, cl_adata, initial_cluster_field='phertilizer_cluster', final_cluster_field='reassigned', pane_dpi=150):
    cl_adata.layers['orig_variance'] = np.zeros(cl_adata.shape)
    cl_adata.layers['new_variance'] = np.zeros(cl_adata.shape)
    
    for cl, cdf in hmmcopy_adata.obs.groupby(initial_cluster_field, observed=True):
        cl_adata.layers['orig_variance'][cl_adata.obs.index.get_loc(str(cl))] = hmmcopy_adata[cdf.index].layers['copy'].var(axis=0)
    
    for cl, cdf in hmmcopy_adata.obs.groupby(final_cluster_field, observed=True):
        cl_adata.layers['new_variance'][cl_adata.obs.index.get_loc(str(cl))] = hmmcopy_adata[cdf.index].layers['copy'].var(axis=0)
    
    cl_adata.layers['variance_diff'] = cl_adata.layers['new_variance'] - cl_adata.layers['orig_variance']
    
    
    fig = plt.figure(figsize=(8,6), dpi=pane_dpi)
    plt.subplot(3, 1, 1)
    cm = scgenome.pl.plot_heatmap(cl_adata, layer_name='orig_variance', cmap='viridis')
    plt.colorbar(cm['im'])
    plt.title('original cluster CN variance')
    
    plt.subplot(3, 1, 2)
    cm = scgenome.pl.plot_heatmap(cl_adata, layer_name='new_variance', cmap='viridis')
    plt.colorbar(cm['im'])
    plt.title('new cluster CN variance')
    
    
    extreme = np.max([-1*np.nanmin(cl_adata.layers['variance_diff']), np.nanmax(cl_adata.layers['variance_diff'])])
    
    plt.subplot(3, 1, 3)
    cm = scgenome.pl.plot_heatmap(cl_adata, layer_name='variance_diff', cmap='bwr', vmin=extreme * -1, vmax=extreme)
    plt.colorbar(cm['im'])
    plt.title('change in cluster CN variance')
    plt.tight_layout()
    return fig


def plot_block_tree(tree, block_means, fig=None, pane_dpi=150):
    if fig is not None:
        axes = fig.subplots(ncols=2)
    else:
        fig, axes = plt.subplots(ncols=2, figsize=(8, 4), dpi=pane_dpi)
    
    # use color annotation on Phertilizer tree to determine extant leaves
    tree_order = [a.name.split('_')[1] for a in tree.get_terminals() 
                  if a.color is None or (a.color.red + a.color.green + a.color.blue > 0)]
        
    ax = axes[0]
    Bio.Phylo.draw(tree, axes=ax, do_show=False)
    ax.spines['left'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim((len(tree_order) + 0.5, 0.5))
    ax.set_ylabel('')
    ax.set_yticks([])
    
    ax = axes[1]
    block_means = block_means.copy()
    block_means.index = block_means.index.astype(str)
    sns.heatmap(block_means.loc[tree_order, :], annot=block_means.loc[tree_order, :], fmt='.3f', ax=ax, annot_kws={"size": 7.5})
    
    return fig

def plot_blocks(M, row_labels, col_labels, title='Percent of 1-entries', figsize=(6,6)):
    #new_row_labels, new_col_labels = refactor_labels(M, row_labels, col_labels)
    M = (M > 0).astype(int) # make sure input matrix is binary
    new_row_labels = row_labels.copy()
    new_col_labels = col_labels.copy()

    row_keys = sorted(np.unique(new_row_labels))
    col_keys = sorted(np.unique(new_col_labels))
    
    block_means = {}
    rowblock_ns = {}
    colblock_ns = {}
    colmap = {}
    for i in row_keys:
        my_rows = M[row_labels == i]
        rowblock_ns[i] = my_rows.shape[0]

        for j in col_keys:
            if j not in colmap:
                colmap[j] = new_col_labels == j
                colblock_ns[j] = np.sum(colmap[j])

            my_sum = np.sum(my_rows[:, colmap[j]])
            my_denom = my_rows.shape[0] * np.sum(colmap[j])
            block_means[i, j] = my_sum / np.maximum(1, my_denom)
    
    N = len(row_keys)
    M = len(col_keys)
    
    target = np.array([[block_means[i,j] for j in col_keys] for i in row_keys])
    if N == 1:
        fig = plt.figure(figsize = (6,6))
        sns.heatmap(target * 100, annot = target * 100, fmt = '.2f')
        plt.title(title)
        plt.xlabel("SNV (column) block")
        plt.ylabel("Cell (row) block")   
        return fig
    else:
        # check for 0 rows and add tiny value if found
        zero_rows = np.where(np.sum(target, axis = 1) == 0)[0]
        for zi in zero_rows:
            target[zi] = 1e-6
        
        cm = sns.clustermap(target * 100, col_cluster = False, metric = 'cosine', cbar_pos=None,
                            figsize = figsize, annot = target * 100, fmt = '.1f', row_colors=[plt.get_cmap('tab20')(k) for k in row_keys])
        cm.ax_heatmap.set_xticks(np.arange(M) + 0.5, [f'{i} (n={colblock_ns[i]})' for i in range(M)], # columns are not reordered
                                rotation = 270)

        cm.ax_heatmap.set_yticks(np.arange(N) + 0.5, [f'{row_keys[i]} (n={rowblock_ns[row_keys[i]]})' 
                                                      for i in cm.dendrogram_row.reordered_ind],
                                rotation = 0)

        cm.ax_heatmap.set_title(title)
        cm.ax_heatmap.set_xlabel("SNV (column) block")
        cm.ax_heatmap.set_ylabel("Cell (row) block")
        return cm.fig

def get_sankey_fig(df, source_field, dest_field, source_prefix, dest_prefix): 
    df[source_field] = df[source_field].astype(int)
    df[dest_field] = df[dest_field].astype(int)
    ari = adjusted_rand_score(df[source_field], df[dest_field])
    df = df[[source_field, dest_field]].value_counts().reset_index().sort_values(by=[source_field, dest_field]).reset_index(drop=True)

    source_labels = [source_prefix + str(x) for x in sorted(df[source_field].unique())]
    dest_labels = [dest_prefix + str(x) for x in sorted(df[dest_field].unique())]
    combined_labels = source_labels + dest_labels
    
    sankey_fig = go.Figure(data=[go.Sankey(
        node = dict(
          label = combined_labels,
            color = [mcolors.to_hex(plt.get_cmap('tab20')(int(i.split('_')[1]))) for i in combined_labels],
        ),
        link = dict(
          source = [combined_labels.index(source_prefix + str(i)) for i in df[source_field]], # indices correspond to labels, eg A1, A2, A1, B1, ...
          target = [combined_labels.index(dest_prefix + str(i)) for i in df[dest_field]],
          value = df['count']
      ))])
    
    
    sankey_fig.update_layout(
        #font_color="blue",
        font_size=24,
        title_text=f'ARI={ari:.2f}',
        title_font_size=18
    )
    sankey_bytes = sankey_fig.to_image(format='png', scale=3, height=600, width=600)
    sankey_img = PIL.Image.open(io.BytesIO(sankey_bytes))
    return sankey_fig, sankey_img


def calculate_block_means(snv_adata, cell_cluster_field='sbmclone_cluster_id', snv_cluster_field='sbmclone_cluster_id'):
    snv_adata.layers['is_present'] = (snv_adata.layers['alt'] > 0) * 1

    block_means = (snv_adata.to_df('is_present')
        .set_index(snv_adata.obs[cell_cluster_field], append=True)
        .groupby(level=1, observed=True).mean().T
        .set_index(snv_adata.var[snv_cluster_field], append=True)
        .groupby(level=1, observed=True).mean().T)

    return block_means



def plot_mutation_spectra(data, count_column=None, ax=None, legend=True, pane_dpi=150):
    """ Plot 96 channel mutation spectra.

    Args:
        data (DataFrame): input snv data

    KwArgs:
        count_column (str): column designated already tabulated counts/proportions
    
    Returns:
        Figure: mutation spectra figure

    Required columns:
        - ref
        - alt
        - tri_nucleotide_context
    """

    data, ordered_types = wgs_analysis.snvs.mutsig.normalize_trinucleotides(data)

    if count_column is None:
        plot_data = (
            data.groupby(['norm_mutation_type', 'norm_tri_nucleotide_context'], observed=True)
            .size().rename('count'))
        count_column = 'count'

    else:
        plot_data = (
            data.set_index(['norm_mutation_type', 'norm_tri_nucleotide_context'], observed=True))

    plot_data = plot_data.reindex(
        index=pd.MultiIndex.from_frame(ordered_types)).fillna(0).reset_index()

    plot_data['index'] = range(plot_data.shape[0])

    font = matplotlib.font_manager.FontProperties()
    font.set_family('monospace')

    if ax is None:
        _, ax = plt.subplots(figsize=(16, 3), dpi=pane_dpi)

    for mut_type, mut_type_data in plot_data.groupby('norm_mutation_type', observed=True):
        ax.bar(x='index', height=count_column, data=mut_type_data, label=mut_type, color= wgs_analysis.snvs.mutsig.mut_type_colors[mut_type])
    ax.set_xticks(plot_data['index'], plot_data['norm_tri_nucleotide_context'], rotation=90, fontproperties=font)
    ax.set_xlim((-1, 97))
    if legend:
        ax.legend(bbox_to_anchor=(1, 1), loc='upper left')
    sns.despine(trim=True)

def plot_snvs_genome(snv_blocks, field, method, pane_dpi=150):
    fig = plt.figure(figsize=(8,6 ), dpi = pane_dpi)
    n_blocks = len(snv_blocks[field].unique())
    for i, (sbmclone_cluster_id, snvs) in enumerate(snv_blocks.groupby(field, observed=True)):
        plt.subplot(n_blocks, 1, i + 1)
        ax = plt.gca()
        wgs_analysis.plots.snv.snv_count_plot(ax, snvs, bin_size=10000000, full_genome=True)
        plt.ylabel(f'{method} block {int(sbmclone_cluster_id)}\n(n={len(snvs)})', rotation=0, 
                   horizontalalignment='right', verticalalignment='center', fontsize='medium')
        sns.despine()
        if i < n_blocks - 1:
            ax.set_xticks([])
            ax.set_xticklabels([])
            ax.set_xticks([], minor=True)
            ax.set_xticklabels([], minor=True)
            ax.set_xlabel('')
    plt.subplots_adjust(hspace=0.1)
    return fig

def plot_snvs_spectra(snv_blocks, field, method, pane_dpi=150):
    fig = plt.figure(figsize=(14, 12), dpi = 150)
    
    n_blocks = len(snv_blocks[field].unique())
    for i, (sbmclone_cluster_id, snvs) in enumerate(snv_blocks.groupby(field, observed=True)):
        plt.subplot(n_blocks, 1, i + 1)
        plot_mutation_spectra(snvs, ax = plt.gca(), legend = i == 1, pane_dpi=pane_dpi)
        if i < n_blocks - 1:
            plt.xticks([], [])
        plt.ylabel(f'{method} block {int(sbmclone_cluster_id)}\n (n={len(snvs)})', rotation=0, horizontalalignment='right',
                  verticalalignment='center')
        sns.despine()
    return fig

def plot_block_trees(snv_adata, sbmclone_tree, phertilizer_tree, cell_sankey, snv_sankey, patient_id, include_sbmclone_tree=True, pane_dpi=150):
    fig = plt.Figure(figsize=(12,6), dpi = pane_dpi)
    subfigs = fig.subfigures(2, 2, width_ratios=[2.5,1])

    block_means = calculate_block_means(snv_adata, cell_cluster_field='sbmclone_cluster_id', snv_cluster_field='sbmclone_cluster_id')
    if include_sbmclone_tree:
        plot_block_tree(sbmclone_tree, block_means, fig=subfigs[0, 0], pane_dpi=pane_dpi)
    else:
        axs = subfigs[0, 0].subplots(1, 2)
        axs[0].set_visible(False)
        sns.heatmap(block_means, annot=block_means, fmt='.3f', ax=axs[1], annot_kws={"size": 7.5})

    subfigs[0, 0].suptitle("SBMClone")
    
    sp = subfigs[0,1].subplots(1, 1)
    sp.imshow(cell_sankey, aspect='auto')
    sp.set_title("Cell cluster correspondence")
    sp.axis('off')
    
    phertilizer_adata = snv_adata[:, snv_adata.var.index].copy()
    phertilizer_adata.var['phertilizer_cluster'] = phertilizer_adata.var['phertilizer_cluster'].astype(int)
    phertilizer_adata.obs['phertilizer_cluster'] = phertilizer_adata.obs['phertilizer_cluster'].astype(str)
    phertilizer_block_means = calculate_block_means(phertilizer_adata, cell_cluster_field='phertilizer_cluster', snv_cluster_field='phertilizer_cluster')
    plot_block_tree(phertilizer_tree, phertilizer_block_means, fig=subfigs[1, 0], pane_dpi=pane_dpi)
    subfigs[1, 0].suptitle("Phertilizer") 
    
    sp = subfigs[1,1].subplots(1, 1)
    sp.imshow(snv_sankey, aspect='auto')
    sp.set_title("SNV cluster correspondence")
    sp.axis('off')
    return fig

def plot_signatures(mmsig_df, ax, errordf=None, epsilon=0.001):
    def value_f(x):
        return int(x[3:]) if x[3] != '-' else 0
    sig_cmap, named_sig_color, sig2name = mmdlp.sigtreeplot.get_sig_palette(return_parts=True)
    hue_order = mmdlp.sigtreeplot.default_hue_order

    if errordf is not None:
        errordf = errordf.set_index(['sample', 'signature'])

    mmsig_df.block = mmsig_df.block.astype(int)
    block2count = mmsig_df[['sample', 'block', 'snv_count']].drop_duplicates().sort_values(by='block').set_index('block')
    plotdf = mmsig_df.set_index(['block', 'signature'])['estimate'].unstack()

    bottom = np.zeros(plotdf.shape[0])
    yvals = np.arange(plotdf.shape[0])[::-1] # plot bars ordered from top to bottom with no gaps
    for sig in sorted(plotdf.columns, key=value_f):
        ax.barh(y=yvals, width=plotdf[sig], left=bottom, facecolor=sig_cmap[sig], label=sig)

        if errordf is not None:
            # add asterisks for signatures that have positive lower bound on exposure
            for _, r in plotdf[sig].reset_index().iterrows():
                block = int(r['block'])
                yval = yvals[plotdf.index.get_loc(block)] # y-value corresponding to this block
                blockval = r[sig] # width of the bar segment corresponding to this signature
                if errordf.loc[(f'block__{block}', sig), 'CI025'] > epsilon:
                    ax.annotate('*', (bottom[plotdf.index.get_loc(block)] + (blockval / 2), yval), fontweight='bold', c='k',
                            va='center', ha='center')

        bottom += plotdf[sig].values

    ax.set_yticks(yvals, [f'block {block} (n={block2count.loc[block, "snv_count"]})' for block in plotdf.index])
    ax.legend()
    # Avoid duplicate legend entries for signatures with the same name
    hue_order = [s for s in hue_order if s in mmsig_df['signature'].unique()]
    used_names = set(sig2name[s] for s in hue_order)
    legend_elements = [Patch(facecolor=named_sig_color[name], linewidth=0, label=name) 
                    for name in sorted(used_names, 
                            key=lambda x:min([i for i, s in enumerate(hue_order) if sig2name[s] == x]))]
    ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.1, 0.5), frameon=False)
    sns.despine()

def plot_blocks_comparison(temp_fig_dir, sankey_plot, sankey_label, patient_id):
    fig = plt.Figure(figsize=(12,4), dpi = 300)
    subfigs = fig.subfigures(1, 3)

    sp = subfigs[0].subplots(1, 1)
    sp.imshow(PIL.Image.open(temp_fig_dir + f'/{patient_id}_sbmclone_blocks.png'), aspect='auto')
    sp.axis('off')
    
    sp = subfigs[1].subplots(1, 1)
    sp.imshow(sankey_plot, aspect='auto')
    sp.set_title(sankey_label)
    sp.axis('off')
    
    sp = subfigs[2].subplots(1, 1)
    sp.imshow(PIL.Image.open(temp_fig_dir + f'/{patient_id}_phertilizer_blocks.png'), aspect='auto')
    sp.axis('off')
    return fig