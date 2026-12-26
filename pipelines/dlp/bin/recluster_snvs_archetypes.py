from typing import Any
import click
import anndata as ad
import numpy as np
import logging
import sys

import scgenome
import scipy.stats
from datetime import datetime
import seaborn as sns
import matplotlib.pyplot as plt
import mmdlp.dataload
import mmdlp.rconnectplot
import plotly.graph_objects as go
import matplotlib.colors as mcolors
import PIL
import io
from sklearn.metrics import adjusted_rand_score
from collections import Counter
import Bio.Phylo
import pandas as pd
from copy import deepcopy
import yaml
import mmdlp.io

def construct_pseudobulk(adata, cluster_col='reassigned'):
    pseudobulk = scgenome.tl.aggregate_clusters(adata, cluster_field=cluster_col, agg_layers={'alt':'sum', 'ref':'sum', 'total':'sum',
    'state':'median', 'A':'median', 'B':'median'})
    good_cols   = np.where(~np.all(pseudobulk.layers['state'] == 0, axis=0))[0]
    pseudobulk = pseudobulk[:, good_cols]
    pseudobulk = pseudobulk[:, pseudobulk.var['include_snv']].copy()
    adata.obs[cluster_col] = adata.obs[cluster_col].astype(str) # scgenome converts cluster labels to strings 
    pseudobulk.obs['total_coverage'] = adata.obs.groupby(cluster_col)['coverage_depth'].sum().loc[pseudobulk.obs.index].values
    pseudobulk.obs['ploidy'] = np.nanmean(pseudobulk.layers['state'], axis=1)
    pseudobulk.obs['haploid_coverage'] = pseudobulk.obs['total_coverage'] / pseudobulk.obs['ploidy']
    pseudobulk.obs['haploid_coverage_ratio'] = pseudobulk.obs['haploid_coverage'] / pseudobulk.obs['haploid_coverage'].max()
    pseudobulk.layers['log_prob_present'] = scipy.stats.binom.logpmf(pseudobulk.layers['alt'], pseudobulk.layers['total'],
    p=0.99 * pseudobulk.obs['haploid_coverage_ratio'].values.reshape(-1, 1)/np.maximum(1, pseudobulk.layers['state']))
    pseudobulk.layers['log_prob_absent'] = scipy.stats.binom.logpmf(pseudobulk.layers['alt'], pseudobulk.layers['total'],
    p=0.01)
    pseudobulk.layers['log_odds_ratio'] = pseudobulk.layers['log_prob_present'] - pseudobulk.layers['log_prob_absent']
    pseudobulk.layers['VAF'] = pseudobulk.layers['alt'] / pseudobulk.layers['total']

    # reorder clusters by integer value (instead of string ordering)
    cluster_order = np.argsort(pseudobulk.obs.index.astype(int))
    pseudobulk = pseudobulk[cluster_order].copy()

    return pseudobulk



def get_archetypes(tree, clones):
    allowed_archetypes = []
    all_leaves = [a.name for a in tree.get_terminals()]
    assert len(all_leaves) == len(clones), f'{len(all_leaves)} leaves != {len(clones)} clones'
    all_leaves = clones 
    to_visit = [tree.root]
    edge2archetype = {}
    while len(to_visit) > 0:
        clade = to_visit.pop()
        included = [a.name for a in clade.get_terminals()]    
        archetype = np.zeros(len(all_leaves), dtype=int)
        for i, cl in enumerate(all_leaves):
            archetype[i] = 1 if f'clone_{cl}' in included else 0
        allowed_archetypes.append(tuple(archetype))
        to_visit.extend(clade.clades)
        edge2archetype[clade.name] = tuple(archetype)
    allowed_archetypes = sorted(allowed_archetypes, reverse=True)
    return allowed_archetypes, edge2archetype

def constrain_cluster_densities(cluster_densities, archetypes, min_nonzero_density=0.01, zero_density=0.0001, flat_density=False):
    for i in range((len(archetypes))):
        for j, val in enumerate(archetypes[i]):
            if val == 0:
                cluster_densities[i, j] = zero_density
            elif val == 1:
                if flat_density:
                    cluster_densities[i, j] = min_nonzero_density
                else:
                    cluster_densities[i, j] = max(min_nonzero_density, cluster_densities[i, j])
            else:
                raise ValueError(f"Expected archetype {archetypes[i]} to be binary, got {val}")
    return cluster_densities

def iterative_clustering(pseudobulk, allowed_archetypes, init_cluster_col, logodds_layer, min_nonzero_density=0.01, zero_density=0.0001,
                        tolerance = 0, flat_density=False):
      
    # construct initial clustering: for valid archetypes, merge clusters with the same archetype; for invalid, merge all into one 
    ## map clusters to archetypes
    n_clusters_init = len(pseudobulk.var[init_cluster_col].unique())
    logodds = np.zeros((pseudobulk.shape[0], n_clusters_init))
    for i, ccl in enumerate(pseudobulk.obs.index):
        for j, (scl, sdf) in enumerate(pseudobulk.var.groupby(init_cluster_col)):
            logodds[i, j] = np.mean(pseudobulk[ccl, sdf.index].layers[logodds_layer])
    binmat = (logodds > 0).astype(int) 
    tuples = [tuple(c) for c in binmat.T]
    
    ## intial clustering: for valid archetypes, merge clusters with the same archetype; for invalid, merge all into one 
    clustering = np.zeros(pseudobulk.shape[1], dtype=int)
    for j, (cl, cldf) in enumerate(pseudobulk.var.reset_index().groupby(init_cluster_col)):
        if tuples[j] in allowed_archetypes:
            a_index = allowed_archetypes.index(tuples[j])
            print(f"Assigning initial cluster {j} to archetype {a_index} ({tuples[j]})")
            clustering[cldf.index] = a_index
        else:
            clustering[cldf.index] = 0
    
    # initialize cluster variables
    cluster_alts = np.zeros((len(allowed_archetypes), pseudobulk.shape[0]))
    cluster_totals = np.zeros((len(allowed_archetypes), pseudobulk.shape[0]))
    cluster_densities = np.zeros((len(allowed_archetypes), pseudobulk.shape[0]))
    for i, cl in enumerate(allowed_archetypes):
        cluster_alts[i, :] = np.sum(pseudobulk[:, clustering == i].layers['alt'], axis=1)
        cluster_totals[i, :] = np.sum(pseudobulk[:, clustering == i].layers['total'], axis=1)
        cluster_densities[i, :] = cluster_alts[i, :] / cluster_totals[i, :]
    cluster_densities = constrain_cluster_densities(cluster_densities, allowed_archetypes,
                                                    min_nonzero_density=min_nonzero_density, zero_density=zero_density,
                                                    flat_density=flat_density)
    
                
    cluster_probs = [(scipy.stats.binom.logpmf(k=cluster_alts[i], n=cluster_totals[i], p=cluster_densities[i]).sum() 
                      if np.sum(cluster_totals[i]) > 0 else 0) for i in range(len(allowed_archetypes))]
    
    
    
    moves = {}
    clusterings = [clustering.copy()]
    converged = False
    for iter in range(25):
        initial_clustering = clustering.copy()
        curr_moves = {}
    
        for i in range(pseudobulk.shape[1]):
            # consider moving mutation i to each of the other clusters and evaluate each move
            curr_cl = clustering[i]
    
            best_change = 0
            best_new_cl = curr_cl
            for j in range(len(allowed_archetypes)):
                if j == curr_cl:
                    continue
                prev_cluster_new_alt = cluster_alts[curr_cl, :] - pseudobulk[:, i].layers['alt'].flatten()
                next_cluster_new_alt = cluster_alts[j, :] + pseudobulk[:, i].layers['alt'].flatten()
    
                prev_cluster_new_total = cluster_totals[curr_cl, :] - pseudobulk[:, i].layers['total'].flatten()
                next_cluster_new_total = cluster_totals[j, :] + pseudobulk[:, i].layers['total'].flatten()
    
                
                # drop probabilities for blocks expected to be 0 (only needed for dest block with counts being )
                prev_cluster_probs = prev_cluster_new_alt / prev_cluster_new_total
                for col, val in enumerate(allowed_archetypes[curr_cl]):
                    if val == 0:
                        prev_cluster_probs[col] = zero_density
                    else:
                        prev_cluster_probs[col] = np.maximum(prev_cluster_probs[col], min_nonzero_density)
                prev_cluster_move_prob = scipy.stats.binom.logpmf(prev_cluster_new_alt, prev_cluster_new_total, p=prev_cluster_probs).sum()
    
                next_cluster_probs = next_cluster_new_alt / next_cluster_new_total
                for col, val in enumerate(allowed_archetypes[j]):
                    if val == 0:
                        next_cluster_probs[col] = zero_density
                    else:
                        next_cluster_probs[col] = np.maximum(next_cluster_probs[col], min_nonzero_density)
                next_cluster_move_prob = scipy.stats.binom.logpmf(next_cluster_new_alt, next_cluster_new_total, p=next_cluster_probs).sum()                
                if prev_cluster_move_prob + next_cluster_move_prob > (cluster_probs[curr_cl] + cluster_probs[j]):
                    best_change = prev_cluster_move_prob + next_cluster_move_prob - (cluster_probs[curr_cl] + cluster_probs[j])
                    best_new_cl = j
                #print(f'snv {i}: LOR {pseudobulk.layers["log_odds_ratio"][:, 3]}, {curr_cl} -> {j}: {diff}')
            
    
            if curr_cl != best_new_cl:
                # update cluster data for current and new cluster
                cluster_alts[curr_cl, :] += pseudobulk[:, i].layers['alt'].flatten()
                cluster_alts[best_new_cl, :] -= pseudobulk[:, i].layers['alt'].flatten()
                cluster_totals[curr_cl, :] += pseudobulk[:, i].layers['total'].flatten()
                cluster_totals[best_new_cl, :] -= pseudobulk[:, i].layers['total'].flatten()
                cluster_densities[curr_cl, :] = cluster_alts[curr_cl, :] / cluster_totals[curr_cl, :]
                cluster_densities[best_new_cl, :] = cluster_alts[best_new_cl, :] / cluster_totals[best_new_cl, :]
                archetype = allowed_archetypes[best_new_cl]
                
                cluster_densities = constrain_cluster_densities(cluster_densities, allowed_archetypes, 
                                                                min_nonzero_density=min_nonzero_density, zero_density=zero_density, flat_density=flat_density)
                        
                cluster_probs[curr_cl] = scipy.stats.binom.logpmf(cluster_alts[curr_cl, :], 
                                                                  cluster_totals[curr_cl, :], 
                                                                  p=cluster_densities[curr_cl, :]).sum()
                cluster_probs[best_new_cl] = scipy.stats.binom.logpmf(cluster_alts[best_new_cl, :], 
                                                                      cluster_totals[best_new_cl, :], 
                                                                      p=cluster_densities[best_new_cl, :]).sum()
                curr_moves[i] = {'snv_index': i,'previous_cluster': curr_cl, 'new_cluster': best_new_cl, 'logpmf_change': best_change}
                clustering[i] = best_new_cl
    
    
    
        
        moves[iter] = curr_moves
        print(datetime.now(), f'finished iter {iter} with {len(curr_moves)} moves')
        print(Counter([(x['previous_cluster'], x['new_cluster']) for x in curr_moves.values()]))
    
        clusterings.append(clustering.copy())
        if np.sum(clustering != initial_clustering) <= tolerance:
            converged = True
            break

    if not converged:
        print(f'did not converge after {iter} iterations')

    print(cluster_densities)
    
    return clusterings, moves


def add_one_binary(binary_array):
    """
    Add 1 to a binary number represented as numpy array.

    
    Args:
        binary_array: numpy array of 0s and 1s
    
    Returns:
        numpy array with 1 added
    """
    result = binary_array.copy()
    carry = 1
    
    # Start from least significant bit (rightmost)
    for i in range(len(result) - 1, -1, -1):
        sum_bit = result[i] + carry
        result[i] = sum_bit % 2
        carry = sum_bit // 2
        
        if carry == 0:
            break
    
    return result

@click.command()
# Inputs
@click.option("--snv_adata", required=True, type=str)
@click.option("--cna_adata", required=True, type=str)
@click.option("--patient_id", required=True, type=str)
@click.option("--tree_filename", required=True, type=str)
@click.option("--sbmclone_trees_yaml", required=False, type=str, default=None)
# Outputs
@click.option("--pseudobulk_anndata", required=True, type=str)
@click.option("--output_tree_filename", required=True, type=str)
@click.option("--mmsig_input", required=True, type=str)
@click.option("--plots_prefix", required=True, type=str)
# Parameters
@click.option("--cluster_col", required=False, type=str, default='reassigned')
@click.option("--zero_density", required=False, type=float, default=0.0001)
@click.option("--min_nonzero_density", required=False, type=float, default=0.01)
@click.option("--flat_density", required=False, default=False, type=bool, is_flag=True)
def cluster_snvs_archetypes(
    snv_adata,
    cna_adata,
    patient_id,
    tree_filename,
    sbmclone_trees_yaml,
    pseudobulk_anndata,
    output_tree_filename,
    mmsig_input,
    plots_prefix,
    cluster_col,
    zero_density,
    min_nonzero_density,
    flat_density
):

    adata = ad.read_h5ad(snv_adata)
    cna_adata = ad.read_h5ad(cna_adata)
    adata.obs = adata.obs.merge(cna_adata.obs[cna_adata.obs.columns.difference(adata.obs.columns)], 
                                    left_index=True, right_index=True).loc[adata.obs.index]

    # merge cells from each clone into pseudobulk
    if cluster_col == 'reassigned' and 'reassigned' not in adata.obs.columns:
        cluster_col = 'phertilizer_cluster'

    if cluster_col == 'sbmclone_cluster_id':
        data = yaml.safe_load(open(sbmclone_trees_yaml))
        trees = data['trees']
        labels = data['labels']
        tree_newick = trees[patient_id]
        tree = Bio.Phylo.read(io.StringIO(tree_newick), 'newick')
    else:
        tree = Bio.Phylo.read(tree_filename, 'newick')

    pseudobulk = construct_pseudobulk(adata, cluster_col=cluster_col)

    # get allowed SNV archetypes from tree (i.e., binary present/absent vectors across clones)
    allowed_archetypes, edge2archetype = get_archetypes(tree, pseudobulk.obs.index)

    pseudobulk.var['naive_cluster'] = [(allowed_archetypes.index(tuple(r)) if tuple(r) in allowed_archetypes else 0) 
                                        for r in (pseudobulk.layers['log_odds_ratio'] > 0).astype(int).T]

    clusterings, moves = iterative_clustering(pseudobulk, allowed_archetypes, 'naive_cluster', 'log_odds_ratio', 
    min_nonzero_density=min_nonzero_density, zero_density=zero_density, flat_density=flat_density)

    pseudobulk.var['init_clustering'] = clusterings[0]
    pseudobulk.var['iterative_cluster'] = clusterings[-1]

    # Write to file
    pseudobulk.write_h5ad(pseudobulk_anndata)

    # Write SNV info to file for mmsig input
    mmdlp.io.to_csv(
        pseudobulk.var.rename(columns={'iterative_cluster':'block_assignment'})[['chromosome', 'position', 'block_assignment', 'ref', 'alt', 'cn_bin',
           'tri_nucleotide_context', 'adjacent_distance', 'is_apobec_snv']].reset_index(drop=True),
        mmsig_input)

    # Plots
    my_tree = deepcopy(tree)
    vc = pseudobulk.var['iterative_cluster'].value_counts()
    for c in my_tree.find_clades():
        if c.branch_length == 0:
            c.branch_length = my_tree.clade.branch_length / 10
        archetype_idx = allowed_archetypes.index(edge2archetype[c.name])
        # color argument needs to be (R, G, B) where each value is a native Python integer in [0, 255] 
        # because np.int data types fail isinstance(x, int) which is used in Bio.Phylo.BaseTree.BranchColor
        c.color = [np.round(x * 255).astype(int).item() for x in plt.get_cmap('tab20')(archetype_idx)[:-1]]
        c.clades = sorted(c.clades, key = lambda x:x.name)
        if archetype_idx in vc:
            c.branch_length = vc[archetype_idx]
        else:
            c.branch_length = 0
    
    cluster2archetype = {}
    has_dummy = set[int]([int(c.name.split('_')[-1]) for c in my_tree.find_clades() if c.name.startswith('dummy')])
    if cluster_col == 'sbmclone_cluster_id':
        cluster2archetype = {}
        for k,v in labels[patient_id].items():
            archetype = allowed_archetypes.index(edge2archetype[k])
            if isinstance(v, list):
                for cl in v:
                    cluster2archetype[cl] = archetype
            else:
                cluster2archetype[v] = archetype
        archetype_col = 'sbmclone_archetype'
        pseudobulk.var[archetype_col] = pseudobulk.var['sbmclone_cluster_id'].astype(int).map(cluster2archetype)
    else:
        for edge, archetype in edge2archetype.items():
            key = int(edge.split('_')[-1])
            if edge.startswith('dummy'):
                cluster2archetype[key] = allowed_archetypes.index(archetype)
            elif key in has_dummy:
                continue
            else:
                cluster2archetype[key] = allowed_archetypes.index(archetype)
        archetype_col = 'phertilizer_archetype'
        pseudobulk.var[archetype_col] = pseudobulk.var['phertilizer_cluster'].astype(int).map(cluster2archetype)

    Bio.Phylo.write(my_tree, output_tree_filename, 'newick')

    # main plot: tree + VAF heatmap + clustering
    col_order = np.argsort(pseudobulk.var['iterative_cluster'])
    cluster_colors = plt.get_cmap('tab20')(pseudobulk[:, col_order].var[archetype_col].to_numpy())
    iterative_colors = plt.get_cmap('tab20')(pseudobulk[:, col_order].var['iterative_cluster'].to_numpy())
    color_df = pd.DataFrame({archetype_col: [tuple(a) for a in cluster_colors], 
                            "iterative": [tuple(a) for a in iterative_colors]}, index=pseudobulk[:, col_order].var.index)

    plot_df = pd.DataFrame(pseudobulk.layers['VAF'][:, col_order])
    plot_df.index = pseudobulk.obs.index
    plot_df.columns = pseudobulk[:, col_order].var.index

    cm = sns.clustermap(plot_df, figsize=(6,6), cmap='Reds', col_cluster=False, row_cluster=False,
                col_colors=color_df, xticklabels=[], cbar_kws={'label':'VAF'})
    cm.ax_heatmap.yaxis.set_label_position('left')
    cm.ax_heatmap.yaxis.tick_left()
    cm.ax_heatmap.set_ylabel(cluster_col)
    cm.ax_heatmap.set_yticklabels([f'{i} ({int(r.cluster_size)} cells)' for i,r in pseudobulk.obs.iterrows()], rotation=0)

    cm.figure.subplots_adjust(top=0.65)
    ax = cm.figure.add_axes([0, 0.7, 0.9, 0.22])
    ax.set_title(patient_id)
    Bio.Phylo.draw(my_tree, axes=ax)
    ax.set_xlabel('')
    ax.set_ylabel('')
    plt.savefig(plots_prefix + '_vaf_heatmap.png', dpi=300)



    # plot archetypes
    m = np.array(allowed_archetypes).T
    cm = sns.clustermap(m, annot=m, fmt='d', col_cluster=False, row_cluster=False,
                col_colors=[plt.get_cmap('tab20')(i) for i in range(m.shape[1])], figsize=(4,3),
                    cbar_pos=None, yticklabels=pseudobulk.obs.index)
    cm.ax_heatmap.set_ylabel("Clone")
    cm.ax_heatmap.set_xlabel("Cluster")
    cm.ax_heatmap.yaxis.tick_left()
    cm.ax_heatmap.yaxis.set_label_position('left')
    plt.tight_layout()
    plt.savefig(plots_prefix + '_archetypes.png', dpi=300)

    # Sankey: phertilizer vs. naive initialization
    sfig1, simg1 = mmdlp.rconnectplot.get_sankey_fig(pseudobulk.var, source_field=archetype_col, dest_field='init_clustering',
    source_prefix=cluster_col.split('_')[0] + '_', dest_prefix='naiveinit_')
    plt.tight_layout()
    simg1.save(plots_prefix + '_sankey_naive.png')

    # Sankey: phertilizer vs iterative
    sfig2, simg2 = mmdlp.rconnectplot.get_sankey_fig(pseudobulk.var, source_field=archetype_col, dest_field='iterative_cluster',
    source_prefix=cluster_col.split('_')[0] + '_', dest_prefix='iterative_')
    plt.tight_layout()
    simg2.save(plots_prefix + '_sankey_iterative.png')


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    cluster_snvs_archetypes()
