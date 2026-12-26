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


def get_clone(tree, name):
    clone = [c for c in tree.find_clades(name)]
    assert len(clone) == 1
    return clone[0]

@click.command()
@click.option("--input_txt", required=True, type=str)
@click.option("--output_newick", required=True, type=str)
@click.option("--patient_id", required=True, type=str)
@click.option("--snv_adata", required=True, type=str)
@click.option("--cna_adata", required=True, type=str)
@click.option("--output_snv_adata", required=True, type=str)
@click.option("--output_cna_adata", required=True, type=str)
def correct_phertilizer_tree(
    input_txt,
    output_newick,
    patient_id,
    snv_adata,
    cna_adata,
    output_snv_adata,
    output_cna_adata,
):

    snv_adata = ad.read_h5ad(snv_adata)
    cna_adata = ad.read_h5ad(cna_adata)
    tree = mmdlp.dataload.read_phertilizer_tree(snv_adata, input_txt)

    if patient_id == 'P01-066':
        hyperdiploid_clone = get_clone(tree, 'clone_3')

        # move hyperdiploid clone to be a child of the root
        old_parent = [c for c in tree.find_clades() if hyperdiploid_clone in c.clades]
        assert len(old_parent) == 1
        old_parent = old_parent[0]
        old_parent.clades.remove(hyperdiploid_clone)
        tree.root.clades.append(hyperdiploid_clone)

        # move clone 4 to be a child of clone 1
        clone_1 = get_clone(tree, 'clone_1')
        clone_4 = get_clone(tree, 'clone_4')
        tree.root.clades.remove(clone_4)
        clone_1.clades.append(clone_4)
    elif patient_id == '68728':
        # correct misplacement of clone 2 (low cell count, translocation places it in other subtree)
        clone0 = get_clone(tree, 'clone_0')
        clone1 = get_clone(tree, 'clone_1')
        clone2 = get_clone(tree, 'clone_2')
        clone3 = get_clone(tree, 'clone_3')
        dummy_clone8 = get_clone(tree, 'dummy_clone_8')

        # clone 1 should be parents to clone 2 and dummy_clone_8
        clone1.clades = [clone2, dummy_clone8]

        # clone 0 children should be clone1 and clone3
        clone0.clades = [clone1, clone3]

    # identify and prune clones with abnormally low density - likely normal cells
    agg_layers = {'alt':'sum', 'total':'sum'}
    if 'reassigned' in cna_adata.obs.columns:
        cluster_col = 'reassigned'
        snv_adata.obs['reassigned'] = cna_adata.obs['reassigned']
        p_adata = scgenome.tl.aggregate_clusters(snv_adata, cluster_field='reassigned',
                                             agg_layers=agg_layers)
    else:
        cluster_col = 'phertilizer_cluster'
        p_adata = scgenome.tl.aggregate_clusters(snv_adata, cluster_field='phertilizer_cluster',
                                             agg_layers=agg_layers)
        
    p_adata.layers['VAF'] = p_adata.layers['alt'] / np.maximum(1, p_adata.layers['total'] )
    
    cols = sorted(p_adata.var['phertilizer_cluster'].unique(), key = lambda x:int(x))
    D = np.zeros(shape=(p_adata.obs.shape[0], len(cols)))
    for cl, cldf in p_adata.var.groupby('phertilizer_cluster', observed=True):
        j = cols.index(cl)
        D[:, j] = p_adata[:, cldf.index].layers['alt'].sum(axis=1) / np.maximum(1, p_adata[:, cldf.index].layers['total'].sum(axis=1))

    colmax = np.max(D, axis=0)
    drop_clones =  p_adata.obs.index[np.where(np.all(D < colmax / 2, axis=1))[0]].astype(str)
    snv_adata = snv_adata[~snv_adata.obs[cluster_col].astype(str).isin(drop_clones)]
    cna_adata = cna_adata[~cna_adata.obs[cluster_col].astype(str).isin(drop_clones)]
    for c in drop_clones:
        tree.prune(f'clone_{c}')
        remaining_clusters = [c.name.split('_')[-1] for c in tree.find_clades()]

        # identify orphaned SNV clusters
        orphaned_clusters = [cl for cl in snv_adata.var['phertilizer_cluster'].unique() if str(cl) not in remaining_clusters]

        # find an ancestral clone and reassign orphaned mutations to it
        # minimum index is likely the MRCA, but I'm not sure if it's guaranteed -- 
        # this doesn't hugely matter since we are reclustering SNVs on branches anyway
        root_cluster = min([str(i) for i in range(10) if str(i) in remaining_clusters])
        snv_adata.var.loc[snv_adata.var['phertilizer_cluster'].isin(orphaned_clusters), 'phertilizer_cluster'] = root_cluster

    snv_adata.write_h5ad(output_snv_adata)
    cna_adata.write_h5ad(output_cna_adata)
    Bio.Phylo.write(tree, output_newick, 'newick')

if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    correct_phertilizer_tree()
