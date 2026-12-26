import sys
import click
import tqdm
import sys
import logging
import anndata as ad
import numpy as np
import pandas as pd

import Bio.Phylo
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
from scipy.spatial.distance import pdist, squareform

import mmdlp.phylocn
import mmdlp.cnevents


sys.setrecursionlimit(int(1e6))


def fixup_adata(adata, patient_sex):
    """ Fixes that should be upstream
    """

    if patient_sex == 'MALE':
        adata.var['germline_A'] = 1
        adata.var['germline_B'] = 1
        adata.var.loc[adata.var['chr'].isin(['X', 'Y']), 'germline_B'] = 0

    else:
        adata.var['germline_A'] = 1
        adata.var['germline_B'] = 1
        adata.var.loc[adata.var['chr'].isin(['Y']), ['germline_A', 'germline_B']] = 0    

    adata.var['germline_state'] = adata.var['germline_A'] + adata.var['germline_B']

    return adata


def create_nj_tree(adata):
    """ Neighbour joining tree based on cityblock distance. """
    adata = adata[:, adata.var['gc'] > 0]
    
    distance_matrix = squareform(pdist(adata.layers['state'], metric='cityblock'))

    lower_triangle = [[distance_matrix[i, j] for j in range(i+1)] for i in range(0, len(distance_matrix))]
    dm = DistanceMatrix(adata.obs.index.tolist(), lower_triangle)

    constructor = DistanceTreeConstructor()
    tree = constructor.nj(dm)

    return tree


def ancestral_reconstruction_layer(tree, adata, layer_name, germline_var_col):
    """ Ancestral reconstruction for a specific layer. """
    
    n_states = int(np.nanmax(adata.layers[layer_name])) + 1
    n_bins = adata.layers[layer_name].shape[1]
    n_clades = len(list(tree.find_clades()))
    
    mmdlp.phylocn.add_states_to_tree(tree, adata, [layer_name], n_bins, n_states)
    
    linear_transition = mmdlp.phylocn.generate_linear_transition(n_states)
    linear_wgd_transition = mmdlp.phylocn.generate_linear_wgd_transition(n_states)
    
    mmdlp.phylocn.calculate_score_recursive_tree(tree, linear_transition, linear_wgd_transition, n_states, n_bins)
    
    diploid_state = adata.var[germline_var_col]
    mmdlp.phylocn.backtrack_state_recursive_tree(tree, ancestral_state=diploid_state)
    
    clades = ['diploid']
    states = [diploid_state]
    for clade in tree.find_clades():
        clades.append(clade.name)
        states.append(clade.state)

    return pd.DataFrame(np.array(states), index=clades, columns=adata.var.index)


def ancestral_reconstruction(tree, adata):
    """ Perform ancestral reconstruction and create anndata. """

    ar_data = {}
    for layer in ['state']:
        ar_data[layer] = ancestral_reconstruction_layer(tree, adata, layer, f'germline_{layer}')

    adata_ar = ad.AnnData(
        obs=pd.DataFrame(index=ar_data['state'].index),
        var=adata.var,
        layers=ar_data,
    )

    # Add clade identity flags
    adata_ar.obs['is_root'] = False
    adata_ar.obs.loc[tree.clade.name, 'is_root'] = True
    adata_ar.obs['is_internal'] = True
    for clade in tree.get_terminals():
        adata_ar.obs.loc[clade.name, 'is_internal'] = False
    adata_ar.obs['is_cell'] = ~adata_ar.obs['is_internal']
    adata_ar.obs.loc['diploid', 'is_cell'] = False

    # Add clade features
    adata_ar.obs['is_wgd'] = False
    adata_ar.obs['n_wgd'] = -1
    adata_ar.obs['cell_count'] = -1
    adata_ar.obs.loc['diploid', 'n_wgd'] = 0
    adata_ar.obs.loc['diploid', 'cell_count'] = 0
    for clade in tree.find_clades():
        adata_ar.obs.loc[clade.name, 'is_wgd'] = clade.wgd
        adata_ar.obs.loc[clade.name, 'n_wgd'] = clade.n_wgd
        adata_ar.obs.loc[clade.name, 'cell_count'] = clade.count_terminals()

    for layer in ['state']:
        adata_ar.layers[f'{layer}_change'] = np.zeros(adata_ar.shape, dtype=int)
        mmdlp.phylocn.compute_cn_change(tree, adata_ar, layer, f'{layer}_change')

    return adata_ar


def call_cn_events(adata):
    """ Call copy number events frm ancestral reconstruction. """

    # Add arm, telomere and centromere annotations
    mmdlp.cnevents.annotate_bins(adata)

    # Sorted order required for several downstream steps
    adata = adata[:, adata.var.sort_values(['chr', 'start']).index].copy()

    # Columns from adata.var
    var_columns = [
        'chr', 'start', 'end', 'arm',
        'p_telomere', 'q_telomere',
        'p_centromere', 'q_centromere',
    ]

    # Columns from adata.obs
    obs_columns = [
        'is_root', 'is_internal', 'is_cell',
        'is_wgd', 'n_wgd', 'cell_count',
    ]

    events = []
    for obs_idx, obs_id in tqdm.tqdm(list(enumerate(adata.obs.index))):
        if obs_id == 'diploid':
            continue

        for allele in ['state']:
            cell_cn_change = adata.var[var_columns].copy()
            cell_cn_change['cn_change'] = adata.layers[f'{allele}_change'][obs_idx, :]

            for event in mmdlp.cnevents.classify_segments(cell_cn_change):
                event['allele'] = allele
                event['obs_id'] = obs_id
                for col in obs_columns:
                    event[col] = adata.obs.loc[obs_id, col]
                events.append(event)

    events = pd.DataFrame(events)

    return events


@click.command()
@click.argument('signals_adata_filename')
@click.argument('patient_sex')
@click.argument('output_tree_filename')
@click.argument('output_adata_filename')
@click.argument('output_events_filename')
def compute_nj_tree(
        signals_adata_filename,
        patient_sex,
        output_tree_filename,
        output_adata_filename,
        output_events_filename,
    ):

    adata = ad.read_h5ad(signals_adata_filename)

    # Filter unmappable bins
    adata = adata[:, adata.var['gc'] > 0].copy()

    # Filter bins with nan state
    nan_bins = adata.to_df('state').isnull().mean(axis=0)
    assert (nan_bins != 0).mean() < 0.01, "Too many bins with NaN state, check input data"
    adata = adata[:, nan_bins == 0].copy()

    adata = fixup_adata(adata, patient_sex)

    tree = create_nj_tree(adata)

    # KLUDGE
    for clade in tree.find_clades():
        clade.wgd = False
        clade.n_wgd = 0

    Bio.Phylo.write(tree, output_tree_filename, 'newick')

    adata_ar = ancestral_reconstruction(tree, adata)

    adata_ar.write(output_adata_filename)

    events = call_cn_events(adata_ar)

    events.to_csv(output_events_filename, index=False)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    compute_nj_tree()

