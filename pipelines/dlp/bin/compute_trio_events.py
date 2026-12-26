import click
import tqdm
import sys
import logging
import anndata as ad
import numpy as np
import pandas as pd

import Bio.Phylo
from Bio.Phylo import BaseTree
from scipy.spatial.distance import pdist, squareform

import mmdlp.phylocn
import mmdlp.cnevents
import mmdlp.cnevents
import mmdlp.io


def add_germline_states(adata, patient_sex):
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
    for layer in ['state', 'B', 'A']:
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

    for layer in ['state', 'B', 'A']:
        adata_ar.layers[f'{layer}_change'] = np.zeros(adata_ar.shape, dtype=int)
        mmdlp.phylocn.compute_cn_change(tree, adata_ar, layer, f'{layer}_change')

    return adata_ar


def call_cn_events(adata):
    """ Call copy number events frm ancestral reconstruction. """

    adata = adata[:, adata.var['has_allele_cn']].copy()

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
    for obs_idx, obs_id in enumerate(adata.obs.index):
        if obs_id == 'diploid':
            continue

        for allele in ['state', 'B', 'A']:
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
@click.argument('output_events_filename')
def compute_trio_events(
        signals_adata_filename,
        patient_sex,
        output_events_filename,
    ):

    adata = ad.read_h5ad(signals_adata_filename)

    adata = adata[:, adata.var['has_allele_cn']].copy()

    adata = add_germline_states(adata, patient_sex)

    distance_matrix = (
        squareform(pdist(adata.layers['A'], metric='cityblock')) +
        squareform(pdist(adata.layers['B'], metric='cityblock')))

    distance_matrix = pd.DataFrame(
        distance_matrix,
        index=adata.obs.index,
        columns=adata.obs.index,
    )

    distances = (
        distance_matrix
            .melt(value_name='distance', ignore_index=False)
            .rename(columns={'cell_id': 'cell_id2'}).reset_index())
    distances = distances[distances['cell_id'] != distances['cell_id2']]
    neighbours = distances.set_index(['cell_id2']).groupby('cell_id')['distance'].idxmin().rename('cell_id2').reset_index()
    neighbours = neighbours.merge(distances)

    events = []

    for cell_id, cell_id2 in tqdm.tqdm(neighbours[['cell_id', 'cell_id2']].values):

        wgd1 = adata.obs.loc[cell_id, 'is_wgd'] != 0
        wgd2 = adata.obs.loc[cell_id2, 'is_wgd'] != 0

        leaf1 = BaseTree.Clade(name=cell_id)
        leaf2 = BaseTree.Clade(name=cell_id2)
        common_ancestor = BaseTree.Clade(name="ancestor")
        common_ancestor.clades.append(leaf1)
        common_ancestor.clades.append(leaf2)

        tree = BaseTree.Tree(root=common_ancestor)

        # KLUDGE
        for clade in tree.find_clades():
            clade.wgd = False
            clade.n_wgd = 0

        trio_adata_ar = ancestral_reconstruction(tree, adata)
        trio_events = call_cn_events(trio_adata_ar)

        if trio_events.empty:
            continue

        trio_events = trio_events[trio_events['obs_id'] == cell_id]

        events.append(trio_events)

    events = pd.concat(events)

    events = events.drop(['is_root', 'is_internal', 'is_cell', 'is_wgd', 'n_wgd', 'cell_count'], axis=1)

    events['length'] = events['end'] - events['start'] + 1

    # Annotated where the events are generated, while the anndata is in hand. Events are
    # annotated, never dropped: consumers filter on ratio_valid_bins.
    events = mmdlp.cnevents.annotate_valid_bins(events, adata)

    # Patient provenance, so per patient outputs concatenate into a cohort table
    events['patient_id'] = adata.obs['patient_id'].iloc[0]

    mmdlp.io.to_csv(events, output_events_filename, index=False)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    compute_trio_events()

