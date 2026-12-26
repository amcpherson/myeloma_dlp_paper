import tqdm
import numpy as np
import pandas as pd
import anndata as ad

import mmdlp.phylocn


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

        adata_ar.layers[f'{layer}_change_pre'] = np.zeros(adata_ar.shape, dtype=int)
        mmdlp.phylocn.compute_wgd_cn_change(tree, adata_ar, layer, 'pre', f'{layer}_change_pre')

        adata_ar.layers[f'{layer}_change_post'] = np.zeros(adata_ar.shape, dtype=int)
        mmdlp.phylocn.compute_wgd_cn_change(tree, adata_ar, layer, 'post', f'{layer}_change_post')

    return adata_ar

