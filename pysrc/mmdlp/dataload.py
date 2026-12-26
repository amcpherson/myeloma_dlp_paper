import os
import io
import yaml
import pandas as pd
import numpy as np
import anndata as ad
import Bio.Phylo

import scgenome

import mmdlp.snvs


def read_phertilizer_tree(sbmclone_adata, txtfile):
    edges = []
    for line in open(txtfile, 'r').readlines():
        if 'leaves' in line:
            break
        elif not line.endswith('#edges\n'):
            source, dest = line.strip().split()
            edges.append((source, dest))
            assert dest != 0, 'found incoming edge to node 0'
    
    cluster_sizes = sbmclone_adata.var.phertilizer_cluster.dropna().value_counts()
    extant_clades = sbmclone_adata.obs.phertilizer_cluster.unique()
    
    T = Bio.Phylo.BaseTree.Tree(rooted='True')
    # assume root is node 0
    T.root = Bio.Phylo.BaseTree.Clade(name='clone_0', branch_length = cluster_sizes.loc['0'])
    for u,v in edges:
        parent = [c for c in T.find_clades(f'clone_{u}')]
        assert len(parent) == 1
        parent = parent[0]
        child_color = 'magenta' if v in extant_clades else 'black'
        parent.clades.append(Bio.Phylo.BaseTree.Clade(name=f'clone_{v}', branch_length = cluster_sizes[v],
                                                     color=child_color))
    
    # resolve colinear clades for drawing purposes
    for c in T.get_nonterminals():
        if len(c.clades) == 1:
            u = c.name.split('_')[1]
            v = c.clades[0].name.split('_')[1]
            if u in extant_clades:
                # add dummy child
                c.clades.append(Bio.Phylo.BaseTree.Clade(name=c.name, branch_length=0))
    
                # replace parent name
                c.name = f'dummy_{c.name}'
    return T


def read_mmsig(estimate_filename, method, snv_adata):
    patient_mmsig = pd.read_csv(estimate_filename)
    patient_mmsig = patient_mmsig.melt(id_vars=['sample', 'mutations'], var_name='signature', value_name='estimate')
    patient_mmsig['block'] = patient_mmsig['sample'].str.split('__', expand=True)[1].astype(int)
    if method == 'sbmclone':
        my_counts = snv_adata.var.copy()
        my_counts['sbmclone_cluster_id'] = my_counts['sbmclone_cluster_id'].astype(int)
        snv_counts = my_counts.groupby('sbmclone_cluster_id', observed=True).size()
    elif method == 'phertilizer':
        my_counts = snv_adata.var.dropna().copy()
        my_counts['phertilizer_cluster'] = my_counts['phertilizer_cluster'].astype(int)
        snv_counts = my_counts.groupby('phertilizer_cluster', observed=True).size()
    elif method == 'iterative':
        my_counts = snv_adata.var.copy()
        my_counts['iterative_cluster'] = my_counts['iterative_cluster'].astype(int)
        snv_counts = my_counts.groupby('iterative_cluster', observed=True).size()
    elif method == 'pyro':
        my_counts = snv_adata.var.copy()
        my_counts['pyro_archetype'] = my_counts['pyro_archetype'].astype(int)
        snv_counts = my_counts.groupby('pyro_archetype', observed=True).size()
    else: 
        raise ValueError("Unrecognized argument for 'method': " + str(method))
    try:
        if isinstance(patient_mmsig['block'].values[0], str):
            patient_mmsig['snv_count'] = snv_counts.loc[patient_mmsig['block'].values.astype(str)].values
        else:
            patient_mmsig['snv_count'] = snv_counts.loc[patient_mmsig['block'].values].values
    except KeyError:
        print(f'KeyError when loading SNV counts from file {estimate_filename}')
        print('patient_mmsig["block"].values:')
        print(patient_mmsig["block"].values)
        print('snv_counts.index:')
        print(snv_counts.index)
        raise ValueError(f'KeyError when loading SNV counts from file {estimate_filename}')       
    patient_mmsig['weighted_snv_count'] = patient_mmsig['snv_count'] * patient_mmsig['estimate']
    return patient_mmsig

def load_patient_data(project_dir, repo_dir, patient_id):
    """ Per patient artifacts for one patient.

    Returns a PatientData, which loads each artifact on first access rather than reading
    every file up front. It supports item access, so existing patient_data['adata'] call
    sites are unchanged. Prefer constructing PatientData directly in new code.
    """
    import mmdlp.patientdata
    import mmdlp.paths

    return mmdlp.patientdata.PatientData(
        patient_id,
        repo_dir=repo_dir,
        paths=mmdlp.paths.Paths(project_dir))


## older functions kept for backwards compatibility
def read_mmsig_data(project_dir, patient_id):
    mmsig_dir = os.path.join(project_dir, 'data/dlp/sbmclone_mmsig')
    estimate_filename = os.path.join(mmsig_dir, f'sbmclone_mmsig_{patient_id}_mmsig_estimate.csv')
    data = pd.read_csv(estimate_filename)
    data = data.melt(id_vars=['sample', 'mutations'], var_name='signature', value_name='estimate')
    
    return data


def load_sbmclone_data(project_dir, repo_dir, patient_id):
    sbmclone_adata_filename = f'{project_dir}/data/dlp/reassigned_adatas/corrected_reassigned_snv_{patient_id}.h5'
    sbmclone_adata = ad.read_h5ad(sbmclone_adata_filename)
    sbmclone_adata.var['block_assignment'] = sbmclone_adata.var['sbmclone_cluster_id']

    # Fix apobec
    sbmclone_adata.var['is_apobec_snv'] = sbmclone_adata.var.apply(lambda row: mmdlp.snvs.is_apobec_snv(row['ref'], row['alt'], row['tri_nucleotide_context']), axis=1)
    
    adata = ad.read_h5ad(f'{project_dir}/data/dlp/signals/signals_{patient_id}.h5')

    trees = yaml.safe_load(open(f'{repo_dir}/annotation/dlp/sbmclone_trees.yaml'))['trees']
    tree_newick = trees[patient_id]
    tree = Bio.Phylo.read(io.StringIO(tree_newick), 'newick')

    sbmclone_adata.obs['sbmclone_cluster_id'] = sbmclone_adata.obs['sbmclone_cluster_id'].astype(str).astype('category')
    sbmclone_adata.var['block_assignment'] = sbmclone_adata.var['block_assignment'].astype(str).astype('category')
    adata.obs['sbmclone_cluster_id'] = sbmclone_adata.obs['sbmclone_cluster_id']

    # Order cells by copy number
    adata = scgenome.tl.sort_clusters(adata, cluster_field='sbmclone_cluster_id', layer_name='copy', agg_layers={'copy': np.nanmean})
    sbmclone_adata.obs['cell_order'] = adata.obs['cell_order']

    # Order clusters by snvs
    sbmclone_adata = scgenome.tl.sort_clusters(sbmclone_adata, cluster_field='sbmclone_cluster_id', layer_name='alt', agg_layers={'alt': np.nanmean})
    adata.obs['cluster_order'] = sbmclone_adata.obs['cluster_order']

    sbmclone_adata = sbmclone_adata[
        sbmclone_adata.obs.sort_values(['sbmclone_cluster_id', 'cluster_order', 'cell_order'], ascending=(True, True, True)).index,
        sbmclone_adata.var.sort_values('block_assignment').index].copy()

    phertilizer_snv_blocks = pd.read_csv(f'{project_dir}/data/dlp/phertilizer/phertilizer_output/snv_clusters_{patient_id}.csv')
    phertilizer_snv_blocks['mutation'] = phertilizer_snv_blocks['mutation'].str.split('_', expand=True)[1]
    sbmclone_adata.var['phertilizer_cluster'] = phertilizer_snv_blocks.set_index('mutation')['cluster']

    phertilizer_cell_blocks = pd.read_csv(f'{project_dir}/data/dlp/phertilizer/phertilizer_output/cell_clusters_{patient_id}.csv')
    phertilizer_cell_blocks['cell_idx'] = phertilizer_cell_blocks['cell']
    phertilizer_cell_ids = pd.read_csv(f'{project_dir}/data/dlp/phertilizer/cell_list_{patient_id}.txt')
    phertilizer_cell_blocks = phertilizer_cell_blocks.merge(phertilizer_cell_ids)
    sbmclone_adata.obs['phertilizer_cluster'] = phertilizer_cell_blocks.set_index('brief_cell_id').loc[
        sbmclone_adata.obs['brief_cell_id'].values, 'cluster'].values
    sbmclone_adata.obs['phertilizer_subcluster'] = phertilizer_cell_blocks.set_index('brief_cell_id').loc[
        sbmclone_adata.obs['brief_cell_id'].values, 'subcluster'].values

    adata.obs['phertilizer_cluster'] = sbmclone_adata.obs['phertilizer_cluster']
    adata.obs['phertilizer_cluster'] = adata.obs['phertilizer_cluster'].astype('str').astype('category')

    adata.obs['phertilizer_subcluster'] = sbmclone_adata.obs['phertilizer_subcluster']
    adata.obs['phertilizer_subcluster'] = adata.obs['phertilizer_subcluster'].astype('str').astype('category')

    assert sbmclone_adata.obs['phertilizer_cluster'].isnull().mean() < 0.01
    assert sbmclone_adata.var['phertilizer_cluster'].isnull().mean() < 0.01

    tree_assign_fixups = {
        '99952': {
            '5': 'internal_2',
            '3': 'internal_6',
        },
        '68728': {
            '5': 'unassigned',
            '6': 'unassigned',
        },
    }.get(patient_id, {})

    # Apobec from mmsig
    patient_mmsig = read_mmsig_data(project_dir, patient_id)
    patient_mmsig['block'] = patient_mmsig['sample'].str.split('__', expand=True)[1]
    snv_counts = sbmclone_adata.var.groupby('block_assignment').size()
    patient_mmsig['snv_count'] = snv_counts.loc[patient_mmsig['block'].values].values
    patient_mmsig['weighted_snv_count'] = patient_mmsig['snv_count'] * patient_mmsig['estimate']
    apobec_counts = patient_mmsig[patient_mmsig['signature'].isin(['SBS2', 'SBS13'])].groupby('block')['weighted_snv_count'].sum()

    return {
        'adata': adata,
        'sbmclone_adata': sbmclone_adata,
        'tree': tree,
        'tree_assign_fixups': tree_assign_fixups,
        'patient_mmsig': patient_mmsig,
        'apobec_counts': apobec_counts,
    }


def read_medicc2_tree(newick_filename):
    tree = Bio.Phylo.read(newick_filename, 'newick')
    tree.clade.name = '_root'
    
    tree = scgenome.tl.prune_leaves(tree, lambda a: a.name == 'diploid')
    
    return tree
