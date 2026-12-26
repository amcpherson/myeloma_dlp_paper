from typing import Any
import click
import anndata as ad
import numpy as np
import logging
import sys

import pyro
import pyro.distributions as dist
from pyro import poutine
from pyro.infer.autoguide import AutoDelta, AutoNormal, AutoDiagonalNormal
from pyro.optim import Adam
from pyro.infer import SVI, TraceEnum_ELBO, config_enumerate, infer_discrete, Trace_ELBO, EmpiricalMarginal, Predictive
from pyro.ops.indexing import Vindex
import torch
import itertools
import pickle
import xarray as xr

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
import mmdlp.dataload
import scgenome
import mmdlp.io

def construct_pseudobulk(adata, cluster_col='reassigned', snv_cluster_col='phertilizer_cluster'):
    pseudobulk = scgenome.tl.aggregate_clusters(
        adata, cluster_field=cluster_col,
        agg_layers={
            'alt': 'sum',
            'ref': 'sum',
            'total': 'sum',
            'state': 'median',
            'A': 'median',
            'B': 'median',
    })
    adata.obs[cluster_col] = adata.obs[cluster_col].astype(str) # scgenome converts cluster labels to strings 

    good_cols   = np.where(~np.all(pseudobulk.layers['state'] == 0, axis=0))[0]
    pseudobulk = pseudobulk[:, good_cols]
    pseudobulk = pseudobulk[:, pseudobulk.var['include_snv']].copy()
    pseudobulk.layers['VAF'] = pseudobulk.layers['alt'] / pseudobulk.layers['total']
    pseudobulk.obs['ploidy'] = np.nanmean(pseudobulk.layers['state'], axis=1)
    pseudobulk.obs['total_coverage'] = adata.obs.groupby(cluster_col)['coverage_depth'].sum().loc[pseudobulk.obs.index].values
    pseudobulk.obs['haploid_coverage'] = pseudobulk.obs['total_coverage'] / pseudobulk.obs['ploidy']
    pseudobulk.var[snv_cluster_col] = adata.var.loc[pseudobulk.var.index, snv_cluster_col].values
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



@config_enumerate
def model(allowed_cn, total_cn, total_counts, alt_counts=None):
    '''
    Pyro model function for the SNV assignment model.

    Parameters
    ----------
    allowed_cn : tensor
        Tensor containing the max allowed copy numbers for each SNV for each clone constrained by the selected 
        branch and allele.  NaN indicates the SNV is not present in the clone.
        Dimensions: (n_branches, n_alleles, n_clones, n_snvs)
    total_cn : tensor
        Tensor containing the total copy number of each SNV for each clone.  Dimensions: (n_clones, n_snvs)
    total_counts : tensor
        Tensor containing the total read counts of each SNV for each clone.  Dimensions: (n_clones, n_snvs)
    alt_counts : tensor (optional)
        Tensor containing the alternate read counts of each SNV for each clone.  Dimensions: (n_clones, n_snvs)
    '''

    # Extract the dimensions of the model states
    n_branches = allowed_cn.shape[0]
    n_alleles = allowed_cn.shape[1]
    n_clones = allowed_cn.shape[2]
    n_snvs = allowed_cn.shape[3]

    # Possible cn
    C = int(torch.nan_to_num(allowed_cn, nan=0.0).max().item())
    cns = torch.arange(0, C + 1)

    # Hyperparameters for prior
    alpha = torch.ones([n_branches])
    
    # Sample first categorical variable with a common Dirichlet prior
    branch_probs = pyro.sample('branch_probs', dist.Dirichlet(alpha))

    # Conditionally independent SNV assignments
    with pyro.plate("snvs", n_snvs, dim=-1):

        # Sample branch and allele for each SNV
        branch_idx = pyro.sample("branch_idx", dist.Categorical(branch_probs))
        allele_idx = pyro.sample("allele_idx", dist.Categorical(torch.ones(n_alleles) / n_alleles))

        # Conditionally independent clone observations
        with pyro.plate("clones", n_clones, dim=-2):

            clone_grid = torch.arange(n_clones).reshape(n_clones, 1)
            snv_grid = torch.arange(n_snvs).reshape(1, n_snvs)

            # Reshape allowed_cn to allow for enumeration
            #
            # Without enumeration, branch_idx and allele_idx will have shapes (n_snvs,),
            # clone_grid will have shape (n_clones, 1) and snv_grid will have shape (1, n_snvs).
            # the resulting max_cn will have shape (n_clones, n_snvs).
            #
            # With enumeration, branch_idx and allele_idx will have shapes (...enum..., n_snvs),
            # specifically branch_idx will have shape (n_branches, 1, 1) and allele_idx will
            # have shape (2, 1, 1, 1) given a plate nesting of 2.  The resulting max_cn will have shape
            # (...enum..., n_clones, n_snvs), specifically (n_branches, 2, n_clones, n_snvs).
            max_cn = Vindex(allowed_cn)[branch_idx, allele_idx, clone_grid, snv_grid]

            # NaN in the allowed_cn/max_cn indicates SNV is not present in the clone
            is_absent = torch.isnan(max_cn)

            # Mask of allowed copy numbers: only allow cn in [1, max_cn], cn=0 when SNV is not present
            # shape: (...enum..., n_clones, n_snvs, n_cns)
            allowed_mask = torch.where(
                is_absent.unsqueeze(-1),
                (cns == 0),
                ((cns >= 1) & (cns <= max_cn.unsqueeze(-1))),
            )

            # True VAF
            # shape: (n_snvs, n_cns)
            variant_frequency_base = (cns.unsqueeze(0) / total_cn[:, :].unsqueeze(-1)) * 0.99 + 0.005

            # Esnure we dont have invalid values for masked vafs
            # note, this will expand/broadcast to match allowed_mask (..., K)
            # shape: (...enum..., n_clones, n_snvs, n_cns)
            variant_frequency = torch.where(
                allowed_mask,
                variant_frequency_base,
                torch.full_like(allowed_mask, 0.5, dtype=torch.float32)
            )

            # Beta binomial model for SNV counts
            # shape: (...enum..., n_clones, n_snvs, n_cns)
            p_1 = variant_frequency
            phi_1 = torch.tensor(100., dtype=torch.float32)
            alpha_1 = p_1 * phi_1
            beta_1 = (1 - p_1) * phi_1

            # Masked logits: 0 for allowed, -inf for disallowed
            # shape: (...enum..., n_clones, n_snvs, n_cns)
            neg_inf = torch.tensor(-1e9)
            logits = torch.where(
                allowed_mask,
                torch.zeros_like(allowed_mask),
                neg_inf,
            )

            # Uniform mixture weights over components, masked by allowed cn
            # batch_shape: (...enum..., n_clones, n_snvs)
            mix = dist.Categorical(logits=logits)

            # Component distribution over alt counts
            # batch_shape: (...enum..., n_clones, n_snvs, n_cns)
            beta_binom = dist.BetaBinomial(
                concentration1=alpha_1,
                concentration0=beta_1,
                total_count=total_counts.unsqueeze(-1),
            )

            # Mixture over copy number states
            # batch_shape: (...enum..., n_clones, n_snvs)
            mix_beta_binom = dist.MixtureSameFamily(mix, beta_binom, validate_args=False)

            if alt_counts is not None:
                pyro.sample(f'alt_counts', mix_beta_binom, obs=alt_counts)
            else:
                pyro.sample(f'alt_counts', mix_beta_binom)


def compute_allowed_cn(tree, cn_a, cn_b):
    '''
    Compute allowed copy numbers for each SNV for each clone constrained by the selected branch and allele.

    Parameters
    ----------
    tree : Bio.Phylo tree object
        Phylogenetic tree representing the clones.
    cn_a : DataFrame
        Table of copy numbers of allele A for each SNV (index) for each clone (column)
    cn_b : DataFrame
        Table of copy numbers of allele B for each SNV (index) for each clone (column)

    Returns
    -------
    allowed_cn : xarray
        Table of allowed copy numbers for each SNV for each clone constrained by the selected branch and allele.
        Zero indicates the SNV is not present in the clone.
        Dimensions: (n_branches, n_alleles, n_clones, n_snvs)
    '''

    # Create a map from each branch of the tree to a list of descendant clones
    branches = list(a.name for a in tree.get_nonterminals()) + list(a.name for a in tree.get_terminals())
    branch_to_clones = {}
    for branch in tree.find_clades():
        descendant_clones = set([clade.name for clade in branch.get_terminals()])
        branch_to_clones[branch.name] = descendant_clones

    snvs = cn_a.columns.tolist()
    assert cn_a.columns.equals(cn_b.columns)

    clones = cn_a.index.tolist()
    assert cn_a.index.equals(cn_b.index)

    # Create an xarray to hold allowed copy numbers
    allowed_cn = []

    for snv in snvs:
        for branch in branches:
            for clone in clones:
                assert not np.isnan(cn_a.loc[clone, snv]), f'NaN in cn_a for clone {clone}, snv {snv}'
                assert not np.isnan(cn_b.loc[clone, snv]), f'NaN in cn_b for clone {clone}, snv {snv}'
                if clone in branch_to_clones[branch]:
                    allowed_cn.append({
                        'snv': snv,
                        'branch': branch,
                        'allele': 'A',
                        'clone': clone,
                        'max_cn': cn_a.loc[clone, snv]
                    })
                    allowed_cn.append({
                        'snv': snv,
                        'branch': branch,
                        'allele': 'B',
                        'clone': clone,
                        'max_cn': cn_b.loc[clone, snv]
                    })

    allowed_cn = (
        pd.DataFrame(allowed_cn)
            .set_index(['branch', 'allele', 'clone', 'snv'])['max_cn']
            .to_xarray()
            .rename('max_cn')
    )

    branches_and_null = branches + ['null']

    allowed_cn = allowed_cn.reindex(
        branch=branches_and_null,
        allele=['A', 'B'],
        snv=snvs,
        clone=clones,
    )

    return allowed_cn


def pyro_clustering(pseudobulk, tree):
    # Filter SNVs that done have allele specific copy number information
    pseudobulk.var['has_allele_cn'] = (
        (pseudobulk.to_df('A').notnull()) &
        (pseudobulk.to_df('B').notnull())
    ).all(axis=0)
    pseudobulk = pseudobulk[:, pseudobulk.var['has_allele_cn']]

    # Filter SNVs that are LOH in any clone
    pseudobulk.var['is_loh'] = (
        (pseudobulk.to_df('A') == 0) |
        (pseudobulk.to_df('B') == 0)
    ).any(axis=0)
    pseudobulk = pseudobulk[:, ~pseudobulk.var['is_loh']]

    cn_a = pseudobulk.to_df('A')
    cn_a.index = 'clone_' + cn_a.index

    cn_b = pseudobulk.to_df('B')
    cn_b.index = 'clone_' + cn_b.index

    total_cn = pseudobulk.to_df('state')
    total_cn.index = 'clone_' + total_cn.index
    assert total_cn.isnull().sum().sum() == 0, "Total copy number contains NaNs"

    total_counts = pseudobulk.to_df('total')
    total_counts.index = 'clone_' + total_counts.index
    assert total_counts.isnull().sum().sum() == 0, "Total counts contains NaNs"

    alt_counts = pseudobulk.to_df('alt')
    alt_counts.index = 'clone_' + alt_counts.index
    assert alt_counts.isnull().sum().sum() == 0, "Alt counts contains NaNs"

    allowed_cn = compute_allowed_cn(tree, cn_a, cn_b)
    allowed_cn = allowed_cn.transpose("branch", "allele", "clone", "snv")

    # Ensure the indexes match
    assert list(allowed_cn.snv.values) == list(total_cn.columns)
    assert list(allowed_cn.clone.values) == list(total_cn.index)
    assert list(allowed_cn.snv.values) == list(total_counts.columns)
    assert list(allowed_cn.clone.values) == list(total_counts.index)

    t_allowed_cn = torch.as_tensor(allowed_cn.to_numpy(), dtype=torch.float32)
    t_total_cn = torch.as_tensor(total_cn.to_numpy(), dtype=torch.float32)
    t_total_counts = torch.as_tensor(total_counts.to_numpy(), dtype=torch.float32)
    t_alt_counts = torch.as_tensor(alt_counts.to_numpy(), dtype=torch.float32)

    # Set up SVI
    #

    optim = pyro.optim.Adam({'lr': 0.1, 'betas': [0.8, 0.99]})
    elbo = TraceEnum_ELBO(max_plate_nesting=2)

    pyro.set_rng_seed(1)
    pyro.clear_param_store()

    guide = AutoNormal(
        pyro.poutine.block(model, expose=['branch_probs']))

    svi = SVI(model, guide, optim, loss=elbo)

    # Learn branch_probs
    #

    losses = []
    for i in range(500):
        loss = svi.step(t_allowed_cn, t_total_cn, t_total_counts, alt_counts=t_alt_counts)
        losses.append(loss)
        print('.' if i % 100 else '\n', end='')

    # MAP estimate of branch lengths
    #

    map_estimates = guide(t_allowed_cn, t_total_cn, t_total_counts, alt_counts=t_alt_counts)

    inferred_branch_probs = pd.Series(
        index=allowed_cn.branch.values,
        data=map_estimates['branch_probs'].detach().numpy(),
    )

    # Perform discrete inference to get MAP estimates of branch and allele assignments
    #

    guide_trace = poutine.trace(guide).get_trace(t_allowed_cn, t_total_cn, t_total_counts, alt_counts=t_alt_counts)
    trained_model = poutine.replay(model, trace=guide_trace)
    inferred_model = infer_discrete(trained_model, temperature=0, first_available_dim=-3)
    trace = poutine.trace(inferred_model).get_trace(t_allowed_cn, t_total_cn, t_total_counts, alt_counts=t_alt_counts)

    inferred_branch_idx = pd.Series(
        index=total_cn.columns,
        dtype=int,
        data=trace.nodes['branch_idx']['value'].detach().numpy())

    inferred_branches = pd.Series(
        index=inferred_branch_idx.index,
        data=allowed_cn.branch.values[inferred_branch_idx.values])

    return {
        'inferred_branch_probs': inferred_branch_probs,
        'inferred_branches': inferred_branches,
    }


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
):

    adata = ad.read_h5ad(snv_adata)

    cna_adata = ad.read_h5ad(cna_adata)
    assert adata.obs.index.isin(cna_adata.obs.index).all()
    adata.obs = adata.obs.join(
        cna_adata.obs[cna_adata.obs.columns.difference(adata.obs.columns)], validate='1:1')

    # merge cells from each clone into pseudobulk
    if cluster_col == 'reassigned' and 'reassigned' not in adata.obs.columns:
        cluster_col = 'phertilizer_cluster'

    if cluster_col == 'sbmclone_cluster_id':
        data = yaml.safe_load(open(sbmclone_trees_yaml))
        tree_newick = data['trees'][patient_id]
        clade_labels = data['labels'][patient_id]

        tree = Bio.Phylo.read(io.StringIO(tree_newick), 'newick')
        snv_cluster_col = 'sbmclone_cluster_id'

    else:
        tree = Bio.Phylo.read(tree_filename, 'newick')
        snv_cluster_col = 'phertilizer_cluster'

    pseudobulk = construct_pseudobulk(adata, cluster_col=cluster_col, snv_cluster_col=snv_cluster_col)

    # get allowed SNV archetypes from tree (i.e., binary present/absent vectors across clones)
    allowed_archetypes, edge2archetype = get_archetypes(tree, pseudobulk.obs.index)
    null_archetype = tuple([0] * len(allowed_archetypes[0]))
    allowed_archetypes = [null_archetype] + allowed_archetypes
    edge2archetype['null'] = null_archetype

    result = pyro_clustering(pseudobulk, tree)

    inferred_branch_data = pd.DataFrame({
        'inferred_branch': result['inferred_branches']})
    inferred_branch_data[snv_cluster_col] = pseudobulk.var[snv_cluster_col].loc[inferred_branch_data.index]

    pseudobulk = pseudobulk[:, inferred_branch_data.index].copy()

    pseudobulk.var['pyro_branch'] = inferred_branch_data['inferred_branch']
    pseudobulk.var['pyro_archetype'] = pseudobulk.var['pyro_branch'].map(edge2archetype).map(lambda x: allowed_archetypes.index(x)).astype(int)
                         
    '''
    print('allowed_archetypes:', allowed_archetypes)
    print('edge2archetype:', edge2archetype)
    print('inferred_branch_data:', inferred_branch_data.head())
    print(inferred_branch_data['inferred'].value_counts())
    print(len(pseudobulk.var.loc[inferred_branch_data.index, 'pyro_archetype']))
    print(pseudobulk.var['pyro_archetype'].value_counts())
    print(pseudobulk.var['pyro_archetype'].isna().sum())
    '''

    pseudobulk.layers['VAF'] = pseudobulk.layers['alt'] / pseudobulk.layers['total']

    if cluster_col == 'sbmclone_cluster_id':
        # if sbmclone, load manual assignment of clusters to branches (from manual-sbmclone-trees.md notebook)
        cluster2branch = {}
        for k,v in clade_labels.items():
            if isinstance(v, list):
                for x in v:
                    cluster2branch[x] = k
            else:
                cluster2branch[v] = k
        pseudobulk.var['sbmclone_archetype'] = [
            allowed_archetypes.index(edge2archetype[cluster2branch[int(x)]]) for x in pseudobulk.var['sbmclone_cluster_id']
        ]
        archetype_col = 'sbmclone_archetype'
    elif cluster_col in ['reassigned', 'phertilizer_cluster']:
        # if phertilizer, map clusters to branches using names

        has_dummy = set([a.name.split('_')[-1] for a in tree.get_nonterminals() if a.name.startswith('dummy')])
        pseudobulk.var['phertilizer_branch'] = pseudobulk.var['phertilizer_cluster'].map(lambda x: f'dummy_clone_{str(x)}' if x in has_dummy else f'clone_{str(x)}')
        print(allowed_archetypes)
        print(edge2archetype.keys())
        print(sorted(pseudobulk.var['phertilizer_branch'].unique()))
        
        pseudobulk.var['phertilizer_archetype'] = pseudobulk.var['phertilizer_branch'].map(lambda x: allowed_archetypes.index(edge2archetype[x]))
        archetype_col = 'phertilizer_archetype'

    # Write to file
    pseudobulk.write_h5ad(pseudobulk_anndata)

    # Write SNV info to file for mmsig input
    mmdlp.io.to_csv(
        pseudobulk.var.rename(columns={'pyro_archetype':'block_assignment'})[['chromosome', 'position', 'block_assignment', 'ref', 'alt', 'cn_bin',
           'tri_nucleotide_context', 'adjacent_distance', 'is_apobec_snv']].reset_index(drop=True),
        mmsig_input)

    # Plots
    my_tree = deepcopy(tree)
    vc = pseudobulk.var['pyro_archetype'].value_counts()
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
    
    Bio.Phylo.write(my_tree, output_tree_filename, 'newick')

    # main plot: tree + VAF heatmap + clustering
    col_order = np.argsort(pseudobulk.var['pyro_archetype'])
    cluster_colors = plt.get_cmap('tab20')(pseudobulk[:, col_order].var[archetype_col].to_numpy())
    iterative_colors = plt.get_cmap('tab20')(pseudobulk[:, col_order].var['pyro_archetype'].to_numpy())
    color_df = pd.DataFrame({archetype_col: [tuple(a) for a in cluster_colors], 
                            "pyro": [tuple(a) for a in iterative_colors]}, index=pseudobulk[:, col_order].var.index)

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

    # Sankey: sbmclone/phertilizer vs pyro
    sfig2, simg2 = mmdlp.rconnectplot.get_sankey_fig(pseudobulk.var, source_field=archetype_col, dest_field='pyro_archetype',
    source_prefix=cluster_col.split('_')[0] + '_', dest_prefix='pyro_')
    plt.tight_layout()
    simg2.save(plots_prefix + '_sankey_pyro.png')


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    cluster_snvs_archetypes()
