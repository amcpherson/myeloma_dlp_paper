import click
import logging
import sys
import pandas as pd
import anndata as ad
import numpy as np

import Bio.Phylo
import Bio.Phylo.Newick
import scgenome


@click.command()
@click.argument('segment_adata_filename')
@click.argument('medicc2_input_filename')
@click.option('--ploidy_threshold', type=float)
@click.option('--segment_length_threshold', type=float)
@click.option('--phertilizer_tree', type=click.Path(exists=True))
@click.option('--phertilizer_tree_diploid', type=click.Path())
def prep_medicc2_input(
        segment_adata_filename,
        medicc2_input_filename,
        ploidy_threshold=None,
        segment_length_threshold=None,
        phertilizer_tree=None,
        phertilizer_tree_diploid=None,
    ):

    segment_adata = ad.read_h5ad(segment_adata_filename)
    segment_adata = segment_adata[:, segment_adata.var['has_allele_cn']]

    segment_adata.var['length'] = (
        segment_adata.var['end'] - segment_adata.var['start'] + 1)

    if ploidy_threshold is not None:
        segment_adata = segment_adata[segment_adata.obs['ploidy'] < ploidy_threshold].copy()

    if segment_length_threshold is not None:
        segment_adata = segment_adata[:, segment_adata.var['length'] >= segment_length_threshold].copy()

    medicc_input = []
    for cell_id in segment_adata.obs.index:
        medicc_input.append(
            scgenome.tl.get_obs_data(
                segment_adata,
                cell_id,
                var_columns=['chr', 'start', 'end', 'segment'],
                layer_names=['B', 'A']).assign(cell_id=cell_id))

    diploid_cn = (
        segment_adata.var.rename(columns={'germline_A': 'A', 'germline_B': 'B'})
            .assign(cell_id='diploid')[[
                'chr', 'start', 'end', 'segment', 'B', 'A', 'cell_id',
            ]]
    )
    medicc_input.append(diploid_cn)

    n_clones = len(segment_adata.obs)
    if n_clones == 1:
        medicc_input.append(diploid_cn.assign(cell_id='dummy'))

    medicc_input = pd.concat(medicc_input, ignore_index=True)

    medicc_input['B'] = medicc_input['B'].astype(int)
    medicc_input['A'] = medicc_input['A'].astype(int)

    cols = [
        'sample_id',
        'chrom',
        'start',
        'end',
        'cn_a',
        'cn_b',
    ]

    medicc2_input = medicc_input.rename(columns={
        'chr': 'chrom',
        'cell_id': 'sample_id',
        'B': 'cn_b',
        'A': 'cn_a',
    })

    medicc2_input = medicc2_input.sort_values(['sample_id', 'chrom', 'start', 'end'])

    medicc2_input[cols].to_csv(medicc2_input_filename, sep='\t', index=False)

    if phertilizer_tree is not None:
        tree = Bio.Phylo.read(phertilizer_tree, 'newick')
        new_root = Bio.Phylo.Newick.Clade(name='dummy_internal_1')
        if n_clones == 1:
            inner = Bio.Phylo.Newick.Clade(name='dummy_internal_2')
            inner.clades = [Bio.Phylo.Newick.Clade(name='dummy'), tree.root]
            new_root.clades = [Bio.Phylo.Newick.Clade(name='diploid'), inner]
        else:
            new_root.clades = [Bio.Phylo.Newick.Clade(name='diploid'), tree.root]
        tree.root = new_root
        for clade in tree.find_clades():
            if not clade.is_terminal() and clade.name is not None:
                clade.name = clade.name.replace('clone', 'internal')
        Bio.Phylo.write(tree, phertilizer_tree_diploid, 'newick')


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    prep_medicc2_input()

