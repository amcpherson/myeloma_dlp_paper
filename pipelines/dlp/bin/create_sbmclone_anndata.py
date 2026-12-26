import click
import pandas as pd
import anndata as ad
import numpy as np
import logging
import sys
import os
from scipy.sparse import load_npz
import scipy
from scgenome.tools.ranges import dataframe_to_pyranges
import wgs_analysis.snvs.mutsig
import wgs_analysis.annotation.position
import mmdlp.snvs


def add_cn_bin(adata, cn_bins):

    assert 'bin' in cn_bins

    # Convert from HMMCopy 1-based end included to 1-based end excluded pyranges
    cn_ranges = dataframe_to_pyranges(cn_bins)
    cn_ranges = cn_ranges.assign('End', lambda df: df['End'] + 1)

    snv_ranges = dataframe_to_pyranges(adata.var.reset_index().assign(
        chr=lambda df: df['chromosome'], start=lambda df: df['position'], end=lambda df: df['position']))
    snv_ranges = snv_ranges.assign('End', lambda df: df['End'] + 1) # TODO: is this necessary, are we 1-based or 0-based?

    i1 = snv_ranges.intersect(cn_ranges).as_df()
    i2 = cn_ranges.intersect(snv_ranges).as_df()
    intersection = i1.merge(i2)

    adata.var['cn_bin'] = intersection.set_index('snv_id')['bin']

    assert not adata.var['cn_bin'].isnull().any()

    return adata


@click.command()
@click.argument('raw_sbmclone_adata_filename')
@click.argument('signals_adata_filename')
@click.argument('ref_genome_fasta')
@click.argument('output_adata_filename')
def create_sbmclone_adata(
        raw_sbmclone_adata_filename,
        signals_adata_filename,
        ref_genome_fasta,
        output_adata_filename,
    ):

    adata = ad.read_h5ad(raw_sbmclone_adata_filename)

    cn_adata = ad.read_h5ad(signals_adata_filename)

    # Subset sbmclone adata to those in the signals adata
    adata = adata[cn_adata.obs['brief_cell_id'].values].copy()

    # Add CN information to snv adata
    adata = add_cn_bin(adata, cn_adata.var.reset_index())
    cn_adata.obs = cn_adata.obs.reset_index().set_index('brief_cell_id')
    adata.layers['state'] = cn_adata[adata.obs.index, adata.var['cn_bin'].values].layers['state']
    adata.layers['A'] = cn_adata[adata.obs.index, adata.var['cn_bin'].values].layers['A']
    adata.layers['B'] = cn_adata[adata.obs.index, adata.var['cn_bin'].values].layers['B']
    adata.obs['cell_id'] = cn_adata.obs.loc[adata.obs.index, 'cell_id']
    adata.obs = adata.obs.reset_index().set_index('cell_id')

    # Annotation SNVs
    adata.var['chrom'] = adata.var['chromosome']
    adata.var['coord'] = adata.var['position']
    adata.var = wgs_analysis.snvs.mutsig.calculate_tri_nucleotide_context(adata.var, ref_genome_fasta)
    adata.var = wgs_analysis.annotation.position.annotate_adjacent_distance(adata.var)
    adata.var.drop(['chrom', 'coord'], axis=1, inplace=True)

    adata.var['is_apobec_snv'] = adata.var.apply(lambda row: mmdlp.snvs.is_apobec_snv(row['ref'], row['alt'], row['tri_nucleotide_context']), axis=1)

    adata.write(output_adata_filename)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    create_sbmclone_adata()
