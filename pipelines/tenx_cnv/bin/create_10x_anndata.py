import scgenome
import anndata as ad
import numpy as np
import pandas as pd
from tqdm import tqdm
import sys
import logging
import click

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

scgenome.refgenome.set_genome_version('grch38')

import mmdlp.annotation
import mmdlp.tenx


def process_adata(adata, rt_bigwig):

    # Rebin to 500kb
    adata = scgenome.tl.rebin_regular(
        adata,
        500000,
        agg_X=np.sum,
        agg_var={
            'gc': ('gc', np.mean),
            'is_mappable': ('is_mappable', np.all),
            'mappability': ('mappability', np.mean),
            'n_fraction': ('n_fraction', np.mean),
        },
        agg_layers={
            'copy': np.nanmean,
            'state': np.nanmedian,
            'normalized_counts': np.nanmean,
        })
    adata.var.index.name = 'bin'

    # Add cytoband
    adata.var = scgenome.tl.add_cyto_giemsa_stain(adata.var)

    # Add chromosome arm
    adata.var['arm'] = None
    adata.var.loc[adata.var['cyto_band_name'].str.startswith('p'), 'arm'] = 'p'
    adata.var.loc[adata.var['cyto_band_name'].str.startswith('q'), 'arm'] = 'q'
    assert adata.var['arm'].notnull().any()

    # Add replication timing data
    adata = mmdlp.annotation.add_rt_from_bigwig(adata, rt_bigwig, 'replication_timing', chr_prefix='')

    return adata


@click.command()
@click.argument('h5_filename')
@click.argument('patient_id')
@click.argument('dataset_id')
@click.argument('description')
@click.argument('adata_filename')
@click.option('--rt_bigwig', required=True)
def create_10x_anndata(
        h5_filename,
        patient_id,
        dataset_id,
        description,
        adata_filename,
        rt_bigwig,
    ):

    adata = mmdlp.tenx.create_adata_from_10x_h5(h5_filename)

    adata.obs['patient_id'] = patient_id
    adata.obs['dataset_id'] = dataset_id
    adata.obs['description'] = description

    adata = process_adata(adata, rt_bigwig)

    adata.write(adata_filename)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    create_10x_anndata()

