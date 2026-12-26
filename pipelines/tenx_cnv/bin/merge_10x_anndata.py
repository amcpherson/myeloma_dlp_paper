

import os
import pandas as pd
import numpy as np
import anndata as ad
from tqdm import tqdm
import click
import sys
import logging

import scgenome

scgenome.refgenome.set_genome_version('grch38')


def read_concat_adatas(adata_filenames):
    adatas = []
    for adata_filename in adata_filenames:
        adata = ad.read_h5ad(adata_filename)
        adatas.append(adata)

    var = pd.concat([adata.var for adata in adatas], axis=0)
    var = var.groupby(level=0).agg(
        is_mappable=('is_mappable', 'all'),
        mappability=('mappability', 'mean'),
        n_fraction=('n_fraction', 'mean'),
        is_blacklist=('is_blacklist', 'any'),
    )

    for adata in adatas:
        adata.var = adata.var.drop(columns=['mappability', 'n_fraction', 'is_mappable', 'is_blacklist'])

    adata = scgenome.tl.ad_concat_cells(adatas)

    adata.var['is_mappable'] = var['is_mappable']
    adata.var['mappability'] = var['mappability']
    adata.var['n_fraction'] = var['n_fraction']
    adata.var['is_blacklist'] = var['is_blacklist']

    # Resolve issue with duplicate cell ids
    adata.obs_names_make_unique()
    adata = adata.copy()

    return adata


state_var_threshold = {'MM-24': 0.05, 'MM-24': 0.05}
filter_wgd_patients = ['MM-01']


@click.command()
@click.argument('output_filename')
@click.option('--input_filename', required=True, multiple=True)
def merge_anndatas(
        output_filename,
        input_filename,
    ):

    adata = read_concat_adatas(input_filename)

    patient_id = adata.obs['patient_id'].unique()
    assert len(patient_id) == 1
    patient_id = patient_id[0]

    adata = adata[(adata.obs['is_filtered'] == False) & (adata.obs['is_normal'] == False), :]

    assert adata.obs.shape[0] >= 3, f"Not enough cells for {patient_id} after filtering: {adata.obs.shape[0]}"

    bins = adata.var.query('~is_blacklist').index

    adata = scgenome.tl.cluster_cells(
        adata,
        min_k=10,
        max_k=20,
        layer_name='state',
        method='gmm_diag_bic',
        var_ids=bins,
    )

    adata = scgenome.tl.sort_cells(
        adata,
        layer_name='state',
        var_ids=bins,
    )

    adata.write(output_filename)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    merge_anndatas()

