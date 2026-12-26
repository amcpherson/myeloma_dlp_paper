#!/usr/bin/env python

import logging
import sys
import pandas as pd
import numpy as np
import anndata as ad
import click
import scipy.stats
import os
import glob

import scgenome
from scgenome.tools.ranges import dataframe_to_pyranges, pyranges_to_dataframe


def calculate_loh_ploidy(adata):
    """ Calculate ploidy and LOH """
    adata_filtered = adata[:, (adata.var['gc'] > 0) & (adata.var['has_allele_cn'])]

    lengths = (adata_filtered.var['end'] - adata_filtered.var['start'] + 1).values
    minor_cn = np.minimum(adata_filtered.layers['B'], adata_filtered.layers['A'])
    is_loh = (minor_cn == 0)
    total_cn = adata_filtered.layers['copy']

    adata.obs['fraction_loh'] = np.array(np.nansum(is_loh * lengths, axis=1) / np.nansum(lengths))
    adata.obs['ploidy'] = np.array(np.nansum(total_cn * lengths, axis=1) / np.nansum(lengths))

    return adata


def calculate_cn_stats(adata):
    adata_filtered = adata[:, (adata.var['gc'] > 0) & (adata.var['has_allele_cn'])]    
    lengths = (adata_filtered.var['end'] - adata_filtered.var['start'] + 1).values
    minor_cn = np.minimum(adata_filtered.layers['B'], adata_filtered.layers['A'])
    major_cn = np.maximum(adata_filtered.layers['B'], adata_filtered.layers['A'])
    mean_allele_diff = (major_cn - minor_cn)
    cn_gt2 = (major_cn >= 2)
    cn_gt3 = (major_cn >= 3)
    cn_gt4 = (major_cn >= 4)
    is_loh = (minor_cn == 0)
    total_cn = adata_filtered.layers['copy']    
    adata.obs['fraction_loh'] = np.array(np.nansum(is_loh * lengths, axis=1) / np.nansum(lengths))
    adata.obs['ploidy'] = np.array(np.nansum(total_cn * lengths, axis=1) / np.nansum(lengths))
    adata.obs['cn_gt2'] = np.array(np.nansum(cn_gt2 * lengths, axis=1) / np.nansum(lengths))
    adata.obs['cn_gt3'] = np.array(np.nansum(cn_gt3 * lengths, axis=1) / np.nansum(lengths))
    adata.obs['cn_gt4'] = np.array(np.nansum(cn_gt4 * lengths, axis=1) / np.nansum(lengths))
    adata.obs['mean_allele_diff'] = np.array(np.nansum(mean_allele_diff * lengths, axis=1) / np.nansum(lengths))
    
    return adata


def calculate_n_wgd(adata):
    adata = calculate_cn_stats(adata)    
    adata.obs['n_wgd'] = 0
    adata.obs.loc[adata.obs['cn_gt2'] > 0.5, 'n_wgd'] = 1
    adata.obs.loc[adata.obs['cn_gt3'] > 0.5, 'n_wgd'] = 2
    
    return adata 


@click.command()
@click.argument('patient_id')
@click.argument('patient_sex')
@click.argument('hmmcopy_filename')
@click.argument('signals_filename')
@click.argument('adata_filename')
def create_signals_anndata(
        patient_id,
        patient_sex,
        hmmcopy_filename,
        signals_filename,
        adata_filename,
    ):

    assert patient_sex in ['MALE', 'FEMALE']

    adata = ad.read_h5ad(hmmcopy_filename)

    signals = ad.read_h5ad(signals_filename)

    # Filter for cells in both hmmcopy and signals
    hmmcopy_cells = adata.obs['brief_cell_id'].values
    signals_cells = signals.obs.index.values
    merged_cells = list(set(hmmcopy_cells).intersection(set(signals_cells)))
    adata = adata[adata.obs['brief_cell_id'].isin(merged_cells)].copy()
    signals = signals[merged_cells].copy()

    # Reindex signals with hmmcopy cell ids that include sample id
    signals.obs.index.name = 'brief_cell_id'
    signals.obs['cell_id'] = adata.obs.reset_index().set_index('brief_cell_id')['cell_id']
    signals.obs = signals.obs.reset_index().set_index('cell_id')

    signals_layers = [
        'totalcounts',
        'alleleA',
        'alleleB',
        'BAF',
        'A',
        'B',
    ]

    # Add each signals data to hmmcopy anndata
    signals = signals[adata.obs.index]
    for layer in signals_layers:
        layer_data = signals.to_df(layer)
        layer_data = layer_data.reindex(index=adata.obs.index, columns=adata.var.index)
        adata.layers[layer] = layer_data

    # Patient id check
    assert (adata.obs['patient_id'] == patient_id).all()

    # Calculate smoothness of BAF signal
    adata = scgenome.pp.calculate_local_baf_variance(adata)

    # Calculate whether allele-specific copy number can be determined for each bin
    local_baf_variance_threshold = 0.01
    adata.var['has_allele_cn'] = (
        np.array(np.isfinite(adata.layers['B']).all(axis=0)) &
        (adata.var['local_baf_variance'] < local_baf_variance_threshold))

    # KLUDGE: fix chromosome X and Y based on sex
    # override has_allele_cn to True for chr X and Y based on sex
    if patient_sex == 'MALE':
        adata.layers['B'][:, adata.var['chr'] == 'X'] = 0
        adata.layers['A'][:, adata.var['chr'] == 'X'] = adata.layers['state'][:, adata.var['chr'] == 'X']
        adata.layers['B'][:, adata.var['chr'] == 'Y'] = 0
        adata.layers['A'][:, adata.var['chr'] == 'Y'] = adata.layers['state'][:, adata.var['chr'] == 'Y']
        adata.var.loc[adata.var['chr'].isin(['X', 'Y']), 'has_allele_cn'] = True
    else:
        adata.layers['B'][:, adata.var['chr'] == 'Y'] = 0
        adata.layers['A'][:, adata.var['chr'] == 'Y'] = 0
        adata.var.loc[adata.var['chr'].isin(['Y']), 'has_allele_cn'] = True

    # Classify cells as WGD
    adata = calculate_loh_ploidy(adata)
    def classify_wgd(p, l):
        return -(1.1/0.85) * l + 2.8 < p
    adata.obs['is_wgd'] = adata.obs.apply(lambda row: classify_wgd(row['ploidy'], row['fraction_loh']), axis=1) * 1
    adata.obs['is_wgd'] = adata.obs['is_wgd'].astype('category')

    # Basic analyses
    #

    # Detect outliers
    adata = scgenome.tl.detect_outliers(
        adata,
        layer_name=['copy', 'BAF'],
        method='local_outlier_factor'
    )

    # Basic clustering, exclude outliers
    inlier_cell_ids = adata.obs[adata.obs['is_outlier'] != 1].index.values
    adata = scgenome.tl.cluster_cells(
        adata,
        min_k=min(20, len(inlier_cell_ids)),
        max_k=min(80, len(inlier_cell_ids)),
        layer_name=['copy', 'BAF'],
        method='gmm_diag_bic',
        obs_ids=inlier_cell_ids,
    )

    # Add cell order based on hierchical clustering
    adata = scgenome.tl.sort_cells(adata, layer_name=['copy', 'BAF'])

    # Add # WGDs based on TracerX criteria: prop. genome w/ major allele >=2 for 1 WGD, >=3 for 2 WGD
    adata = calculate_n_wgd(adata)

    adata.write(adata_filename)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    create_signals_anndata()

