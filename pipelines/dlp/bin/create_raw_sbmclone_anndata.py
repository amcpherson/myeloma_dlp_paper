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


def create_raw_sbmclone_adata_from_files(snvs_csv, cells_csv, alt_counts_npz, ref_counts_npz):

    sbmclone_alt = load_npz(alt_counts_npz)
    sbmclone_ref = load_npz(ref_counts_npz)

    sbmclone_cells = pd.read_csv(cells_csv)
    sbmclone_snvs = pd.read_csv(snvs_csv)

    sbmclone_cells = sbmclone_cells.set_index('cell_id')
    sbmclone_cells.index.name = 'brief_cell_id'

    # Backwards compatibility
    if 'snv_id' not in sbmclone_snvs.columns:
        sbmclone_snvs['snv_id'] = (
            sbmclone_snvs['chromosome'] + ':' +
            sbmclone_snvs['position'].astype(str) + ':' +
            sbmclone_snvs['ref'] + '>' +
            sbmclone_snvs['alt'])

    sbmclone_snvs.set_index('snv_id', inplace=True)

    adata = ad.AnnData(
        obs=sbmclone_cells,
        var=sbmclone_snvs,
        layers={
            'alt': sbmclone_alt,
            'ref': sbmclone_ref,
        },
        dtype=int)

    adata.layers['total'] = adata.layers['alt'] + adata.layers['ref']

    adata.obs['sbmclone_cluster_id'] = adata.obs['block_assignment']

    return adata


@click.command()
@click.argument('snvs_csv')
@click.argument('cells_csv')
@click.argument('alt_counts_npz')
@click.argument('ref_counts_npz')
@click.argument('output_adata_filename')
def create_raw_sbmclone_adata(
        snvs_csv,
        cells_csv,
        alt_counts_npz,
        ref_counts_npz,
        output_adata_filename,
    ):

    adata = create_raw_sbmclone_adata_from_files(snvs_csv, cells_csv, alt_counts_npz, ref_counts_npz)

    adata.write(output_adata_filename)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    create_raw_sbmclone_adata()
