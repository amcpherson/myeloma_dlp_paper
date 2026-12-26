import click
import anndata as ad
import numpy as np
import pandas as pd
import logging
import sys


def create_phertilizer_input(signals_adata, snv_adata, snv_filename, total_filename, cell_list):
    '''
    inputs:
        signals_adata: anndata object with the signals for each cell
        snv_adata: anndata object with the snv counts for each cell
        snv_filename: output filename for snv counts table
        total_filename: output filename for binned total counts table
        cell_list: output filename for cell list
    '''

    cell_ids = signals_adata.obs.index.intersection(snv_adata.obs.index).values
    snv_adata = snv_adata[cell_ids].copy()
    signals_adata = signals_adata[cell_ids].copy()

    # Integer cell ids
    snv_adata.obs['cell_idx'] = np.arange(snv_adata.shape[0])
    signals_adata.obs['cell_idx'] = snv_adata.obs['cell_idx']

    # Create snv table
    snv_table = snv_adata.to_df('alt').melt(ignore_index=False, value_name='variant_reads').set_index('snv_id', append=True)
    snv_table['total_reads'] = snv_adata.to_df('total').melt(ignore_index=False, value_name='total').set_index('snv_id', append=True)['total']
    snv_table = snv_table[snv_table.total_reads > 0]
    snv_table.reset_index(inplace=True)

    snv_table['chromosome'] = snv_adata.var.loc[snv_table['snv_id'], 'chromosome'].values
    snv_table['alt'] = snv_adata.var.loc[snv_table['snv_id'], 'alt'].values
    snv_table['cell_idx'] = snv_adata.obs.loc[snv_table['brief_cell_id'], 'cell_idx'].values

    snv_table[['chromosome', 'snv_id', 'cell_idx', 'alt', 'variant_reads', 'total_reads']].to_csv(
        snv_filename, index=False, header=None, sep='\t')

    # Create CN bins table
    bins_table = signals_adata.to_df().fillna(0).astype(int)
    bins_table.index = signals_adata.obs.loc[bins_table.index, 'cell_idx']
    bins_table.index.name = 'cell'
    bins_table.to_csv(total_filename, sep='\t')

    # Write out cell index mapping
    snv_adata.obs.reset_index()[['brief_cell_id', 'cell_idx']].to_csv(cell_list, index=False)


@click.command()
@click.option('--signals_adata', required=True)
@click.option('--snv_adata', required=True)
@click.option('--snvcounts_table', required=True)
@click.option('--bincounts_table', required=True)
@click.option('--cell_list')
def main(
        signals_adata,
        snv_adata,
        snvcounts_table,
        bincounts_table,
        cell_list,
    ):

    signals_adata = ad.read_h5ad(signals_adata)
    snv_adata = ad.read_h5ad(snv_adata)
    create_phertilizer_input(signals_adata, snv_adata, snvcounts_table, bincounts_table, cell_list)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    main()
