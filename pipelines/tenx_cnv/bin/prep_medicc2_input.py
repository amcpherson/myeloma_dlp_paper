import click
import logging
import sys
import pandas as pd
import anndata as ad
import numpy as np

import scgenome


@click.command()
@click.argument('segment_adata_filename')
@click.argument('medicc2_input_filename')
def prep_medicc2_input(
        segment_adata_filename,
        medicc2_input_filename,
    ):

    segment_adata = ad.read_h5ad(segment_adata_filename)

    # Run medicc2 only on the dominant ploidy cluster
    segment_adata = segment_adata[segment_adata.obs['ploidy_cluster'] == 'dominant', :]

    medicc_input = []
    for cell_id in segment_adata.obs.index:
        medicc_input.append(
            scgenome.tl.get_obs_data(
                segment_adata,
                cell_id,
                var_columns=['chr', 'start', 'end', 'segment'],
                layer_names=['state']).assign(cell_id=cell_id))
    medicc_input = pd.concat(medicc_input, ignore_index=True)

    # remove segments with nans
    segment_null = (
        medicc_input
            .assign(state_is_null=lambda df: df['state'].isnull())
            .groupby(['chr', 'start', 'end'], observed=True)['state_is_null']
            .any().reset_index())
    segment_null['length'] = segment_null['end'] - segment_null['start'] + 1
    fraction_genome_nan = (segment_null['length'] * segment_null['state_is_null']).sum() / segment_null['length'].sum()
    assert fraction_genome_nan < 0.05, f'too much of the genome with nan segments, fraction: {fraction_genome_nan}'
    medicc_input = medicc_input.merge(segment_null.reset_index().query('~state_is_null')[['chr', 'start']])

    medicc_input['state'] = medicc_input['state'].astype(int)

    cols = [
        'sample_id',
        'chrom',
        'start',
        'end',
        'cn',
    ]

    medicc2_input = medicc_input.rename(columns={
        'chr': 'chrom',
        'cell_id': 'sample_id',
        'state': 'cn',
    })

    medicc2_input = medicc2_input.sort_values(['sample_id', 'chrom', 'start', 'end'])

    medicc2_input[cols].to_csv(medicc2_input_filename, sep='\t', index=False)



if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    prep_medicc2_input()

