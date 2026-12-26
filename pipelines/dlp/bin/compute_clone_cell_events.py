import click
import tqdm
import sys
import logging
import anndata as ad
import numpy as np
import pandas as pd

import scgenome

import mmdlp.cnevents

import mmdlp.annotation
import mmdlp.cnevents
import mmdlp.io


prevent_gain_from_zero = True

@click.command()
@click.argument('adata_filename')
@click.argument('patient_sex')
@click.argument('output_events_filename')
@click.argument('output_cluster_adata_filename')
def compute_clone_cell_events(
        adata_filename,
        patient_sex,
        output_events_filename,
        output_cluster_adata_filename,
    ):

    adata = ad.read_h5ad(adata_filename)
    adata = mmdlp.annotation.add_germline_states(adata, patient_sex)

    cluster_col = 'reassigned' if 'reassigned' in adata.obs.columns else 'phertilizer_cluster'

    adata.obs[cluster_col] = adata.obs[cluster_col].astype(str)

    # Create clustered cn anndata
    cl_adata = scgenome.tl.aggregate_clusters(
        adata,
        cluster_field=cluster_col,
        agg_layers={
            'state': np.nanmean,
            'copy': np.nanmean,
            'A': np.nanmean,
            'B': np.nanmean,
            'alleleA': np.nansum,
            'alleleB': np.nansum,
            'totalcounts': np.nansum,
        })

    # Round copy number to nearest integer, but if less than 1 and strictly greater than 0,
    # round to 1.  This is because the copy number of the clone represents the ancestral state
    # and if any cells have positive copy number for a bin, then the ancestral state must be 
    # at least 1 to prevent gain from 0
    if prevent_gain_from_zero:
        cl_adata.layers['A'] = np.where((cl_adata.layers['A'] > 0) & (cl_adata.layers['A'] < 1), 1, cl_adata.layers['A'].round())
        cl_adata.layers['B'] = np.where((cl_adata.layers['B'] > 0) & (cl_adata.layers['B'] < 1), 1, cl_adata.layers['B'].round())
        cl_adata.layers['state'] = cl_adata.layers['A'] + cl_adata.layers['B']
        cl_adata.layers['state'] = np.where((cl_adata.layers['state'] > 0) & (cl_adata.layers['state'] < 1), 1, cl_adata.layers['state'].round())

    cl_adata.layers['A'] = cl_adata.layers['A'].round()
    cl_adata.layers['B'] = cl_adata.layers['B'].round()
    cl_adata.layers['state'] = cl_adata.layers['state'].round()

    # Add arm, telomere and centromere annotations
    mmdlp.cnevents.annotate_bins(cl_adata)

    # Sorted order required for several downstream steps
    adata = adata[:, adata.var.sort_values(['chr', 'start']).index].copy()
    cl_adata = cl_adata[:, cl_adata.var.sort_values(['chr', 'start']).index].copy()

    var_columns = [
        'chr', 'start', 'end', 'arm',
        'p_telomere', 'q_telomere',
        'p_centromere', 'q_centromere',
        'germline_A', 'germline_B', 'germline_state',
    ]

    allele_layers = ['state', 'A', 'B']

    # Save the clustered anndata
    cl_adata.write_h5ad(output_cluster_adata_filename)

    # Classify events different between each cell and clone
    events = []
    for cluster_id in cl_adata.obs.index:
        cluster_data = scgenome.tl.get_obs_data(
            cl_adata[:, cl_adata.var['has_allele_cn']],
            cluster_id, var_columns=var_columns, layer_names=['state', 'A', 'B', 'copy', 'alleleA', 'alleleB', 'totalcounts'])

        cluster_cells = adata.obs[adata.obs[cluster_col] == cluster_id].index
        for obs_id in tqdm.tqdm(cluster_cells, desc=f'cluster {cluster_id}'):
            cell_data = scgenome.tl.get_obs_data(
                adata[:, adata.var['has_allele_cn']],
                obs_id, layer_names=['state', 'A', 'B', 'copy', 'alleleA', 'alleleB', 'totalcounts'],
                var_columns=['chr', 'start', 'end'])

            cell_data = cell_data.merge(
                cluster_data, on=['chr', 'start', 'end'],
                validate='1:1', suffixes=('_cell', '_cluster'))

            for layer in allele_layers:
                cell_data['cn_change'] = (
                    cell_data[f'{layer}_cell'] - cell_data[f'{layer}_cluster']).astype(int)

                for event in mmdlp.cnevents.classify_segments(cell_data):
                    event['allele'] = layer
                    event['obs_id'] = obs_id
                    event['cluster_id'] = cluster_id

                    cell_data_subset = cell_data.loc[
                        (cell_data['chr'] == event['chr']) &
                        (cell_data['start'] >= event['start']) &
                        (cell_data['end'] <= event['end'])
                    ]

                    event.update(cell_data_subset[[f'copy_cell', f'copy_cluster']].mean())
                    for layer2 in ['state', 'A', 'B']:
                        consensus = cell_data_subset[[f'{layer2}_cell', f'{layer2}_cluster']].mean().round()
                        purity = (cell_data_subset[[f'{layer2}_cell', f'{layer2}_cluster']] == consensus).mean()
                        purity.index += '_purity'
                        event.update(consensus)
                        event.update(purity)

                    for layer2 in ['alleleA', 'alleleB', 'totalcounts']:
                        event.update(cell_data_subset[[f'{layer2}_cell', f'{layer2}_cluster']].sum())

                    # Germline state is same for all bins in a chromosome, so just take the first bin in the event
                    event.update(cell_data_subset[['germline_A', 'germline_B', 'germline_state']].iloc[0])

                    events.append(event)

    events = pd.DataFrame(events)

    events['length'] = events['end'] - events['start'] + 1
    events['BAF_cell'] = events['alleleB_cell'] / events['totalcounts_cell']
    events['BAlleleRatio_cell'] = events['B_cell'] / events['state_cell']

    # Annotated where the events are generated, while the anndata is in hand. Events are
    # annotated, never dropped: consumers filter on ratio_valid_bins.
    events = mmdlp.cnevents.annotate_valid_bins(events, adata)

    # Patient provenance, so per patient outputs concatenate into a cohort table
    events['patient_id'] = adata.obs['patient_id'].iloc[0]

    mmdlp.io.to_csv(events, output_events_filename, index=False)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    compute_clone_cell_events()
