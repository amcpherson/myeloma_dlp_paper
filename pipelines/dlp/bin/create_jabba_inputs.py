from IPython import embed
import click
import logging
import sys
import os
import pandas as pd
import anndata as ad
import scgenome


def write_breakpoints_bedpe(breakpoints, filename):
    """
    Write a BEDPE file for the breakpoints given columns:
    prediction_id,chromosome_1,strand_1,position_1,chromosome_2,strand_2,position_2
    """
    bed = breakpoints.copy()
    bed['prediction_id'] = 'ID_' + bed['prediction_id'].astype(str)
    bed['position_1b'] = bed['position_1'] + 1
    bed['position_2b'] = bed['position_2'] + 1
    bed['quality'] = 60
    bed = bed[[
        'chromosome_1', 'position_1', 'position_1b',
        'chromosome_2', 'position_2', 'position_2b',
        'prediction_id',
        'quality',
        'strand_1', 'strand_2',
    ]]
    bed.to_csv(filename, sep='\t', index=False, header=False)


def write_copynumber_csv(adata, cluster_id, filename):
    """
    Write copy number CSV for JaBbA with columns: chr, start, end, copy_norm
    """
    data = scgenome.tl.get_obs_data(
        adata,
        cluster_id,
        var_columns=['chr', 'start', 'end'],
        layer_names=['copy']
    )
    data = data.rename(columns={'copy': 'copy_norm'})
    data = data[['chr', 'start', 'end', 'copy_norm']]
    data = data.dropna(subset=['copy_norm'])
    data.to_csv(filename, index=False)


@click.command()
@click.option('--reassigned_cna_adata', required=True, type=str,
              help='Path to reassigned CNA anndata file')
@click.option('--destruct_breakpoints', required=True, type=str,
              help='Path to destruct breakpoints CSV')
@click.option('--output_dir', required=True, type=str,
              help='Output directory for JaBbA inputs')
@click.option('--patient_id', required=True, type=str,
              help='Patient ID')
@click.option('--cluster_col', required=False, type=str, default='reassigned',
              help='Column in obs to use for clustering')
def create_jabba_inputs(reassigned_cna_adata, destruct_breakpoints, output_dir, patient_id, cluster_col):
    """
    Create JaBbA inputs for each cluster in the reassigned CNA anndata.

    Aggregates cells by cluster and outputs per cluster:
    - {cluster_id}_copynumber.csv: Copy number segments
    - {cluster_id}_breakpoints.bedpe: Breakpoints in BEDPE format
    """
    logging.info(f'Loading reassigned CNA anndata: {reassigned_cna_adata}')
    adata = ad.read_h5ad(reassigned_cna_adata)

    logging.info(f'Aggregating by cluster column: {cluster_col}')
    adata = scgenome.tl.aggregate_clusters(
        adata,
        agg_layers={
            'copy': 'mean',
            'state': 'median',
        },
        cluster_field=cluster_col,
    )

    logging.info(f'Loading destruct breakpoints: {destruct_breakpoints}')
    breakpoints = pd.read_table(
        destruct_breakpoints,
        dtype={'chromosome_1': str, 'chromosome_2': str}
    )
    n_before = len(breakpoints)
    breakpoints = breakpoints.query('num_reads >= 10')
    n_after = len(breakpoints)
    logging.info(f'Filtered breakpoints: {n_before} -> {n_after} (removed {n_before - n_after})')

    os.makedirs(output_dir, exist_ok=True)

    cluster_ids = list(adata.obs.index)
    logging.info(f'Found {len(cluster_ids)} clusters: {cluster_ids}')

    for cluster_id in cluster_ids:
        cluster_id_safe = str(cluster_id).replace('/', '_').replace(' ', '_')

        cn_filename = os.path.join(output_dir, f'{cluster_id_safe}_copynumber.csv')
        logging.info(f'Writing copy number for cluster {cluster_id} to {cn_filename}')
        write_copynumber_csv(adata, cluster_id, cn_filename)

        bp_filename = os.path.join(output_dir, f'{cluster_id_safe}_breakpoints.bedpe')
        logging.info(f'Writing breakpoints for cluster {cluster_id} to {bp_filename}')
        write_breakpoints_bedpe(breakpoints, bp_filename)

    manifest_filename = os.path.join(output_dir, 'manifest.txt')
    with open(manifest_filename, 'w') as f:
        for cluster_id in cluster_ids:
            cluster_id_safe = str(cluster_id).replace('/', '_').replace(' ', '_')
            f.write(f'{cluster_id_safe}\n')

    logging.info(f'Created manifest with {len(cluster_ids)} clusters: {manifest_filename}')


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    create_jabba_inputs()
