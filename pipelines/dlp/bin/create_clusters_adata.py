import click
import numpy as np
import anndata as ad

import scgenome

import mmdlp.annotation


@click.command()
@click.argument('cna_adata_filename')
@click.argument('snv_adata_filename')
@click.argument('patient_sex')
@click.argument('output_filename', type=click.Path())
def main(cna_adata_filename, snv_adata_filename, patient_sex, output_filename):
    adata = ad.read_h5ad(cna_adata_filename)
    adata = mmdlp.annotation.add_germline_states(adata, patient_sex)

    # annotate CN bins that contain SNVs, required downstream by mspcf.py
    snv_adata = ad.read_h5ad(snv_adata_filename)
    adata.var['include_snv'] = False
    snv_df = snv_adata.var[['cn_bin', 'include_snv']].drop_duplicates()
    adata.var.loc[snv_df.cn_bin, 'include_snv'] = snv_df.include_snv.values

    cluster_col = 'reassigned' if 'reassigned' in adata.obs.columns else 'phertilizer_cluster'

    adata_clusters = scgenome.tl.aggregate_clusters(
        adata,
        agg_layers={
            'copy': np.nanmean,
            'state': np.nanmedian,
            'A': np.nanmedian,
            'B': np.nanmedian,
            'alleleA': np.nansum,
            'alleleB': np.nansum,
            'totalcounts': np.nansum,
        },
        cluster_field=cluster_col)
    adata_clusters.obs.index = 'clone_' + adata_clusters.obs.index
    adata_clusters.layers['BAF'] = (adata_clusters.layers['alleleB'] + 1) / (adata_clusters.layers['totalcounts'] + 1)
    adata_clusters.layers['A'] = adata_clusters.layers['A'].round()
    adata_clusters.layers['B'] = adata_clusters.layers['B'].round()
    adata_clusters.layers['state'] = adata_clusters.layers['state'].round()
    adata_clusters = adata_clusters[adata_clusters.obs['cluster_size'] > 1].copy()

    adata_clusters.write_h5ad(output_filename)


if __name__ == '__main__':
    main()
