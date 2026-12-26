"""Clone pseudobulks: per cell copy number and SNV counts aggregated to clones."""

import numpy as np

import scgenome


def aggregate_clone_cn(adata, cluster_field):
    """Clone copy number from per cell copy number.

    Total and allele copy number are the median over the clone's cells, rounded to integers;
    allele read counts are summed, giving a clone BAF with a pseudocount of 1.
    """
    cl_adata = scgenome.tl.aggregate_clusters(
        adata,
        cluster_field=cluster_field,
        agg_layers={
            'copy': np.nanmean,
            'state': np.nanmedian,
            'A': np.nanmedian,
            'B': np.nanmedian,
            'alleleA': np.nansum,
            'alleleB': np.nansum,
            'totalcounts': np.nansum,
        })

    cl_adata.layers['BAF'] = (cl_adata.layers['alleleB'] + 1) / (cl_adata.layers['totalcounts'] + 1)
    cl_adata.layers['A'] = cl_adata.layers['A'].round()
    cl_adata.layers['B'] = cl_adata.layers['B'].round()
    cl_adata.layers['state'] = cl_adata.layers['state'].round()

    return cl_adata


def aggregate_clone_snvs(snv_adata, cluster_field='reassigned'):
    """Clone SNV read counts, summed over the clone's cells, with a VAF layer."""
    clust_snv_adata = scgenome.tl.aggregate_clusters(
        snv_adata,
        agg_layers={
            'alt': 'sum',
            'ref': 'sum',
            'total': 'sum',
        },
        cluster_field=cluster_field)
    clust_snv_adata.layers['vaf'] = clust_snv_adata.layers['alt'] / clust_snv_adata.layers['total']

    return clust_snv_adata
