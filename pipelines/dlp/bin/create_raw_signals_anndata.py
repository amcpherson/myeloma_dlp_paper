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


@click.command()
@click.argument('hscn_filename')
@click.argument('adata_filename')
def create_signals_anndata(
        hscn_filename,
        adata_filename,
    ):

    hscn_dtype = {
        'cell_id': 'category',
        'chr': 'category',
        'state_AS_phased': 'category',
        'state_AS': 'category',
        'phase': 'category',
        'state_phase': 'category',
    }

    hscn = pd.read_csv(hscn_filename, dtype=hscn_dtype)

    # KLUDGE, this will be dropped
    X_column = 'totalcounts'

    layers_columns = [
        'totalcounts',
        'alleleA',
        'alleleB',
        'BAF',
        'A',
        'B',
    ]

    bin_metrics_columns = [
        'chr',
        'start',
        'end',
    ]

    bin_metrics_data = hscn[bin_metrics_columns].drop_duplicates()
    cell_metrics_data = hscn[['cell_id']].drop_duplicates()

    # Create anndata from signals input
    adata = scgenome.pp.create_cn_anndata(
        hscn,
        X_column=X_column,
        layers_columns=layers_columns,
        cell_metrics_data=cell_metrics_data,
        bin_metrics_data=bin_metrics_data,
    )

    adata.write(adata_filename)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    create_signals_anndata()

