import click
import logging
import sys
import yaml
import anndata as ad
import numpy as np
import mmdlp.io


def convert_numpy_to_list(d):
    if isinstance(d, dict):
        return {k: convert_numpy_to_list(v) for k, v in d.items()}
    elif isinstance(d, (list, tuple)):
        return type(d)(convert_numpy_to_list(v) for v in d)
    elif isinstance(d, np.ndarray):
        return d.tolist()
    elif isinstance(d, (np.integer, np.floating, np.bool_)):
        return d.item()
    else:
        return d


@click.command()
@click.argument('adata_filename')
@click.argument('csvs_prefix')
def write_anndata_csvs(
        adata_filename,
        csvs_prefix,
    ):

    adata = ad.read_h5ad(adata_filename)

    mmdlp.io.to_csv(adata.obs, f'{csvs_prefix}_obs.csv.gz', index=True)
    mmdlp.io.to_csv(adata.var, f'{csvs_prefix}_var.csv.gz', index=True)
    if adata.X is not None:
        mmdlp.io.to_csv(adata.to_df(), f'{csvs_prefix}_X.csv.gz', index=True)
    for layer in adata.layers:
        mmdlp.io.to_csv(adata.to_df(layer), f'{csvs_prefix}_layer_{layer}.csv.gz', index=True)
    with open(f'{csvs_prefix}_uns.yaml', 'w') as f:
        yaml.safe_dump(convert_numpy_to_list(adata.uns), f)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    write_anndata_csvs()

