import logging
import sys

import click
import anndata as ad
import pandas as pd

import mmdlp.cohort
import mmdlp.io


@click.command()
@click.argument('cna_adata_filename')
@click.argument('patient_sex')
@click.argument('hyperdiploid_calls_filename')
@click.argument('output_filename', type=click.Path())
def main(cna_adata_filename, patient_sex, hyperdiploid_calls_filename, output_filename):
    """ Per cell FGA, hyperdiploidy and divergence from the modal profile, for one patient.

    No filtering is applied. Note the modal state behind fraction_ne_mode is taken over
    every cell of this patient, so which cells are present does affect it, unlike fga and
    the hyperdiploid calls.
    """
    adata = ad.read_h5ad(cna_adata_filename)
    hyperdiploid_calls = pd.read_csv(hyperdiploid_calls_filename)

    cell_data = mmdlp.cohort.compute_cn_heterogeneity(adata, patient_sex, hyperdiploid_calls)

    logging.info(f'{len(cell_data)} cells')

    mmdlp.io.to_csv(cell_data, output_filename, index=False)


if __name__ == '__main__':
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    main()
