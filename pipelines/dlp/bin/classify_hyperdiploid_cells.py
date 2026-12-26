import logging
import sys

import click
import anndata as ad

import mmdlp.cnchanges
import mmdlp.cohort
import mmdlp.io


@click.command()
@click.argument('signals_filename')
@click.argument('patient_id')
@click.argument('output_filename', type=click.Path())
@click.option('--allele_specific/--no_allele_specific', default=False)
@click.option('--max_ploidy', type=float, default=3.5, show_default=True,
              help='Cells at this ploidy or above are not classified (see classify_hyperdiploid).')
def main(signals_filename, patient_id, output_filename, allele_specific, max_ploidy):
    """ Classify every cell of one patient as hyperdiploid.

    No filtering is applied: problem cells are classified along with everything else, and
    callers filter at point of use. Classification is per cell, so which cells are present
    does not affect any other cell's call. The exception is high-ploidy cells
    (``--max_ploidy``), which are never called hyperdiploid.
    """
    adata = ad.read_h5ad(signals_filename)

    adata = mmdlp.cnchanges.classify_hyperdiploid(
        adata, allele_specific=allele_specific, max_ploidy=max_ploidy)

    calls = (
        adata.obs[['patient_id'] + mmdlp.cohort.HYPERDIPLOID_COLUMNS]
            .rename_axis('cell_id').reset_index())

    logging.info(
        f'{patient_id}: {calls["is_hyperdiploid"].sum()} hyperdiploid of {len(calls)} cells')

    mmdlp.io.to_csv(calls, output_filename, index=False)


if __name__ == '__main__':
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    main()
