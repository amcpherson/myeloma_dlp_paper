import logging
import sys

import click
import anndata as ad
import Bio.Phylo

import mmdlp.cohort
import mmdlp.io


@click.command()
@click.argument('cna_adata_filename')
@click.argument('tree_filename')
@click.argument('patient_sex')
@click.argument('patient_id')
@click.argument('output_events_filename', type=click.Path())
@click.argument('output_hyperdiploidy_filename', type=click.Path())
def main(
        cna_adata_filename,
        tree_filename,
        patient_sex,
        patient_id,
        output_events_filename,
        output_hyperdiploidy_filename,
    ):
    """ Call copy number events on each clone of one patient.

    Cells are aggregated into clones, ancestral reconstruction is run over the pyro
    reclustered tree, and events are called on the reconstruction.
    """
    adata = ad.read_h5ad(cna_adata_filename)
    tree = Bio.Phylo.read(tree_filename, 'newick')

    events, hyperdiploidy = mmdlp.cohort.call_clone_cn_events(
        adata, tree, patient_sex, patient_id)

    logging.info(f'{patient_id}: {len(events)} events over {len(hyperdiploidy)} clones')

    mmdlp.io.to_csv(events, output_events_filename, index=False)
    mmdlp.io.to_csv(hyperdiploidy, output_hyperdiploidy_filename, index=False)


if __name__ == '__main__':
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    main()
