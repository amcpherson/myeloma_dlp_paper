import logging
import sys

import click
import anndata as ad
import pandas as pd

import mmdlp.cohort
import mmdlp.io


@click.command()
@click.argument('signals_filename')
@click.argument('clone_cell_events_filename')
@click.argument('trio_events_filename')
@click.argument('patient_id')
@click.argument('output_filename', type=click.Path())
@click.option('--min_event_length', default=mmdlp.cohort.MIN_EVENT_LENGTH, type=int)
@click.option('--outlier_min_trio_events', default=mmdlp.cohort.OUTLIER_MIN_TRIO_EVENTS, type=int)
@click.option('--wgd_min_chr_gain_events', default=mmdlp.cohort.WGD_MIN_CHR_GAIN_EVENTS, type=int)
def main(
        signals_filename,
        clone_cell_events_filename,
        trio_events_filename,
        patient_id,
        output_filename,
        min_event_length,
        outlier_min_trio_events,
        wgd_min_chr_gain_events,
    ):
    """ Count chromosome and arm events per cell, and flag outlier and WGD cells.

    The anndata supplies the cell universe, so the table is complete at creation: cells
    with no events are present with counts of zero rather than being absent. Counts are per
    cell, so excluding a cell later cannot change any other cell's counts or flags, and no
    filtering is applied here.
    """
    adata = ad.read_h5ad(signals_filename)

    cell_info = mmdlp.cohort.list_cells(adata)

    clone_cell_events = mmdlp.cohort.filter_events(
        pd.read_csv(clone_cell_events_filename, low_memory=False, dtype={'chr': str}),
        min_event_length=min_event_length)
    trio_events = mmdlp.cohort.filter_events(
        pd.read_csv(trio_events_filename, low_memory=False, dtype={'chr': str}),
        min_event_length=min_event_length)

    cell_event_counts = mmdlp.cohort.compute_cell_event_counts(
        cell_info,
        clone_cell_events,
        trio_events,
        outlier_min_trio_events=outlier_min_trio_events,
        wgd_min_chr_gain_events=wgd_min_chr_gain_events,
    )

    logging.info(
        f'{patient_id}: {cell_event_counts["is_outlier"].sum()} outlier and '
        f'{cell_event_counts["is_wgd"].sum()} WGD of {len(cell_event_counts)} cells')

    mmdlp.io.to_csv(cell_event_counts, output_filename, index=False)


if __name__ == '__main__':
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    main()
