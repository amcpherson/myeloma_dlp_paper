import logging
import sys

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import mmdlp.cohort
import mmdlp.io


@click.command()
@click.argument('cells_filename')
@click.argument('patient_info_filename')
@click.argument('output_patient_overview', type=click.Path())
@click.argument('output_qc_plot', type=click.Path())
def main(cells_filename, patient_info_filename, output_patient_overview, output_qc_plot):
    """ Per patient overview from the merged CN heterogeneity cells.

    A genuine aggregate rather than a merge: it joins patient metadata and orders patients
    by median FGA across the whole cohort.
    """
    cell_data = pd.read_csv(cells_filename)
    patient_info = pd.read_csv(patient_info_filename)

    overview = mmdlp.cohort.summarize_cn_heterogeneity(cell_data, patient_info)

    logging.info(f'{len(cell_data)} cells over {len(overview)} patients')

    # index is written: explore_clone_cell_events.md reads back the isabl_patient_id column
    mmdlp.io.to_csv(overview, output_patient_overview, index=True)

    plot_qc(overview, output_qc_plot)


def plot_qc(overview, output_filename):
    """ The three per patient summaries the overview figure is built from.
    """
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)

    plot_data = overview.sort_values('median_fga')

    for ax, column, label in (
            (axes[0], 'median_fga', 'Median FGA'),
            (axes[1], 'fraction_hyperdiploid', 'Fraction hyperdiploid'),
            (axes[2], 'fraction_ne_mode', 'Mean fraction divergent')):
        sns.barplot(y=plot_data.index, x=plot_data[column], color='0.75', ax=ax)
        ax.set_xlabel(label)
        ax.set_ylabel('')

    sns.despine()
    fig.tight_layout()
    fig.savefig(output_filename, bbox_inches='tight', dpi=120)


if __name__ == '__main__':
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    main()
