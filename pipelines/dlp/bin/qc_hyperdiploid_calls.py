import logging
import sys

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import mmdlp.cohort


@click.command()
@click.argument('hyperdiploid_calls_filename')
@click.argument('output_qc_plot', type=click.Path())
def main(hyperdiploid_calls_filename, output_qc_plot):
    """ QC the merged hyperdiploid calls.

    Covers every cell called, matching the table: this is QC of what was produced, not of
    an analysis population. Exclusions are a point of use decision, so applying them here
    would mean taking an annotation file as an input.
    """
    calls = pd.read_csv(hyperdiploid_calls_filename)

    counts = mmdlp.cohort.summarize_hyperdiploid_cells(calls)

    logging.info(
        f'{len(calls)} cells over {calls["patient_id"].nunique()} patients, '
        f'{calls["is_hyperdiploid"].sum()} hyperdiploid')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    plot_data = counts.sort_values('hyperdiploid_fraction', ascending=False)

    sns.barplot(y='patient_id', x='hyperdiploid_fraction', data=plot_data, color='0.75', ax=axes[0])
    axes[0].set_xlabel('Fraction of hyperdiploid cells (all cells called)')
    axes[0].set_ylabel('')

    axes[1].scatter(plot_data['cell_count'], plot_data['hyperdiploid_fraction'], s=25)
    axes[1].set_xlabel('Cells called')
    axes[1].set_ylabel('Fraction of hyperdiploid cells')
    axes[1].set_xscale('log')

    sns.despine()
    fig.tight_layout()
    fig.savefig(output_qc_plot, bbox_inches='tight', dpi=120)


if __name__ == '__main__':
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    main()
