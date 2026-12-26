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
@click.argument('cell_event_counts_filename')
@click.option('--output_outlier_cells', required=True, type=click.Path())
@click.option('--output_wgd_cells', required=True, type=click.Path())
@click.option('--output_cell_counts', required=True, type=click.Path())
@click.option('--output_qc_plot', required=True, type=click.Path())
@click.option('--outlier_min_trio_events', default=mmdlp.cohort.OUTLIER_MIN_TRIO_EVENTS, type=int)
@click.option('--wgd_min_chr_gain_events', default=mmdlp.cohort.WGD_MIN_CHR_GAIN_EVENTS, type=int)
def main(
        cell_event_counts_filename,
        output_outlier_cells,
        output_wgd_cells,
        output_cell_counts,
        output_qc_plot,
        outlier_min_trio_events,
        wgd_min_chr_gain_events,
    ):
    """ Views and summaries of the merged cell event counts.

    outlier_cells and wgd_cells are filtered views of cell_event_counts, kept as separate
    tables because filter_clone_cell_events takes them as rule inputs. cell_counts is the
    per patient denominator.
    """
    cell_event_counts = pd.read_csv(cell_event_counts_filename)

    mmdlp.io.to_csv(
        cell_event_counts[cell_event_counts['is_outlier']], output_outlier_cells, index=False)
    mmdlp.io.to_csv(
        cell_event_counts[cell_event_counts['is_wgd']], output_wgd_cells, index=False)
    mmdlp.io.to_csv(
        mmdlp.cohort.summarize_cell_counts(cell_event_counts), output_cell_counts, index=False)

    logging.info(
        f'{cell_event_counts["is_outlier"].sum()} outlier and '
        f'{cell_event_counts["is_wgd"].sum()} WGD cells of {len(cell_event_counts)} total')

    plot_qc(
        cell_event_counts, output_qc_plot,
        outlier_min_trio_events=outlier_min_trio_events,
        wgd_min_chr_gain_events=wgd_min_chr_gain_events)


def plot_qc(cell_event_counts, output_filename, outlier_min_trio_events, wgd_min_chr_gain_events):
    """ Per patient outlier and WGD fractions, and the distributions they are thresholded on.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    fractions = cell_event_counts.groupby('patient_id')[['is_outlier', 'is_wgd']].mean()
    fractions = fractions.sort_values('is_outlier', ascending=False).reset_index()
    fractions = fractions.melt(id_vars='patient_id', var_name='kind', value_name='fraction')

    sns.barplot(y='patient_id', x='fraction', hue='kind', data=fractions, ax=axes[0])
    axes[0].set_xlabel('Fraction of cells')
    axes[0].set_ylabel('')

    for ax, column, threshold in (
            (axes[1], 'n_events_trio', outlier_min_trio_events),
            (axes[2], 'n_chr_gain_events_clone_cell', wgd_min_chr_gain_events)):
        ax.hist(cell_event_counts[column], bins=50)
        ax.axvline(threshold, color='red', linestyle='--', label=f'threshold = {threshold}')
        ax.set_xlabel(column)
        ax.set_ylabel('Cells')
        ax.set_yscale('log')
        ax.legend()

    sns.despine()
    fig.tight_layout()
    fig.savefig(output_filename, bbox_inches='tight', dpi=120)


if __name__ == '__main__':
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    main()
