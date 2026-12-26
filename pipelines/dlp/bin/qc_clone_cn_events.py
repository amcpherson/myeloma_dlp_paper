import logging
import sys

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


@click.command()
@click.argument('events_filename')
@click.argument('hyperdiploidy_filename')
@click.argument('output_qc_plot', type=click.Path())
def main(events_filename, hyperdiploidy_filename, output_qc_plot):
    """ QC the merged clone level CN events.
    """
    events = pd.read_csv(events_filename)
    hyperdiploidy = pd.read_csv(hyperdiploidy_filename)

    logging.info(
        f'{len(events)} events over {len(hyperdiploidy)} clones '
        f'from {events["patient_id"].nunique()} patients')

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    counts = events.groupby('patient_id').size().sort_values(ascending=False)
    sns.barplot(y=counts.index, x=counts.values, color='0.75', ax=axes[0])
    axes[0].set_xlabel('CN events called')
    axes[0].set_ylabel('')

    kinds = events.groupby(['region', 'kind'], observed=True).size().unstack(fill_value=0)
    kinds.plot.barh(stacked=True, ax=axes[1])
    axes[1].set_xlabel('Events')
    axes[1].set_ylabel('')

    node_type = hyperdiploidy.assign(
        node=lambda df: df[['is_root', 'is_internal', 'is_cell']].idxmax(axis=1))
    summary = node_type.groupby(['node', 'is_hyperdiploid'], observed=True).size().unstack(fill_value=0)
    summary.plot.bar(stacked=True, ax=axes[2])
    axes[2].set_ylabel('Clones')
    axes[2].set_xlabel('')
    axes[2].tick_params(axis='x', rotation=0)

    sns.despine()
    fig.tight_layout()
    fig.savefig(output_qc_plot, bbox_inches='tight', dpi=120)


if __name__ == '__main__':
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    main()
