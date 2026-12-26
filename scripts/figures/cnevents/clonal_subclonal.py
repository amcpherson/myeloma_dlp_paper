#!/usr/bin/env python
"""Number of NDMM patients with each arm or chromosome CN event, ancestral vs clone specific.

Replaces notebooks/cn_events/cohort_clone_cn_events.md. The notebook's
exploratory plots (branch length vs event count, per chromosome and per arm
counts) are not saved to any panel and are left out.

Both input tables come from the call_clone_cn_events and
merge_clone_cn_events rules in pipelines/dlp/rules/cohort_cn_events.smk.

Writes:
    figures/cnevents/clonal_subclonal_gains.svg     Fig 3
    figures/cnevents/clonal_subclonal_losses.svg    Fig 3
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import os  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

CHROMOSOMES = [str(a) for a in range(1, 23)] + ['X']


def load_events(project_dir):
    patient_info = pd.read_csv(_common.repo_path('metadata/tables/patient_info.csv'))
    patient_info = patient_info[patient_info['stage'] == 'NDMM']
    patient_ids = patient_info['isabl_patient_id'].unique().tolist()

    cn_events_dir = os.path.join(project_dir, 'data', 'dlp', 'cn_events')

    events = pd.read_csv(os.path.join(cn_events_dir, 'cohort_clone_cn_events.csv'))
    events = events[events['patient_id'].isin(patient_ids)]

    hyperdiploidy = pd.read_csv(os.path.join(cn_events_dir, 'cohort_clone_hyperdiploidy.csv'))
    hyperdiploidy = hyperdiploidy[hyperdiploidy['patient_id'].isin(patient_ids)]

    hyperdiploidy_clonality = hyperdiploidy.query('is_hyperdiploid').groupby('patient_id')['is_root'].any().map({True: 'Ancestral', False: 'Clone specific'}).rename('Clonality').reset_index()

    return events, hyperdiploidy_clonality


def count_patients_per_event(events):
    """Patients with each arm or whole chromosome event, split by ancestral vs clone specific."""
    # Allele specific and omit segments and events on y
    plot_data = events[
        (events['chr'].isin(CHROMOSOMES)) &
        (events['allele'] != 'state') &
        (events['region'] != 'segment')
    ]

    plot_data = (
        plot_data
            .drop_duplicates(['patient_id', 'chr', 'region', 'kind', 'is_root'])
            .groupby(['patient_id', 'chr', 'region', 'kind', 'is_root'])
            .size().rename('count').reset_index())

    plot_data['count'] = plot_data['count'].clip(upper=1)

    plot_data = plot_data.groupby(['chr', 'region', 'kind', 'is_root'])['count'].sum().reset_index().sort_values('count', ascending=False)
    plot_data['event_name'] = plot_data['chr']
    plot_data.loc[plot_data['region'] == 'p-arm', 'event_name'] += 'p'
    plot_data.loc[plot_data['region'] == 'q-arm', 'event_name'] += 'q'

    plot_data['Clonality'] = plot_data['is_root'].map({True: 'Ancestral', False: 'Clone specific'})

    return plot_data


def plot_gains(plot_data, hyperdiploidy_clonality):
    # Gains, with hyperdiploidy as one more event
    plot_data2 = plot_data.query('kind == "gain"')
    plot_data2 = pd.concat([
        plot_data2,
        hyperdiploidy_clonality
            .groupby('Clonality').size().rename('count').reset_index().assign(event_name='Hy')])
    plot_data2 = plot_data2[['event_name', 'Clonality', 'count']]

    # Order by event name total count
    event_name_order = plot_data2.groupby('event_name')['count'].sum().sort_values(ascending=False).index[:15]

    fig = plt.figure(figsize=(6, 3))
    ax = plt.gca()
    plot_data2.set_index(['event_name', 'Clonality'])['count'].unstack(fill_value=0).loc[event_name_order].plot.bar(
        ax=ax, stacked=True, color={'Ancestral': '#d93838', 'Clone specific': "#e6beaf"}, width=0.8, edgecolor='k', linewidth=0)
    ax.tick_params(axis='x', labelrotation=0)
    sns.despine(ax=ax)
    sns.move_legend(ax, loc='upper right', bbox_to_anchor=(1, 1), ncols=1, markerscale=1, frameon=False)
    ax.set_xlabel('CN gain event')
    ax.set_ylabel('Num.\npatients', rotation=0, ha='right', va='center')

    _common.savefig(fig, 'figures/cnevents/clonal_subclonal_gains.svg', bbox_inches='tight')


def plot_losses(plot_data):
    plot_data2 = plot_data.query('kind == "loss"')

    # Order by event name total count
    event_name_order = plot_data2.groupby('event_name')['count'].sum().sort_values(ascending=False).index[:10]

    fig = plt.figure(figsize=(3.75, 3))
    ax = plt.gca()
    plot_data2.set_index(['event_name', 'Clonality'])['count'].unstack(fill_value=0).loc[event_name_order].plot.bar(
        ax=ax, stacked=True, color={'Ancestral': '#383dd9', 'Clone specific': "#a8bde6"}, width=0.8, edgecolor='k', linewidth=0)
    ax.tick_params(axis='x', labelrotation=0)
    sns.despine(ax=ax)
    sns.move_legend(ax, loc='upper right', bbox_to_anchor=(1, 1), ncols=1, markerscale=1, frameon=False)
    ax.set_xlabel('CN loss event')
    ax.set_ylabel('Num.\npatients', rotation=0, ha='right', va='center')

    _common.savefig(fig, 'figures/cnevents/clonal_subclonal_losses.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])

    events, hyperdiploidy_clonality = load_events(_common.project_dir())
    plot_data = count_patients_per_event(events)

    plot_gains(plot_data, hyperdiploidy_clonality)
    plot_losses(plot_data)


if __name__ == '__main__':
    main()
