#!/usr/bin/env python
"""Number of patients with each arm or chromosome event on both alleles, clone or cell specific.

Replaces notebooks/cn_events/cohort_multi_allele_events.md.

Clone events come from cohort_clone_cn_events.csv (merge_clone_cn_events in
pipelines/dlp/rules/cohort_cn_events.smk), cell specific events from the
per-patient filtered_events tables (filter_clone_cell_events).

Writes:
    figures/multiallele/cohort_multi_allele_events.svg      Fig 5
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import warnings  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

CHROMOSOMES = [str(a) for a in range(1, 23)] + ['X']


def load_events(project_dir):
    """Allele specific clone and cell specific events of every patient."""
    patient_info = pd.read_csv(_common.repo_path('metadata/tables/patient_info.csv'))
    patient_ids = patient_info['isabl_patient_id'].unique().tolist()

    clone_cn_events = pd.read_csv(f'{project_dir}/data/dlp/cn_events/cohort_clone_cn_events.csv')
    clone_cn_events = clone_cn_events[clone_cn_events['allele'] != 'state']

    clone_cell_events = []

    for patient_id in patient_ids:
        events_filename = f'{project_dir}/data/dlp/clone_cell_events/filtered_events_{patient_id}.csv.gz'
        patient_events = pd.read_csv(events_filename, low_memory=False, dtype={'chr': str}).assign(patient_id=patient_id)

        clone_cell_events.append(patient_events)

    clone_cell_events = pd.concat(clone_cell_events)

    clone_cell_events['is_diff_A'] = clone_cell_events['A_cell'] != clone_cell_events['A_cluster']
    clone_cell_events['is_diff_B'] = clone_cell_events['B_cell'] != clone_cell_events['B_cluster']
    clone_cell_events['is_diff_AB'] = clone_cell_events['is_diff_A'] & clone_cell_events['is_diff_B']

    # Total CN events are kept only when one allele changed, and assigned to that allele
    clone_cell_events = clone_cell_events[
        (clone_cell_events['allele'] != 'state') |
        (~clone_cell_events['is_diff_AB'])
    ]

    clone_cell_events.loc[
        (clone_cell_events['allele'] == 'state') &
        (clone_cell_events['is_diff_A']),
        'allele'
    ] = 'A'

    clone_cell_events.loc[
        (clone_cell_events['allele'] == 'state') &
        (clone_cell_events['is_diff_B']),
        'allele'
    ] = 'B'

    return pd.concat([clone_cn_events, clone_cell_events])


def find_multi_allele(events):
    """Patient, chromosome, region and kind with events on more than one allele."""
    region_types = ['chromosome', 'p-arm', 'q-arm']
    event_kinds = ['gain', 'loss']

    multi_allele = []

    for region in region_types:
        for kind in event_kinds:
            subset = events[(events['region'] == region) & (events['kind'] == kind) & (events['chr'].isin(CHROMOSOMES))]
            grouped = subset.groupby(['patient_id', 'chr', 'allele']).size().rename('num_events').unstack()
            grouped = grouped > 0
            grouped = grouped[grouped.sum(axis=1) > 1].reset_index()
            grouped['region'] = region
            grouped['kind'] = kind
            multi_allele.append(grouped)

    multi_allele = pd.concat(multi_allele, ignore_index=True)

    multi_allele['event_name'] = multi_allele['kind'].map({'gain': '+', 'loss': '-'})
    multi_allele['event_name'] += multi_allele['chr']
    multi_allele.loc[multi_allele['region'] == 'p-arm', 'event_name'] += 'p'
    multi_allele.loc[multi_allele['region'] == 'q-arm', 'event_name'] += 'q'

    return multi_allele


def plot_cohort_multi_allele(multi_allele):
    plot_data = multi_allele.copy()

    plot_data2 = plot_data[
        ~((plot_data['region'] == 'chromosome') & (plot_data['kind'] == 'gain'))]

    plot_data2 = plot_data2.groupby(['event_name', 'kind']).size().rename('count').reset_index()

    plot_data2 = plot_data2[plot_data2['count'] > 1]

    # Order by event name total count
    event_name_order = plot_data2.set_index('event_name')['count'].sort_values(ascending=False).index

    fig = plt.figure(figsize=(6, 3))
    ax = sns.barplot(
        data=plot_data2, x='event_name', y='count', hue='kind',
        palette={'gain': '#d93838', 'loss': '#383dd9'}, edgecolor='k',
        dodge=False, order=event_name_order, linewidth=0)
    ax.set_xlabel('Copy number event')
    ax.set_ylabel('Num.\nmulti-allele\npatients', ha='right', va='center', rotation=0, labelpad=10)
    sns.despine(ax=ax)
    sns.move_legend(ax, loc='upper right', bbox_to_anchor=(1, 1), ncols=1, markerscale=1, frameon=False)

    _common.savefig(fig, 'figures/multiallele/cohort_multi_allele_events.svg')


def main():
    _common.setup(__doc__.split('\n\n')[0])
    multi_allele = find_multi_allele(load_events(_common.project_dir()))
    plot_cohort_multi_allele(multi_allele)


if __name__ == '__main__':
    main()
