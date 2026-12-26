#!/usr/bin/env python
"""Ancestral and clone specific MEDICC2 CN events per patient, by region and by overlap with events on the same lineage.

Replaces the panel part of notebooks/cn_events/overlapping_clone_events.md.
The notebook's other figures (clone CN matrices, MAYO_004 tree, overlap trees,
outcome comparisons) are not panels and are left out.

Clone level MEDICC2 output comes from the medicc_clusters rules, in
data/dlp/medicc2_clusters. Only NDMM and RRMM patients are shown: the panel goes with the
comparison of progressing and non-progressing myeloma.

Writes:
    figures/cnevents/overlapping_clone_event_counts.svg     Supp Fig 9B
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import os  # noqa: E402
import warnings  # noqa: E402

import Bio.Phylo  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import mmdlp.dataload  # noqa: E402
import mmdlp.cnevents  # noqa: E402
import mmdlp.cohort  # noqa: E402
from mmdlp.cnevents import is_centromeric_change, is_telomeric_change  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

REGION_ORDER = ['chromosome', 'arm', 'segment']

# Disease stages shown in the panel; the precursor patients (SMM, MGUS) are left out
STAGES = ['NDMM', 'RRMM']


def load_patient_info():
    patient_info = mmdlp.cohort.read_patient_info(str(_common.REPO_DIR), clinical_columns=['outcomes', 'PFS_time', 'PFS_code'])

    return patient_info


def classify_region(
        data,
        chrom,
        start,
        end,
        chrom_threshold=0.9,
        arm_threshold=0.9,
        telomere_threshold=0.9,
        centromere_threshold=0.9,
    ):
    """ Classify a specified region using the same logic as classify_longest_segment

    Unlike classify_longest_segment, the region is specified explicitly by chrom,
    start and end rather than derived from CN changes, so the returned event does
    not include a 'kind' (gain/loss) field.

    Parameters
    ----------
    data : DataFrame
        DataFrame of annotated bins as produced by annotate_bins, with columns
        'chr', 'start', 'end', 'arm', 'p_telomere', 'q_telomere', 'p_centromere'
        and 'q_centromere'
    chrom : str
        Chromosome of the region to classify
    start : int
        Start of the region to classify
    end : int
        End of the region to classify
    chrom_threshold : float, optional
        Threshold for whole chromosome change, by default 0.9
    arm_threshold : float, optional
        Threshold for chromosome arm change, by default 0.9
    telomere_threshold : float, optional
        Threshold for telomeric change, by default 0.9
    centromere_threshold : float, optional
        Threshold for centromeric change, by default 0.9

    Returns
    -------
    change : dict
        Dictionary of change information in the same format as classify_longest_segment
        (without the 'kind' field), or None if no bins fall within the region
    """

    chrom_data = data[data['chr'] == chrom]
    assert chrom_data['start'].is_monotonic_increasing
    chrom_data = chrom_data.set_index(['start', 'end'])

    # Bins contained within the specified region, in place of an is_change mask
    in_region = pd.Series((
        (chrom_data.index.get_level_values('start') >= start) &
        (chrom_data.index.get_level_values('end') <= end)), index=chrom_data.index)

    if not in_region.any():
        return None

    chrom_start = chrom_data.index.get_level_values('start').min()
    chrom_end = chrom_data.index.get_level_values('end').max()
    p_arm_end = chrom_data.query('arm == "p"').index.get_level_values('end').max()
    q_arm_start = chrom_data.query('arm == "q"').index.get_level_values('start').min()

    # Whole chromosome
    if in_region.mean() > chrom_threshold:
        return {
            'start': chrom_start,
            'end': chrom_end,
            'region': 'chromosome',
            'centromere': True,
            'telomere': True,
            'p_overlap': True,
            'q_overlap': True,
        }

    # P arm
    if in_region[chrom_data['arm'] == 'p'].mean() > arm_threshold:
        is_centromeric, q_centromere_end = is_centromeric_change('q', chrom_data, in_region, centromere_threshold)
        if is_centromeric:
            region_end = q_centromere_end
            centromere = True
        else:
            region_end = p_arm_end
            centromere = False

        return {
            'start': chrom_start,
            'end': region_end,
            'region': 'p-arm',
            'centromere': centromere,
            'telomere': True,
            'p_overlap': True,
            'q_overlap': False,
        }

    # Q arm
    if in_region[chrom_data['arm'] == 'q'].mean() > arm_threshold:
        is_centromeric, p_centromere_start = is_centromeric_change('p', chrom_data, in_region, centromere_threshold)
        if is_centromeric:
            region_start = p_centromere_start
            centromere = True
        else:
            region_start = q_arm_start
            centromere = False

        return {
            'start': region_start,
            'end': chrom_end,
            'region': 'q-arm',
            'centromere': centromere,
            'telomere': True,
            'p_overlap': False,
            'q_overlap': True,
        }

    # Segment
    p_centromere, _ = is_centromeric_change('p', chrom_data, in_region, centromere_threshold)
    q_centromere, _ = is_centromeric_change('q', chrom_data, in_region, centromere_threshold)
    p_telomere, _ = is_telomeric_change('p', chrom_data, in_region, telomere_threshold)
    q_telomere, _ = is_telomeric_change('q', chrom_data, in_region, telomere_threshold)

    return {
        'start': start,
        'end': end,
        'region': 'segment',
        'centromere': p_centromere and q_centromere,
        'telomere': p_telomere or q_telomere,
        'p_overlap': in_region[chrom_data['arm'] == 'p'].sum() > 0,
        'q_overlap': in_region[chrom_data['arm'] == 'q'].sum() > 0,
    }


def patient_events(project_dir, repo_dir, medicc2_clusters_dir, patient_id):
    """MEDICC2 events of one patient with region class and lineage overlap, or None without a tree.

    An event is overlapping if another event on the same chromosome overlaps it, in the
    same clade or an ancestor.
    """
    tree_filename = f'{medicc2_clusters_dir}/medicc2/output/{patient_id}/{patient_id}_final_tree.new'

    if not os.path.exists(tree_filename):
        print(f'No tree file for {patient_id}, skipping.')
        return None

    tree = Bio.Phylo.read(tree_filename, 'newick')
    tree.prune('diploid')
    if tree.find_any(name='dummy') is not None:
        tree.prune('dummy')

    paths = {}
    for clade in tree.find_clades():
        paths[clade.name] = [tree.clade.name] + [c.name for c in tree.get_path(clade)]

    cn_events = pd.read_csv(
        f'{medicc2_clusters_dir}/medicc2/output/{patient_id}/{patient_id}_copynumber_events_df.tsv',
        sep='\t').sort_values(['chrom', 'start', 'allele'])
    cn_events['event_id'] = range(len(cn_events))
    cn_events['clade'] = cn_events['sample_id']
    cn_events['root_clade'] = tree.clade.name

    patient_data = mmdlp.dataload.load_patient_data(project_dir, repo_dir, patient_id)
    adata = patient_data['adata']
    mmdlp.cnevents.annotate_bins(adata)

    cn_events['region'] = ''
    cn_events['n_other_events'] = 0
    for idx, row in cn_events.iterrows():
        classify_info = classify_region(
            adata.var[adata.var['has_allele_cn']],
            row['chrom'].replace('chr', ''),
            row['start'],
            row['end'],
        )

        other_events = cn_events[
            (cn_events['chrom'] == row['chrom']) &
            (cn_events['start'] <= row['end']) &
            (cn_events['end'] >= row['start']) &
            (cn_events['event_id'] != row['event_id']) &
            (cn_events['clade'].isin(paths[row['clade']]))
        ]
        cn_events.loc[idx, 'n_other_events'] = len(other_events)
        cn_events.loc[idx, 'region'] = classify_info['region'] if classify_info is not None else ''

    cn_events['is_overlapping'] = cn_events['n_other_events'] > 0

    return cn_events.assign(patient_id=patient_id)


def load_all_events(project_dir, patient_ids):
    repo_dir = str(_common.REPO_DIR) + '/'

    # clone level medicc2 output, produced by the medicc_clusters rules
    medicc2_clusters_dir = f'{project_dir}/data/dlp/medicc2_clusters'

    all_events = []
    for patient_id in patient_ids:
        cn_events = patient_events(project_dir, repo_dir, medicc2_clusters_dir, patient_id)
        if cn_events is not None:
            all_events.append(cn_events)

    all_events = pd.concat(all_events, ignore_index=True)

    all_events['is_ancestral'] = all_events['clade'] == all_events['root_clade']
    all_events['region_simplified'] = all_events['region'].str.replace('q-', '').str.replace('p-', '')

    return all_events


def plot_overlapping_clone_event_counts(all_events, patient_ids):
    # Paired palette: each region gets a light (non-overlapping) / dark (overlapping) pair
    paired = sns.color_palette('Paired', 2 * len(REGION_ORDER))
    combo_palette = {}
    for i, region in enumerate(REGION_ORDER):
        combo_palette[(region, False)] = paired[2 * i]
        combo_palette[(region, True)] = paired[2 * i + 1]

    bar_width = 0.4
    # left bar = non-overlapping, right bar = overlapping
    offsets = {False: -bar_width / 2, True: bar_width / 2}

    row_specs = [
        (True, 'Ancestral'),
        (False, 'Clone specific'),
    ]

    # Consistent patient ordering across both rows. Patients without events stay on the
    # axis, sorted last.
    region_counts_all = (
        all_events
            .groupby(['patient_id', 'is_overlapping', 'region_simplified'])
            .size()
            .unstack('region_simplified', fill_value=0)
            .reindex(columns=REGION_ORDER, fill_value=0))
    patient_order = (
        region_counts_all.groupby('patient_id').sum().sum(axis=1)
            .reindex(patient_ids)
            .sort_values(ascending=False).index.tolist())

    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)

    for ax, (is_ancestral, row_label) in zip(axes, row_specs):
        region_counts = (
            all_events[all_events['is_ancestral'] == is_ancestral]
                .groupby(['patient_id', 'is_overlapping', 'region_simplified'])
                .size()
                .unstack('region_simplified', fill_value=0)
                .reindex(columns=REGION_ORDER, fill_value=0))

        for i, pid in enumerate(patient_order):
            for is_overlapping, offset in offsets.items():
                if (pid, is_overlapping) not in region_counts.index:
                    continue
                heights = region_counts.loc[(pid, is_overlapping)]
                bottom = 0
                for region in REGION_ORDER:
                    ax.bar(
                        i + offset, heights[region], bar_width, bottom=bottom,
                        color=combo_palette[(region, is_overlapping)],
                        edgecolor='white', linewidth=0.3)
                    bottom += heights[region]

        sns.despine(ax=ax)
        ax.set_ylabel('Number of CN events')
        ax.set_title(row_label)

    axes[-1].set_xticks(range(len(patient_order)))
    axes[-1].set_xticklabels(patient_order, rotation=90)
    axes[-1].set_xlabel('')
    axes[-1].set_xlim(-0.5, len(patient_order) - 0.5)

    combo_handles = [
        Patch(
            facecolor=combo_palette[(region, is_overlapping)],
            label=f'{"Compound" if is_overlapping else "Non-compound"} {region}')
        for is_overlapping in [False, True] for region in REGION_ORDER
    ]
    axes[0].legend(
        handles=combo_handles, title='Region / overlap', frameon=False,
        bbox_to_anchor=(1.02, 1.2), loc='upper left')

    plt.tight_layout()

    _common.savefig(fig, 'figures/cnevents/overlapping_clone_event_counts.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])

    patient_info = load_patient_info()
    patient_ids = patient_info.loc[patient_info['stage'].isin(STAGES), 'patient_id'].values

    all_events = load_all_events(_common.project_dir(), patient_ids)
    plot_overlapping_clone_event_counts(all_events, patient_ids)


if __name__ == '__main__':
    main()
