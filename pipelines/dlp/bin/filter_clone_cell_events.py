
import sys
import logging

import click
import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
import mmdlp.io


@click.command()
@click.argument('adata_filename')
@click.argument('events_filename')
@click.argument('problematic_cells_filename')
@click.argument('outlier_cells_filename')
@click.argument('wgd_cells_filename')
@click.argument('output_filtered_events_filename')
@click.argument('output_merged_events_filename')
def filter_clone_cell_events(
        adata_filename,
        events_filename,
        problematic_cells_filename,
        outlier_cells_filename,
        wgd_cells_filename,
        output_filtered_events_filename,
        output_merged_events_filename,
    ):

    adata = ad.read_h5ad(adata_filename)
    events = pd.read_csv(events_filename)
    problematic_cells = pd.read_csv(problematic_cells_filename)
    outlier_cells = pd.read_csv(outlier_cells_filename)
    wgd_cells = pd.read_csv(wgd_cells_filename)

    # Filter events that are too small
    events = events.query('length > 15_000_000')

    # Filter events that are in problematic cells, outlier cells, or WGD cells
    events = events[
        (~events['obs_id'].isin(problematic_cells['cell_id'].values)) &
        (~events['obs_id'].isin(outlier_cells['cell_id'].values)) &
        (~events['obs_id'].isin(wgd_cells['cell_id'].values))
    ]

    # Overlaps with an event happening at the clone level
    events['is_overlapping'] = ~(
        (events['state_cluster'] == events['germline_state']) &
        (events['A_cluster'] == events['germline_A']) &
        (events['B_cluster'] == events['germline_B']))

    # Give each event a unique name
    events['name'] = events.apply(
        lambda row: '{idx}:{chr}:{start}-{end}:{kind}:{allele}'.format(idx=row.name, **row), axis=1)

    # Filter events with too small a fraction of valid bins. ratio_valid_bins is annotated
    # upstream by compute_clone_cell_events.
    events = events.query('ratio_valid_bins > 0.5')

    allele_specific = events[events['allele'] != 'state'].copy()
    total_cn = events[events['allele'] == 'state'].copy()

    # Indentify overlaps between allele specific and total copy number events
    as_overlap_data = []
    for (chr, obs_id), as_events in allele_specific.groupby(['chr', 'obs_id']):
        tcn_events = total_cn[
            (total_cn['chr'] == chr) &
            (total_cn['obs_id'] == obs_id)
        ]
        if tcn_events.empty:
            continue
        for as_idx, as_row in as_events.iterrows():
            for tcn_idx, tcn_row in tcn_events.iterrows():
                overlap = max(0, min(as_row['end'], tcn_row['end']) - max(as_row['start'], tcn_row['start']) + 1)
                if overlap == 0:
                    continue
                fraction_overlapped = overlap / as_row['length']
                as_overlap_data.append({
                    'chr': chr,
                    'obs_id': obs_id,
                    'allele': as_row['allele'],
                    'as_idx': as_idx,
                    'tcn_idx': tcn_idx,
                    'as_start': as_row['start'],
                    'as_end': as_row['end'],
                    'as_length': as_row['length'],
                    'tcn_start': tcn_row['start'],
                    'tcn_end': tcn_row['end'],
                    'tcn_length': tcn_row['length'],
                    'overlap_length': overlap,
                    'fraction_overlapped': fraction_overlapped,
                    'relationship': 'contained' if fraction_overlapped >= 1.0 else 'overlapping',
                })

    as_overlap_data = pd.DataFrame(as_overlap_data)

    # Collapse to one row per allele-specific event: keep the best (max coverage) total CN match.
    if not as_overlap_data.empty:
        as_overlap_data = (
            as_overlap_data
                .sort_values('fraction_overlapped', ascending=False)
                .drop_duplicates(subset='as_idx', keep='first')
                .reset_index(drop=True)
        )

        allele_specific['fraction_overlapped'] = as_overlap_data.set_index('as_idx')['fraction_overlapped']
        allele_specific['fraction_overlapped'] = allele_specific['fraction_overlapped'].fillna(0.0)

        allele_specific['relationship'] = as_overlap_data.set_index('as_idx')['relationship']
        allele_specific['relationship'] = allele_specific['relationship'].fillna('none')

    else:
        allele_specific['fraction_overlapped'] = 0.0
        allele_specific['relationship'] = 'none'

    # Filter allele specific events with significant overlap with a total copy number event
    allele_specific = allele_specific.query('relationship != "contained"')

    filtered_events = pd.concat([allele_specific, total_cn], ignore_index=True)

    # Compute similarity between events
    # Events need to overlap and be in the same cluster to have any similarity
    sim_data = []
    for (chr, kind, cluster_id), chr_events in filtered_events.groupby(['chr', 'kind', 'cluster_id']):
        for idx, row in chr_events.iterrows():
            for idx2, row2 in chr_events.iterrows():
                overlap = max(0, min(row['end'], row2['end']) - max(row['start'], row2['start']))
                if overlap == 0:
                    continue
                similarity = overlap / max(row['length'], row2['length'])
                sim_data.append({
                    'chr': chr,
                    'kind': kind,
                    'idx': idx,
                    'idx2': idx2,
                    'obs_id': row['obs_id'],
                    'obs_id2': row2['obs_id'],
                    'name': row['name'],
                    'name2': row2['name'],
                    'similarity': similarity,
                })

    sim_data = pd.DataFrame(sim_data)

    if len(sim_data) > 0:
        sim_matrix = sim_data.set_index(['name', 'name2'])['similarity'].unstack(fill_value=0)

        graph = csr_array(sim_matrix > 0.9)
        n_components, labels = connected_components(csgraph=graph, directed=False, return_labels=True)
        labels = pd.Series(labels, sim_matrix.index, name='merged_event_id')

        filtered_events = filtered_events.merge(labels.reset_index(), validate='1:1')
    else:
        filtered_events['merged_event_id'] = np.arange(len(filtered_events))

    # Carry patient provenance so the per patient outputs concatenate into a cohort table
    patient_id = adata.obs['patient_id'].iloc[0]

    mmdlp.io.to_csv(
        filtered_events.assign(patient_id=patient_id), output_filtered_events_filename, index=False)

    merged_events = (
        filtered_events
            .groupby(['cluster_id', 'chr', 'kind', 'region', 'allele', 'merged_event_id'])
            .agg(
                cell_count=('obs_id', 'size'),
                start=('start', 'min'),
                end=('end', 'max'),
                state_cluster=('state_cluster', 'mean'),
                A_cluster=('A_cluster', 'mean'),
                B_cluster=('B_cluster', 'mean'),
                state_cell=('state_cell', 'mean'),
                A_cell=('A_cell', 'mean'),
                B_cell=('B_cell', 'mean'),
                germline_state=('germline_state', 'first'),
                germline_A=('germline_A', 'first'),
                germline_B=('germline_B', 'first'),
            )
            .reset_index()
    )

    merged_events['state_cluster'] = merged_events['state_cluster'].round()
    merged_events['A_cluster'] = merged_events['A_cluster'].round()
    merged_events['B_cluster'] = merged_events['B_cluster'].round()
    merged_events['state_cell'] = merged_events['state_cell'].round()
    merged_events['A_cell'] = merged_events['A_cell'].round()
    merged_events['B_cell'] = merged_events['B_cell'].round()

    # Overlaps with an event happening at the clone level
    merged_events['is_overlapping'] = ~(
        (merged_events['state_cluster'] == merged_events['germline_state']) &
        (merged_events['A_cluster'] == merged_events['germline_A']) &
        (merged_events['B_cluster'] == merged_events['germline_B']))

    mmdlp.io.to_csv(
        merged_events.assign(patient_id=patient_id), output_merged_events_filename, index=False)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    filter_clone_cell_events()

