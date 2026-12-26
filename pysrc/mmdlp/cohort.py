"""Cohort level aggregation over per patient pipeline outputs.

Functions here take and return dataframes so that the same code runs from the cohort
snakemake rules and interactively from a notebook. See docs/DEVELOPING.md.
"""

import logging

import anndata as ad
import numpy as np
import pandas as pd
import scipy.stats
import Bio.Phylo

import scgenome

import mmdlp.cnar
import mmdlp.cnevents
import mmdlp.cnchanges
import mmdlp.annotation


# Events shorter than this are excluded from cell event counts
MIN_EVENT_LENGTH = 10000000

# Outlier cells have this many chromosome or arm events relative to the most similar cell
OUTLIER_MIN_TRIO_EVENTS = 5

# WGD cells have this many chromosome gain events relative to the clone they are part of
WGD_MIN_CHR_GAIN_EVENTS = 15

# Columns produced by classify_hyperdiploid and carried in hyperdiploid_calls.csv
HYPERDIPLOID_COLUMNS = [
    'n_hyperdiploid_gains',
    'is_hyperdiploid',
    'hyperdiploid_gained_chromosomes',
]

CELL_INFO_COLUMNS = [
    'cell_id',
    'patient_id',
]


def read_patient_info(repo_dir, clinical_columns=()):
    """ Patient table with patient_id as a column, joined to the given clinical columns.

    Reads metadata/tables/patient_info.csv and, for ``clinical_columns``, the matching
    columns of metadata/tables/clinical_data.csv. Patients without clinical data get NaN.
    """
    patient_info = pd.read_csv(f'{repo_dir}/metadata/tables/patient_info.csv')
    patient_info = patient_info.rename(columns={'isabl_patient_id': 'patient_id'})

    if clinical_columns:
        clinical_data = pd.read_csv(f'{repo_dir}/metadata/tables/clinical_data.csv')

        patient_info = patient_info.merge(
            clinical_data.rename(columns={'DLP_ID': 'patient_id'})[['patient_id'] + list(clinical_columns)],
            on='patient_id',
            how='left',
            validate='1:1',
        )

    return patient_info


def filter_events(events, min_event_length=MIN_EVENT_LENGTH):
    """ Drop short events and events that are not allele specific.

    Cell level exclusions are not applied here: they are a point of use decision, and event
    counts are per cell so excluding a cell cannot change any other cell's counts.
    """
    events = events.copy()

    events['length'] = events['end'] - events['start'] + 1
    events = events[events['length'] >= min_event_length]

    events = events[events['allele'].isin(['A', 'B'])]

    return events


def add_hyperdiploid_calls(adata, hyperdiploid_calls):
    """ Attach cohort hyperdiploid calls to adata.obs, keyed on cell_id.

    Calls are computed once per patient by classify_hyperdiploid_cells and merged, rather
    than recomputed per consumer, so that every table agrees. The merged table holds every
    cell, so any missing cell is a genuine mismatch between the calls and this anndata.

    Note n_hyperdiploid_gains is only meaningful for the anndata the calls were computed
    from: the binary is_hyperdiploid is stable across signals and reassigned_cna, but the
    gain count is not.
    """
    calls = hyperdiploid_calls.set_index('cell_id')

    missing = adata.obs.index.difference(calls.index)
    if len(missing) > 0:
        raise ValueError(
            f'{len(missing)} of {adata.shape[0]} cells missing from hyperdiploid calls, '
            f'e.g. {missing[0]}. The calls table covers every cell, so this means this '
            f'anndata is out of step with the signals anndata the calls came from.')

    for column in HYPERDIPLOID_COLUMNS:
        adata.obs[column] = calls[column].reindex(adata.obs.index).values

    return adata


def list_cells(adata):
    """ The cell universe for one patient, as cell_id and patient_id.

    Keyed on cell_id and deliberately carrying nothing else: other per cell attributes
    belong in their own tables, joined on cell_id, rather than being duplicated here.
    """
    return adata.obs[['patient_id']].rename_axis('cell_id').reset_index()


def summarize_cell_counts(cell_event_counts):
    """ Cells analysed per patient, the denominator for cohort cell fractions.
    """
    return (
        cell_event_counts.groupby('patient_id').size()
            .rename('total_cell_count').rename_axis('patient_id').reset_index())


def filter_cells(
        data,
        problematic_cell_ids=None,
        outlier_cell_ids=None,
        wgd_cell_ids=None,
        cell_id_column='cell_id',
    ):
    """ Apply the standard cell filters to a per cell table, at point of use.

    Cohort tables hold every cell so that filtering is a decision of the consumer rather
    than baked into the table. Pass whichever exclusions the analysis calls for.
    """
    exclude = set()
    for cell_ids in (problematic_cell_ids, outlier_cell_ids, wgd_cell_ids):
        if cell_ids is not None:
            exclude.update(cell_ids)

    if not exclude:
        return data

    return data[~data[cell_id_column].isin(exclude)].copy()


def summarize_hyperdiploid_cells(hyperdiploid_cells):
    """ Per patient hyperdiploid cell counts and fractions.
    """
    counts = hyperdiploid_cells.groupby('patient_id').size().rename('cell_count').to_frame()

    hyperdiploid = hyperdiploid_cells[hyperdiploid_cells['is_hyperdiploid']]
    counts['hyperdiploid_count'] = (
        hyperdiploid.groupby('patient_id')['is_hyperdiploid'].sum().astype(int)
            .reindex(counts.index, fill_value=0))
    counts['hyperdiploid_fraction'] = counts['hyperdiploid_count'] / counts['cell_count']

    return counts.reset_index()


# Node type and WGD columns copied from the reconstruction onto each event
CLONE_EVENT_OBS_COLUMNS = [
    'is_root', 'is_internal', 'is_cell',
    'is_wgd', 'n_wgd', 'cell_count',
]


def reconstruct_clone_cn(adata, tree, patient_sex):
    """ Aggregate cells into clones and reconstruct ancestral copy number over the tree.

    Returns the reconstruction, annotated with allele specific hyperdiploidy. Allele
    specific here, unlike classify_hyperdiploid_cells, because the reconstruction carries
    A and B.
    """
    if 'reassigned' not in adata.obs.columns:
        adata.obs['reassigned'] = adata.obs['phertilizer_cluster']

    adata_clusters = scgenome.tl.aggregate_clusters(
        adata,
        agg_layers={
            'copy': np.nanmean,
            'state': np.nanmedian,
            'A': np.nanmedian,
            'B': np.nanmedian,
        },
        cluster_field='reassigned')
    adata_clusters.obs.index = 'clone_' + adata_clusters.obs.index

    # KLUDGE: Assume no clade has undergone WGD.
    for clade in tree.find_clades():
        clade.wgd = False
    for clade in tree.find_clades():
        clade.n_wgd = 0

    adata_clusters = adata_clusters[:, adata_clusters.var['has_allele_cn']].copy()
    adata_clusters = mmdlp.annotation.add_germline_states(adata_clusters, patient_sex)

    adata_clusters_ar = mmdlp.cnar.ancestral_reconstruction(tree, adata_clusters)
    adata_clusters_ar = mmdlp.cnchanges.classify_hyperdiploid(adata_clusters_ar, allele_specific=True)

    return adata_clusters_ar


def call_clone_cn_events(adata, tree, patient_sex, patient_id):
    """ Call copy number events on each clone of one patient.

    Returns the events and the per clone hyperdiploidy status.
    """
    adata_clusters_ar = reconstruct_clone_cn(adata, tree, patient_sex)

    hyperdiploidy = adata_clusters_ar.obs[[
        'is_hyperdiploid',
        'hyperdiploid_gained_chromosomes',
        'is_root',
        'is_internal',
        'is_cell',
    ]].assign(patient_id=patient_id).rename_axis('obs_id').reset_index()

    events = mmdlp.cnevents.call_cn_events(adata_clusters_ar).assign(patient_id=patient_id)

    for column in CLONE_EVENT_OBS_COLUMNS:
        events[column] = adata_clusters_ar.obs.loc[events['obs_id'].values, column].values

    return events, hyperdiploidy


def compute_cn_heterogeneity(adata, patient_sex, hyperdiploid_calls):
    """ Per cell fraction of genome altered, hyperdiploidy, and divergence from the mode,
    for one patient.

    fraction_ne_mode is the fraction of bins where a cell differs from the modal state
    across cells of that patient.

    Hyperdiploid status is taken from the cohort calls rather than recomputed, so that it
    agrees with hyperdiploid_calls.csv and every other table.
    """
    adata = adata[:, adata.var['has_allele_cn']].copy()

    adata = mmdlp.annotation.add_germline_states(adata, patient_sex)
    adata = add_hyperdiploid_calls(adata, hyperdiploid_calls)

    adata.obs['fga'] = (
        (adata.layers['A'] != adata.var['germline_A'].values[np.newaxis, :]) |
        (adata.layers['B'] != adata.var['germline_B'].values[np.newaxis, :])).mean(axis=1)

    # state_mode is the modal state per bin across this patient's cells, so unlike fga and
    # the hyperdiploid calls it depends on which cells are present. Cells are deliberately
    # not filtered here: the mode is over every cell of the patient.
    adata.var['state_mode'] = [scipy.stats.mode(a)[0] for a in adata.layers['state'].T]
    adata.layers['fraction_ne_mode'] = adata.layers['state'] != adata.var['state_mode'].values[np.newaxis, :]
    adata.var['fraction_ne_mode'] = adata.layers['fraction_ne_mode'].mean(axis=0)
    adata.obs['fraction_ne_mode'] = adata.layers['fraction_ne_mode'].mean(axis=1)

    return (
        adata.obs[['patient_id', 'fga', 'is_hyperdiploid', 'fraction_ne_mode']]
            .rename_axis('cell_id').reset_index())


def summarize_cn_heterogeneity(cell_data, patient_info):
    """ Per patient overview, joining patient metadata to the heterogeneity summaries.
    """
    overview = patient_info.set_index('isabl_patient_id')

    overview['median_fga'] = cell_data.groupby('patient_id')['fga'].median()
    overview['fraction_hyperdiploid'] = cell_data.groupby('patient_id')['is_hyperdiploid'].mean()
    overview['fraction_ne_mode'] = cell_data.groupby('patient_id')['fraction_ne_mode'].mean()

    overview = overview.sort_values(['median_fga'])
    overview['canonical_translocation'] = overview['canonical_translocation'].fillna('None')
    overview = overview.dropna(subset=['fraction_hyperdiploid'])

    return overview


def _add_event_counts(cell_event_counts, events, suffix):
    arm_events = events[events['region'].isin(['chromosome', 'q-arm', 'p-arm'])]
    n_events = arm_events.groupby('obs_id').size()
    cell_event_counts[f'n_events_{suffix}'] = cell_event_counts['cell_id'].map(n_events).fillna(0).astype(int)

    chr_gains = events.query('region == "chromosome" and kind == "gain"')
    # sorted, not set order: python set iteration order over strings varies between runs,
    # which made this column nondeterministic in the original notebook
    chr_gain_events = chr_gains.groupby('obs_id')['chr'].agg(lambda x: ','.join(sorted(set(x))))
    n_unique_chr_gain_events = chr_gains.groupby('obs_id')['chr'].nunique()
    n_chr_gain_events = chr_gains.groupby('obs_id').size()

    cell_event_counts[f'chr_gain_events_{suffix}'] = cell_event_counts['cell_id'].map(chr_gain_events).fillna('').astype(str)
    cell_event_counts[f'n_unique_chr_gain_events_{suffix}'] = cell_event_counts['cell_id'].map(n_unique_chr_gain_events).fillna(0).astype(int)
    cell_event_counts[f'n_chr_gain_events_{suffix}'] = cell_event_counts['cell_id'].map(n_chr_gain_events).fillna(0).astype(int)

    return cell_event_counts


def compute_cell_event_counts(
        cell_info,
        clone_cell_events,
        trio_events,
        outlier_min_trio_events=OUTLIER_MIN_TRIO_EVENTS,
        wgd_min_chr_gain_events=WGD_MIN_CHR_GAIN_EVENTS,
    ):
    """ Count chromosome and arm level events per cell and flag outlier and WGD cells.
    """
    cell_event_counts = cell_info[CELL_INFO_COLUMNS].copy()

    cell_event_counts = _add_event_counts(cell_event_counts, clone_cell_events, 'clone_cell')
    cell_event_counts = _add_event_counts(cell_event_counts, trio_events, 'trio')

    cell_event_counts['is_outlier'] = cell_event_counts['n_events_trio'] >= outlier_min_trio_events
    cell_event_counts['is_wgd'] = cell_event_counts['n_chr_gain_events_clone_cell'] >= wgd_min_chr_gain_events

    return cell_event_counts
