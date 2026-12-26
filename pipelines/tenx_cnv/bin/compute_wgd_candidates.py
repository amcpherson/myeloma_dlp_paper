""" Find candidate whole genome doubled (WGD) cells for one patient.

Works from the per library filtered anndatas, which keep every cell, rather than the merged
patient anndata, which has already dropped cells failing QC and so most WGD candidates.

For each library a reference ploidy is taken as the lowest major peak of tumour cell ploidy,
rather than the median, so that a large WGD population does not become the reference. Cells
at 1.6x the reference or more are candidates. Each tumour cell is annotated with:

- ploidy_ratio: mean_ploidy over the library reference ploidy
- read_ratio: deduplicated reads over the median of passing reference ploidy cells in the
  same library, a proxy for DNA content (a doubled genome should give more reads, a cell
  whose copy number was scaled up by mistake should not)

Candidates are then compared with the patient's reference clones (clones of at least
min_clone_size cells near the reference ploidy, from the merged patient anndata) using median
copy per chromosome arm, autosomes only, with the cell's copy rescaled to best match each model:

- doubling: k times one reference clone, k = max(2, round(ploidy_ratio)). The best fitting
  clone is best_clone_id. Arms differing from it by at least arm_diff_threshold copies are
  counted in n_arms_diff and listed in arms_diff. A cell with no differing arms is an exact
  doubling, which copy number alone cannot tell apart from a G2/M cell or a doublet of two
  cells from the same clone; only changes of the cell's own are evidence of WGD.
- mixture (k = 2 only): the sum of two different reference clones, or a reference clone and a
  normal diploid cell, as a doublet of two cells would look. is_mixture marks cells the best
  mixture fits clearly better than the best doubling.

doubling_class summarises these as two_clone_mixture, exact_doubling, one_arm_change or
multi_arm_change.
"""

import sys
import logging
import warnings

import click
import numpy as np
import pandas as pd
import anndata as ad
import scipy.signal
import scipy.stats
import scgenome

warnings.simplefilter(action='ignore', category=FutureWarning)

scgenome.refgenome.set_genome_version('grch38')

autosomes = [f'chr{a}' for a in range(1, 23)]

# Peaks of the ploidy distribution holding less than this fraction of tumour cells are not
# used as the reference
min_peak_fraction = 0.1

# Libraries with fewer passing tumour cells than this use all tumour cells to find peaks
min_reference_cells = 20

# Minimum size of a patient clone used as a reference
min_clone_size = 5

# Arms with fewer usable bins are not used in arm level comparisons
min_arm_bins = 20

# Arm level difference, in copies at the cell's scale, counted as a change of the cell's own
arm_diff_threshold = 0.75

# A mixture of two clones is called when its rms error is below this fraction of the best
# doubling's, and below mixture_max_rms copies
mixture_rms_ratio = 0.6
mixture_max_rms = 0.25

ploidy_group_bins = [0, 0.75, 1.3, 1.6, 2.6, np.inf]
ploidy_group_labels = ['sub_reference', 'reference', 'intermediate', 'doubled', 'high']
min_candidate_ratio = 1.6

cell_columns = [
    'cell_key', 'patient_id', 'dataset_id', 'description', 'cell_id',
    'mean_ploidy', 'ploidy_confidence', 'total_num_reads', 'num_mapped_dedup_reads',
    'qc_label', 'qc_prob_hq', 'is_filtered', 'is_normal', 'ploidy_cluster',
    'state_rt_spearman', 'copy_rt_spearman', 'longest_135_segment', 'umap_hdbscan_cluster',
]


def find_reference_ploidy(ploidies):
    """ Lowest peak of the ploidy distribution holding at least min_peak_fraction of cells.

    Returns the median ploidy of cells within 15% of that peak, and the method used.
    """
    ploidies = np.asarray(ploidies, dtype=float)
    ploidies = ploidies[np.isfinite(ploidies)]

    if len(ploidies) < 3 or ploidies.std() == 0:
        return np.median(ploidies), 'median'

    grid = np.arange(0.5, 12, 0.01)
    kde = scipy.stats.gaussian_kde(ploidies, bw_method=0.1 / ploidies.std())
    density = kde(grid)
    peak_idxs, _ = scipy.signal.find_peaks(density)

    for peak in sorted(grid[peak_idxs]):
        in_peak = np.abs(ploidies - peak) < 0.15 * peak
        if in_peak.mean() >= min_peak_fraction:
            return np.median(ploidies[in_peak]), 'lowest_major_peak'

    return np.median(ploidies), 'median'


def autosome_bins(adata):
    return autosome_var_bins(adata.var)


def autosome_var_bins(var):
    return (
        var['chr'].astype(str).isin(autosomes) &
        var['gc'].notnull() & (var['gc'] > 0) &
        ~var['is_blacklist'].astype(bool)).values


def annotate_library(adata):
    """ Reference ploidy, ploidy ratio and read ratio for the cells of one library. """
    obs = adata.obs.copy()
    obs['is_filtered'] = obs['is_filtered'].astype(bool)
    obs['is_normal'] = obs['is_normal'].astype(bool)
    obs['dataset_id'] = obs['dataset_id'].astype(str)

    tumour = obs[~obs['is_normal']]
    passing = tumour[~tumour['is_filtered']]
    peak_cells = passing if len(passing) >= min_reference_cells else tumour

    reference_ploidy, method = find_reference_ploidy(peak_cells['mean_ploidy'])

    obs['reference_ploidy'] = reference_ploidy
    obs['ploidy_ratio'] = obs['mean_ploidy'] / reference_ploidy
    obs['ploidy_group'] = pd.cut(obs['ploidy_ratio'], ploidy_group_bins, labels=ploidy_group_labels, right=False)

    in_reference = (obs['ploidy_group'] == 'reference') & ~obs['is_normal']
    reads_cells = obs[in_reference & ~obs['is_filtered']]
    if len(reads_cells) < min_reference_cells:
        reads_cells = obs[in_reference]
    reference_reads = reads_cells['num_mapped_dedup_reads'].median()
    obs['read_ratio'] = obs['num_mapped_dedup_reads'] / reference_reads

    bins = autosome_bins(adata)
    state = np.asarray(adata.layers['state'])[:, bins]
    with np.errstate(invalid='ignore'):
        obs['frac_state4'] = np.nanmean(state == 4, axis=1)
        obs['frac_odd_state'] = np.nanmean(np.mod(state, 2) == 1, axis=1)

    library = {
        'dataset_id': obs['dataset_id'].iloc[0],
        'patient_id': obs['patient_id'].iloc[0],
        'description': obs['description'].iloc[0],
        'n_cells': len(obs),
        'n_normal': int(obs['is_normal'].sum()),
        'n_tumour': len(tumour),
        'n_tumour_passing': len(passing),
        'reference_ploidy': reference_ploidy,
        'reference_method': method,
        'reference_cells_for_peak': 'passing' if len(passing) >= min_reference_cells else 'all_tumour',
        'median_ploidy_passing': passing['mean_ploidy'].median(),
        'reference_reads': reference_reads,
        'n_reference_cells': int(in_reference.sum()),
    }

    return obs, library


def compute_clone_profiles(patient_adata, cells):
    """ Median state and copy profiles of the clones in the merged patient anndata. """
    obs = patient_adata.obs.copy()
    obs['dataset_id'] = obs['dataset_id'].astype(str)
    obs['cell_key'] = obs['dataset_id'] + '_' + obs['cell_id'].astype(str)
    obs = obs.merge(cells[['cell_key', 'ploidy_ratio']], on='cell_key', how='left')
    obs['cluster_id'] = obs['cluster_id'].astype(str)

    clone_ids = sorted(obs['cluster_id'].unique(), key=lambda a: (len(a), a))
    state = np.asarray(patient_adata.layers['state'], dtype=float)
    copy = np.asarray(patient_adata.layers['copy'], dtype=float)

    clone_obs = []
    clone_state = []
    clone_copy = []
    for clone_id in clone_ids:
        idx = np.where(obs['cluster_id'].values == clone_id)[0]
        clone_obs.append({
            'clone_id': clone_id,
            'clone_size': len(idx),
            'clone_ploidy': obs['mean_ploidy'].iloc[idx].median(),
            'clone_ploidy_ratio': obs['ploidy_ratio'].iloc[idx].median(),
        })
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            clone_state.append(np.nanmedian(state[idx], axis=0))
            clone_copy.append(np.nanmedian(copy[idx], axis=0))

    clone_obs = pd.DataFrame(clone_obs).set_index('clone_id')
    clone_obs['is_reference'] = (
        (clone_obs['clone_size'] >= min_clone_size) &
        (clone_obs['clone_ploidy_ratio'] >= 0.75) &
        (clone_obs['clone_ploidy_ratio'] < 1.3))

    clones = ad.AnnData(
        obs=clone_obs,
        var=patient_adata.var[['chr', 'start', 'end', 'arm', 'gc', 'is_blacklist']].copy(),
        layers={
            'state': np.array(clone_state, dtype=np.float32),
            'copy': np.array(clone_copy, dtype=np.float32),
        })
    clones.X = clones.layers['state'].copy()

    return clones, obs.set_index('cell_key')['cluster_id']


def nan_corr(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 10:
        return np.nan
    return np.corrcoef(a[valid], b[valid])[0, 1]


def arm_masks(var):
    """ Names and bin masks of the autosome arms with at least min_arm_bins usable bins. """
    bins = autosome_var_bins(var)
    keys = (var['chr'].astype(str) + var['arm'].astype(str)).values
    names, masks = [], []
    for key in pd.unique(keys[bins]):
        mask = bins & (keys == key)
        if mask.sum() >= min_arm_bins:
            names.append(key)
            masks.append(mask)
    return names, masks


def arm_medians(values, masks):
    """ Median of each arm for each row of a rows by bins matrix. """
    values = np.asarray(values, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.column_stack([np.nanmedian(values[:, mask], axis=1) for mask in masks])


def fit_model(cell_arms, model_arms):
    """ Rescale a cell's arm medians to a model's by the median ratio, return scale and rms error. """
    valid = np.isfinite(cell_arms) & np.isfinite(model_arms) & (cell_arms > 0)
    if valid.sum() < 5:
        return np.nan, np.inf
    scale = np.median(model_arms[valid] / cell_arms[valid])
    rms = np.sqrt(np.mean(np.square(scale * cell_arms[valid] - model_arms[valid])))
    return scale, rms


def classify_doubling(row):
    if pd.isnull(row['n_arms_diff']):
        return np.nan
    if row['is_mixture']:
        return 'two_clone_mixture'
    if row['n_arms_diff'] == 0:
        return 'exact_doubling'
    if row['n_arms_diff'] == 1:
        return 'one_arm_change'
    return 'multi_arm_change'


def fit_clone_models(candidates, clones):
    """ Compare each candidate with doublings and two clone mixtures of the reference clones. """
    columns = [
        'best_clone_id', 'best_clone_corr', 'clone_multiplier', 'arm_rms_doubling',
        'n_arms', 'n_arms_diff', 'arms_diff',
        'mixture_clone_a', 'mixture_clone_b', 'arm_rms_mixture', 'is_mixture']
    fits = pd.DataFrame(index=candidates.obs.index, columns=columns).astype(object)

    reference = clones[clones.obs['is_reference']]
    if reference.n_obs == 0 or candidates.n_obs == 0:
        fits['doubling_class'] = np.nan
        return fits

    names, masks = arm_masks(candidates.var)
    cand_arms = arm_medians(candidates.layers['copy'], masks)
    ref_ids = list(reference.obs.index)
    ref_arms = dict(zip(ref_ids, arm_medians(reference.layers['copy'], masks)))

    mixture_arms = dict(ref_arms)
    mixture_arms['normal'] = np.full(len(names), 2.)
    mixture_ids = list(mixture_arms)
    mixtures = [(a, b) for i, a in enumerate(mixture_ids) for b in mixture_ids[i + 1:]]

    bins = autosome_bins(candidates)
    cand_copy = np.asarray(candidates.layers['copy'], dtype=float)
    ref_copy = dict(zip(ref_ids, np.asarray(reference.layers['copy'], dtype=float)))

    for i, cell_key in enumerate(candidates.obs.index):
        k = max(2, int(np.round(candidates.obs['ploidy_ratio'].iloc[i])))
        cell = cand_arms[i]

        doubling_fits = [(clone_id,) + fit_model(cell, k * ref_arms[clone_id]) for clone_id in ref_ids]
        clone_id, scale, rms_doubling = min(doubling_fits, key=lambda a: a[2])
        if not np.isfinite(rms_doubling):
            continue

        diffs = scale * cell - k * ref_arms[clone_id]
        is_diff = np.abs(diffs) >= arm_diff_threshold
        arms_diff = ';'.join(f'{name}:{diff:+.1f}' for name, diff, d in zip(names, diffs, is_diff) if d)

        mixture_a, mixture_b, rms_mixture = np.nan, np.nan, np.nan
        if k == 2 and len(mixtures) > 0:
            mixture_fits = [(a, b, fit_model(cell, mixture_arms[a] + mixture_arms[b])[1]) for a, b in mixtures]
            mixture_a, mixture_b, rms_mixture = min(mixture_fits, key=lambda a: a[2])
        is_mixture = bool(
            np.isfinite(rms_mixture) and
            (rms_mixture < mixture_rms_ratio * rms_doubling) and
            (rms_mixture < mixture_max_rms))

        fits.loc[cell_key] = [
            clone_id, nan_corr(cand_copy[i, bins], ref_copy[clone_id][bins]), k, rms_doubling,
            int(np.isfinite(diffs).sum()), int(is_diff.sum()), arms_diff,
            mixture_a, mixture_b, rms_mixture, is_mixture]

    for col in ['best_clone_corr', 'clone_multiplier', 'arm_rms_doubling', 'n_arms', 'n_arms_diff', 'arm_rms_mixture']:
        fits[col] = fits[col].astype(float)
    fits['doubling_class'] = fits.apply(classify_doubling, axis=1)

    return fits


@click.command()
@click.argument('patient_adata_filename')
@click.argument('cells_filename')
@click.argument('libraries_filename')
@click.argument('candidates_filename')
@click.argument('clones_filename')
@click.option('--dataset_adata_filename', required=True, multiple=True)
def compute_wgd_candidates(
        patient_adata_filename,
        cells_filename,
        libraries_filename,
        candidates_filename,
        clones_filename,
        dataset_adata_filename,
    ):

    cells = []
    libraries = []
    candidate_adatas = []

    for filename in dataset_adata_filename:
        adata = ad.read_h5ad(filename)
        obs, library = annotate_library(adata)
        obs['cell_key'] = obs['dataset_id'] + '_' + obs['cell_id'].astype(str)
        adata.obs = obs.set_index('cell_key', drop=False)
        adata.obs.index.name = None

        tumour = adata[~adata.obs['is_normal']]
        cells.append(tumour.obs)
        libraries.append(library)

        candidates = tumour[tumour.obs['ploidy_ratio'] >= min_candidate_ratio]
        candidate_adatas.append(ad.AnnData(
            obs=candidates.obs.copy(),
            var=candidates.var[['chr', 'start', 'end', 'arm', 'gc', 'is_blacklist']].copy(),
            layers={
                'state': np.asarray(candidates.layers['state'], dtype=np.float32),
                'copy': np.asarray(candidates.layers['copy'], dtype=np.float32),
            }))

    cells = pd.concat(cells)
    libraries = pd.DataFrame(libraries)

    # Bins blacklisted in any library are excluded from comparisons
    var = candidate_adatas[0].var.copy()
    var['is_blacklist'] = pd.concat([a.var['is_blacklist'].astype(bool) for a in candidate_adatas], axis=1).any(axis=1)
    for a in candidate_adatas:
        assert (a.var.index == var.index).all()
        a.var = var
    candidates = ad.concat(candidate_adatas, merge='first')
    candidates.var = var

    patient_adata = ad.read_h5ad(patient_adata_filename)
    assert (patient_adata.var.index == var.index).all()
    clones, cell_clone = compute_clone_profiles(patient_adata, cells)

    cells['patient_cluster_id'] = cells['cell_key'].map(cell_clone)
    cells['is_candidate'] = cells['ploidy_ratio'] >= min_candidate_ratio

    fits = fit_clone_models(candidates, clones)
    candidates.obs = candidates.obs.join(fits)
    candidates.obs['patient_cluster_id'] = candidates.obs['cell_key'].map(cell_clone)
    cells = cells.join(fits, on='cell_key')

    libraries = libraries.merge(
        cells.groupby('dataset_id').agg(
            n_candidates=('is_candidate', 'sum'),
            n_candidates_passing=('is_candidate', lambda x: (x & ~cells.loc[x.index, 'is_filtered']).sum()),
            n_candidates_read_ratio_1_2=('is_candidate', lambda x: (x & (cells.loc[x.index, 'read_ratio'] >= 1.2)).sum()),
            n_sub_reference=('ploidy_group', lambda x: (x == 'sub_reference').sum()),
        ).reset_index(), how='left')
    libraries = libraries.merge(
        cells[cells['is_candidate']].groupby(['dataset_id', 'doubling_class']).size()
        .unstack(fill_value=0).add_prefix('n_').reset_index(), how='left')

    output_columns = cell_columns + [
        'reference_ploidy', 'ploidy_ratio', 'ploidy_group', 'is_candidate', 'read_ratio',
        'frac_state4', 'frac_odd_state', 'patient_cluster_id',
        'best_clone_id', 'best_clone_corr', 'clone_multiplier', 'arm_rms_doubling',
        'n_arms', 'n_arms_diff', 'arms_diff',
        'mixture_clone_a', 'mixture_clone_b', 'arm_rms_mixture', 'is_mixture', 'doubling_class',
    ]
    cells[output_columns].to_csv(cells_filename, index=False)
    libraries.to_csv(libraries_filename, index=False)

    for col in candidates.obs.columns:
        if candidates.obs[col].dtype == object:
            candidates.obs[col] = candidates.obs[col].astype(str)
    candidates.obs = candidates.obs[[c for c in output_columns if c in candidates.obs.columns]]
    candidates.write(candidates_filename)
    clones.write(clones_filename)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    compute_wgd_candidates()
