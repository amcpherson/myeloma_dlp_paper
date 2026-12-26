"""Hyperdiploid calls for clones, cells and patients, shared by the DLP and 10x analyses.

A cell or clone is hyperdiploid by mmdlp.cnchanges.classify_hyperdiploid. Patients are then
classed as clonal (ancestral), subclonal (clone specific), cell specific or none; see
summarize_patients. The functions take loaded copy number, so they work for
DLP and 10x data alike.
"""

import numpy as np
import pandas as pd

import mmdlp.cnchanges

# Clones with few cells have noisy median profiles, so they are not used to call status, or
# as references for cell specific changes
MIN_CLONE_SIZE = 5

# Patient and cell thresholds for cell specific hyperdiploidy, see annotate_cell_specific
MIN_CELL_SPECIFIC_CELLS = 1
MIN_FRACTION_HYPERDIPLOID_DIFF = 0.5


def compare_to_reference_clones(adata, cl_adata, cell_ids, min_clone_size=MIN_CLONE_SIZE):
    """ Compare cells to the closest clone without hyperdiploidy.

    A cell that has only gained hyperdiploid chromosomes differs from the clone it arose from
    mostly by those gains, whereas a noisy cell differs across the genome. The reference is
    the non hyperdiploid clone of at least min_clone_size cells with fewest differing bins,
    rather than the cell's own clone, which for clones of a few cells is largely the cell.
    Cells in patients with no such clone are left NaN.
    """
    reference_clones = cl_adata.obs.index[
        ~cl_adata.obs['is_hyperdiploid'].astype(bool) &
        (cl_adata.obs['cluster_size'] >= min_clone_size)]

    comparison = pd.DataFrame(
        index=pd.Index(cell_ids, name='cell_id'),
        columns=['reference_cluster_id', 'n_diff_bins', 'n_hyperdiploid_gain_bins'])
    if len(reference_clones) == 0 or len(cell_ids) == 0:
        return comparison.assign(fraction_hyperdiploid_diff=np.nan)

    bins = adata.var['gc'].notnull() & ~adata.var['is_blacklist']
    chromosome = adata.var.loc[bins, 'chr'].astype(str).str.replace('chr', '')
    is_hyperdiploid_chromosome = chromosome.isin(mmdlp.cnchanges.hyperdiploid_chromosomes).values

    cell_state = np.asarray(adata[cell_ids, bins].layers['state'])
    clone_state = np.asarray(cl_adata[reference_clones, adata.var.index[bins]].layers['state'])

    # cells x reference clones, differing bins, and differing bins that are gains in the cell
    # of a hyperdiploid chromosome
    valid = ~np.isnan(cell_state[:, np.newaxis, :]) & ~np.isnan(clone_state[np.newaxis, :, :])
    differ = valid & (cell_state[:, np.newaxis, :] != clone_state[np.newaxis, :, :])
    hyperdiploid_gain = differ & (cell_state[:, np.newaxis, :] > clone_state[np.newaxis, :, :]) & is_hyperdiploid_chromosome
    n_diff_bins = differ.sum(axis=2)
    n_hyperdiploid_gain_bins = hyperdiploid_gain.sum(axis=2)

    closest = n_diff_bins.argmin(axis=1)
    rows = np.arange(len(cell_ids))
    comparison['reference_cluster_id'] = reference_clones[closest]
    comparison['n_diff_bins'] = n_diff_bins[rows, closest]
    comparison['n_hyperdiploid_gain_bins'] = n_hyperdiploid_gain_bins[rows, closest]
    comparison['fraction_hyperdiploid_diff'] = (
        comparison['n_hyperdiploid_gain_bins'] / comparison['n_diff_bins'].astype(float).replace(0, np.nan))

    return comparison


def annotate_cell_specific(
        cell_summary, clone_summary,
        min_clone_size=MIN_CLONE_SIZE, min_fraction_hyperdiploid_diff=MIN_FRACTION_HYPERDIPLOID_DIFF):
    """ Flag cell specific hyperdiploid cells.

    A cell specific hyperdiploid cell is called hyperdiploid, is not in a hyperdiploid clone of
    at least min_clone_size cells (it is alone in a non hyperdiploid clone or in a clone too
    small to call), and more than min_fraction_hyperdiploid_diff of the bins differing from
    its closest non hyperdiploid clone are hyperdiploid chromosome gains. The last excludes
    noisy cells whose hyperdiploid gains are a small part of widespread changes.
    """
    hyperdiploid_clones = clone_summary.query(f'is_hyperdiploid & cluster_size >= {min_clone_size}')
    cell_summary = cell_summary.merge(
        hyperdiploid_clones[['patient_id', 'cluster_id']].assign(in_hyperdiploid_clone=True),
        how='left')
    cell_summary['in_hyperdiploid_clone'] = cell_summary['in_hyperdiploid_clone'].fillna(False).astype(bool)
    cell_summary['is_hyperdiploid_outside_clones'] = cell_summary['is_hyperdiploid'] & ~cell_summary['in_hyperdiploid_clone']
    cell_summary['is_cell_specific'] = (
        cell_summary['is_hyperdiploid_outside_clones'] &
        (cell_summary['fraction_hyperdiploid_diff'] > min_fraction_hyperdiploid_diff))
    return cell_summary


def summarize_patients(
        clone_summary, cell_summary,
        min_clone_size=MIN_CLONE_SIZE, min_cell_specific_cells=MIN_CELL_SPECIFIC_CELLS):
    """ Per patient hyperdiploid status from the clone and cell calls.

      clonal         all clones hyperdiploid (ancestral)
      subclonal      some clones hyperdiploid (clone specific)
      cell_specific  no hyperdiploid clones, but at least min_cell_specific_cells cell specific
                     hyperdiploid cells
      none           neither
    """
    patient_summary = (
        clone_summary
            .query(f'cluster_size >= {min_clone_size}')
            .assign(n_hyperdiploid_cells=lambda df: df['cluster_size'] * df['is_hyperdiploid'])
            .groupby('patient_id')
            .agg(
                n_clones=('is_hyperdiploid', 'size'),
                n_hyperdiploid_clones=('is_hyperdiploid', 'sum'),
                n_cells=('cluster_size', 'sum'),
                n_hyperdiploid_cells=('n_hyperdiploid_cells', 'sum')))
    patient_summary['fraction_hyperdiploid_cells'] = patient_summary['n_hyperdiploid_cells'] / patient_summary['n_cells']

    for column, name in [
            ('is_hyperdiploid_outside_clones', 'n_hyperdiploid_cells_outside_clones'),
            ('is_cell_specific', 'n_cell_specific_hyperdiploid_cells')]:
        patient_summary[name] = (
            cell_summary[cell_summary[column]].groupby('patient_id').size()
                .reindex(patient_summary.index, fill_value=0))

    patient_summary['hyperdiploid_status'] = 'subclonal'
    patient_summary.loc[patient_summary['n_hyperdiploid_clones'] == patient_summary['n_clones'], 'hyperdiploid_status'] = 'clonal'
    patient_summary.loc[patient_summary['n_hyperdiploid_clones'] == 0, 'hyperdiploid_status'] = 'none'
    patient_summary.loc[
        (patient_summary['hyperdiploid_status'] == 'none') &
        (patient_summary['n_cell_specific_hyperdiploid_cells'] >= min_cell_specific_cells),
        'hyperdiploid_status'] = 'cell_specific'

    return patient_summary
