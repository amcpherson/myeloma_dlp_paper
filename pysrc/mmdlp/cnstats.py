import pandas as pd
import numpy as np

import scgenome


def calculate_segments(data, col, additional=None):
    """
    Calculate segments based on the provided data and column.

    Parameters
    ----------
    data : pandas.DataFrame
        The input data containing the necessary columns 'chr', 'start', and 'end'.
    col : str
        The name of the column to calculate segments on.

    Returns
    -------
    pandas.DataFrame
        A DataFrame containing the calculated segments with columns 'chr', 'start', 'end', and 'col'.
    """
    if additional is None:
        additional = {}
    data = data.sort_values(['chr', 'start'])
    data['state_diff'] = data[col].diff().fillna(0).astype(int)
    data['chr_diff'] = (data['chr'].shift(1) != data['chr']) * 1
    data['transition'] = (data['state_diff'] != 0) | (data['chr_diff'] == 1)
    data['segment_idx'] = data['transition'].cumsum()
    data = data.groupby(['segment_idx']).agg(
        chr=('chr', 'first'),
        start=('start', 'min'),
        end=('end', 'max'),
        state=(col, 'first'),
        nbins=('start', 'size'),
        **additional,
    ).reset_index()
    data = data.rename(columns={'state': col})
    return data


def calculte_longest_segment_stats(adata, col, f_is_included):
    """ Calculate the longest segment statistics for each cell in the AnnData object.

    Parameters
    ----------
    adata : anndata.AnnData
        The AnnData object containing the single-cell data.
    col : str
        The name of the column to write the longest segment statistics to.
    f_is_included : function
        A function that takes a DataFrame and returns a boolean mask indicating which segments to include.

    Returns
    -------
    adata : anndata.AnnData
        The updated AnnData object with the longest segment statistics added to the `obs` attribute.
    """

    # Remove filtered bins
    adata_filtered = adata[:, (~adata.var['is_blacklist'])]

    # Calculate the longest segment with the given states
    adata.obs[col] = -1
    for cell_id in adata.obs.index:
        cell_data = scgenome.tl.get_obs_data(
            adata_filtered, cell_id, var_columns=['chr', 'start', 'end', 'gc'], layer_names=['state', 'copy'])
        cell_segments = calculate_segments(cell_data, 'state', additional={'copy': ('copy', 'mean')})
        cell_segments['length'] = cell_segments['end'] - cell_segments['start'] + 1
        cell_segments['length_bins'] = cell_segments['nbins'] * 500000
        cell_segments['fraction_bins'] = cell_segments['length_bins'] / cell_segments['length']
        cell_segments = cell_segments[f_is_included(cell_segments)]
        if not cell_segments.empty:
            seg_idx_max = cell_segments['length_bins'].idxmax()
            adata.obs.loc[cell_id, col] = cell_segments.loc[seg_idx_max, 'length_bins']
            adata.obs.loc[cell_id, col+'_chr'] = cell_segments.loc[seg_idx_max, 'chr']
            adata.obs.loc[cell_id, col+'_start'] = cell_segments.loc[seg_idx_max, 'start']
            adata.obs.loc[cell_id, col+'_end'] = cell_segments.loc[seg_idx_max, 'end']

    return adata


def compute_cn_changepoint_matrix(adata):
    """ Compute copy number changepoints in each chromosome and in each cell.

    Parameters
    ----------
    adata : anndata.AnnData
        The AnnData object containing the single-cell CNV data.

    Returns
    -------
    pandas.DataFrame
        A DataFrame where rows are genes and columns are cells, with boolean values indicating changepoints.
    """

    changepoint_matrix = []

    for _, df in adata.var.groupby('chr', observed=True):
        chr_adata = adata[:, df.index]

        # CN transitions / changepoints using diff, sort first!
        chr_adata = chr_adata[:, chr_adata.var.sort_values(['chr', 'start']).index]
        is_changepoint = (np.diff(chr_adata.layers['state'], axis=1) != 0)

        # Create a changepoint matrix
        is_changepoint_df = pd.DataFrame(is_changepoint, index=chr_adata.obs.index, columns=chr_adata.var.index[:-1]).T
        changepoint_matrix.append(is_changepoint_df)

    changepoint_matrix = pd.concat(changepoint_matrix)

    return changepoint_matrix


