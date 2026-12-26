import h5py
import pandas as pd
import anndata as ad
import numpy as np
import scgenome


def _collect_datasets(group: h5py.Group):
    dsets = {}
    for k, v in group.items():
        if isinstance(v, h5py.Dataset):
            dsets[k] = v[()]
        else:
            dsets[k] = _collect_datasets(v)
    return dsets


def create_adata_from_10x_h5(h5_filename: str):
    """ Creates an AnnData object from a 10x CNV h5 file

    Parameters
    ----------
    h5_filename : str
        Path to 10x CNV h5 file

    Returns
    -------
    AnnData
        AnnData object with CNV data
    """

    with h5py.File(h5_filename, 'r') as f:
        metadata = _collect_datasets(f['/metadata'])
        summary_metrics = _collect_datasets(f['/summary_metrics'])
        constants = _collect_datasets(f['/constants'])
        cell_barcodes = f['/cell_barcodes'][:]
        cnvs = _collect_datasets(f['/cnvs'])
        raw_counts = _collect_datasets(f['/raw_counts'])
        normalized_counts = _collect_datasets(f['/normalized_counts'])
        per_cell_summary_metrics = _collect_datasets(f['/per_cell_summary_metrics'])
        genome_tracks = _collect_datasets(f['/genome_tracks'])

    scgenome.refgenome.set_genome_version('grch38')

    assert (cell_barcodes == per_cell_summary_metrics['barcode']).all()
    per_cell_summary_metrics['barcode'] = np.char.decode(per_cell_summary_metrics['barcode'])
    obs = pd.DataFrame(per_cell_summary_metrics).set_index('barcode')

    bins = scgenome.tl.create_bins(constants['bin_size'])
    bins = bins.sort_values(['chr', 'start'])
    bins['bin'] = (
        bins['chr'].astype(str) + ':' +
        bins['start'].astype(str) + '-' +
        bins['end'].astype(str))
    bins = bins.set_index('bin')

    adata = ad.AnnData(obs=obs, var=bins)
    adata.X = np.zeros(adata.shape)
    adata.layers['normalized_counts'] = np.zeros(adata.shape)
    adata.layers['cnvs'] = np.zeros(adata.shape, dtype=np.int32)
    adata.var['gc'] = np.nan
    adata.var['is_mappable'] = False
    adata.var['mappability'] = np.nan
    adata.var['n_fraction'] = np.nan

    # From 10X CNV docs:
    # "Rows 0 to N-1 correspond to the single cell copy number calls"
    N = constants['num_cells']

    for chromosome in constants['chroms'].astype(str):
        chr_idxs = np.where(adata.var['chr'] == chromosome)[0]
        adata.X[:, chr_idxs] = raw_counts[chromosome][:N, :]
        adata.layers['normalized_counts'][:, chr_idxs] = normalized_counts[chromosome][:N, :]
        adata.layers['cnvs'][:, chr_idxs] = cnvs[chromosome][:N, :]
        adata.var.loc[adata.var.index[chr_idxs], 'gc'] = genome_tracks['gc_fraction'][chromosome]
        adata.var.loc[adata.var.index[chr_idxs], 'is_mappable'] = genome_tracks['is_mappable'][chromosome]
        adata.var.loc[adata.var.index[chr_idxs], 'mappability'] = genome_tracks['mappability'][chromosome][0]
        adata.var.loc[adata.var.index[chr_idxs], 'n_fraction'] = genome_tracks['n_fraction'][chromosome]

    # From 10X CNV docs:
    # "Negative values denote imputation—when imputation is successful the value in the bin will be in [-126, -1]
    # representing an imputed copy number in the range [1, 126]. If the neighboring bins during imputation have
    # different copy numbers, then the value of -128, or "no call" is used. If a copy number of 0 is imputed,
    # then the value -127 will be assigned."
    state = np.array(adata.layers['cnvs'])
    state[state == -127] = 0
    state[state < 0] = -state[state < 0]
    state = state.astype(float)
    state[state == 128] = np.nan
    adata.layers['state'] = state

    # Calculate ploidy normalized read counts 'copy'
    with np.errstate(divide='ignore', invalid='ignore'):
        counts_per_state = adata.layers['normalized_counts'] / adata.layers['state']
    counts_per_state[~np.isfinite(counts_per_state)] = np.nan
    adata.layers['copy'] = adata.layers['normalized_counts'] / np.nanmean(counts_per_state, axis=1)[:, np.newaxis]

    return adata

