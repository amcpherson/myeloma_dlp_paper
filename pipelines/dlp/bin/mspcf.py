import json
import logging
import sys
import warnings
from multiprocessing import Pool

import click
import numpy as np
import pandas as pd
import anndata as ad

import scgenome.tl


CHRY_CENTROMERE = (11600000, 13400000)

ACROCENTRIC_CHROMOSOMES = {"13", "14", "15", "21", "22"}


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def filter_invalid_bins(adata, tcn_only=False):
    """Remove bins with no copy or BAF data, and trailing chrY bins."""
    if tcn_only:
        no_data = np.all(np.isnan(adata.layers["copy"]), axis=0)
    else:
        no_data = np.all(np.isnan(adata.layers["copy"]) & np.isnan(adata.layers["BAF"]), axis=0)
    trailing_y = (adata.var["chr"] == "Y") & (adata.var["start"] > 29_000_000)
    keep = ~(no_data | trailing_y)
    return adata[:, keep].copy()

def find_centromere_gap(var_df):
    """Find the largest inter-bin gap (centromere) within a chromosome's var table."""
    gaps = var_df.iloc[1:]["start"].values - var_df.iloc[:-1]["end"].values
    idx = np.argmax(gaps)
    return idx, var_df.iloc[idx]["end"], var_df.iloc[idx + 1]["start"]


def get_bins_acrocentric(chr_var, cent_start, cent_end, buffer, n_trim_telo):
    """Compute valid-bin mask for acrocentric chromosomes (q-arm only)."""
    n_bins = len(chr_var)
    mask = np.ones(n_bins, dtype=bool)

    # offset by 5 to account for small differences in bin thresholds (e.g. 500000 vs 500001)
    invalid_start = cent_start - buffer - 5
    invalid_end = cent_end + buffer + 5
    invalid = (
        ((chr_var["start"] >= invalid_start) & (chr_var["start"] <= invalid_end))
        | ((chr_var["end"] >= invalid_start) & (chr_var["end"] <= invalid_end))
    ).values
    mask[invalid] = False
    mask[-n_trim_telo:] = False
    return {"q": chr_var.loc[mask].index}


def get_bins_two_armed(chr_var, cent_start, cent_end, gap_end_left, gap_start_right, buffer, n_trim_telo):
    """Compute valid-bin masks for p and q arms of a two-armed chromosome."""
    n_bins = len(chr_var)

    # offset by 5 to account for small differences in bin thresholds (e.g. 500000 vs 500001)
    invalid_start = min(gap_end_left, cent_start) - buffer - 5
    invalid_end = max(gap_start_right, cent_end) + buffer + 5
    invalid_idx = np.where(
        ((chr_var["start"] >= invalid_start) & (chr_var["start"] <= invalid_end))
        | ((chr_var["end"] >= invalid_start) & (chr_var["end"] <= invalid_end))
    )[0]

    mask_p = np.ones(n_bins, dtype=bool)
    mask_p[:n_trim_telo] = False
    mask_p[invalid_idx[0]:] = False

    mask_q = np.ones(n_bins, dtype=bool)
    mask_q[: invalid_idx[-1] + 1] = False
    mask_q[-n_trim_telo:] = False

    return {"p": chr_var.loc[mask_p].index, "q": chr_var.loc[mask_q].index}


def split_by_arm(adata, chromosome_regions, n_bins_trim_telomere=2, centromere_buffer=2.5e6, tcn_only=False):
    """
    Split adata into chromosome arms using regions from a chromosome regions file.

    Chromosomes present in chromosome_regions use the defined p_start, centromere,
    and q_end boundaries. Chromosomes not in the file (e.g. chrY) fall back to
    gap-based centromere detection with buffer and telomere trimming.

    Returns:
        List of (arm_label, arm_adata) tuples.
    """
    arm_adatas = []
    for chrom, chr_var in adata.var.groupby("chr"):
        chr_var = chr_var.sort_values("start")
        chr_adata = adata[:, chr_var.index]

        if chrom in chromosome_regions:
            region = chromosome_regions[chrom]
            p_start = region["p_start"]
            cent_start, cent_end = region["centromere"]
            q_end = region["q_end"]

            if chrom in ACROCENTRIC_CHROMOSOMES:
                q_mask = (chr_var["start"] >= cent_end) & (chr_var["end"] <= q_end)
                bins = {"q": chr_var.loc[q_mask].index}
            else:
                p_mask = (chr_var["start"] >= p_start) & (chr_var["end"] <= cent_start)
                q_mask = (chr_var["start"] >= cent_end) & (chr_var["end"] <= q_end)
                bins = {"p": chr_var.loc[p_mask].index, "q": chr_var.loc[q_mask].index}
        else:
            # Fallback for chrY (not included in chromosome regions file)
            cent_start, cent_end = CHRY_CENTROMERE
            gap_idx, gap_end_left, gap_start_right = find_centromere_gap(chr_var)
            bins = get_bins_two_armed(chr_var, cent_start, cent_end, gap_end_left, gap_start_right, centromere_buffer, n_bins_trim_telomere)

        
        for arm, bins in bins.items():
            arm_adata = chr_adata[:, bins].copy()
            mean_copy = arm_adata.layers['copy'].mean(axis=0)
            arm_adata.layers['copy_norm'] = (arm_adata.layers['copy'].T / mean_copy[:, np.newaxis]).T

            arm_adata.obs = arm_adata.obs[[]]
            arm_adata.var = arm_adata.var[['chr', 'start', 'end']]
            keep_layers = {'copy_norm'} if tcn_only else {'copy_norm', 'BAF'}
            to_del = set(arm_adata.layers.keys()) - keep_layers
            for layer in to_del:
                del arm_adata.layers[layer]

            arm_adatas.append((chrom + arm, arm_adata))
    return arm_adatas



# ---------------------------------------------------------------------------
# Optimal segmentation (dynamic programming)
# ---------------------------------------------------------------------------


def compute_segment_cost(X, weights, running_sum, running_denom, i, j, memo):
    """Squared error cost for segment [i, j] with binary entry weights."""
    if (i, j) in memo:
        return memo[(i, j)]

    if i == 0:
        totals = running_denom[j]
        valid = totals > 0
        mean = running_sum[j][valid] / totals[valid]
    else:
        totals = running_denom[j] - running_denom[i - 1]
        valid = totals > 0
        mean = (running_sum[j] - running_sum[i - 1])[valid] / totals[valid]

    cost = np.sum(np.square(X[i : j + 1][:, valid] - mean) * weights[i : j + 1][:, valid])
    memo[(i, j)] = cost
    return cost


def optimal_segmentation_dp(X, max_segments, entry_weights=None):
    """
    Find optimal piecewise-constant segmentation using dynamic programming.

    Args:
        X: (n_bins, n_tracks) data matrix
        max_segments: maximum number of segments to consider
        entry_weights: binary weight matrix (same shape as X), 0 for missing data

    Returns:
        cost_matrix: (n_bins, max_segments) minimum cost for each (endpoint, n_segments)
        backpointers: (n_bins, max_segments) start of optimal last segment
    """
    n_bins, n_tracks = X.shape

    if entry_weights is None:
        entry_weights = np.ones_like(X)
    assert np.all((entry_weights == 0) | (entry_weights == 1)), "Entry weights must be binary"

    running_sum = np.cumsum(entry_weights * X, axis=0)
    running_denom = np.cumsum(entry_weights, axis=0)
    memo = {}

    def seg_cost(i, j):
        return compute_segment_cost(X, entry_weights, running_sum, running_denom, i, j, memo)

    cost_matrix = np.zeros((n_bins, max_segments))
    backpointers = np.zeros((n_bins, max_segments), dtype=int)

    # Base case: single segment from 0 to i
    for i in range(n_bins):
        cost_matrix[i, 0] = seg_cost(0, i)

    # Fill DP table
    for p in range(1, max_segments):
        for end in range(n_bins):
            best_cost = np.inf
            best_start = 0
            for start in range(end + 1):
                prev_cost = cost_matrix[start - 1, p - 1] if start > 0 else 0.0
                cost = prev_cost + seg_cost(start, end)
                if cost < best_cost:
                    best_cost = cost
                    best_start = start
            cost_matrix[end, p] = best_cost
            backpointers[end, p] = best_start

    return cost_matrix, backpointers


def extract_breakpoints(backpointers):
    """Trace backpointers to get segment boundaries (list of start indices + final length)."""
    n_bins, n_segments = backpointers.shape
    starts = [backpointers[-1, -1]]

    for col in range(n_segments - 2, -1, -1):
        if starts[-1] == 0 and n_segments < n_bins:
            warnings.warn("Zero-cost prefix encountered; stopping backtrack early.")
            break
        starts.append(backpointers[starts[-1] - 1, col])

    boundaries = starts[::-1] + [n_bins]
    assert boundaries[0] == 0, "Backtracking did not reach the start of the array"
    return boundaries


def select_n_segments(cost_matrix, gamma, n_cells):
    """Select optimal number of segments using penalized cost (BIC-like)."""
    n_segments_range = np.arange(1, cost_matrix.shape[1] + 1)
    penalized_cost = cost_matrix[-1] + gamma * n_cells * n_segments_range
    return int(np.argmin(penalized_cost))


# ---------------------------------------------------------------------------
# Per-arm segmentation
# ---------------------------------------------------------------------------


def segment_arm(args):
    """Run segmentation on one chromosome arm. Designed for use with multiprocessing."""
    arm, arm_adata, gamma, max_segments, tcn_only = args

    if tcn_only:
        # Use only normalized copy number
        stacked = np.nan_to_num(arm_adata.layers['copy_norm'], nan=0)
        weights = np.where(np.isnan(arm_adata.layers['copy_norm']), 0.0, 1.0)
    else:
        # Stack normalized copy number and BAF as joint tracks
        stacked = np.vstack([
            np.nan_to_num(arm_adata.layers['copy_norm'], nan=0),
            np.nan_to_num(arm_adata.layers['BAF'], nan=0.5)
        ])
        # weights are 0 for missing data, 1 for valid data
        weights_copy = np.where(np.isnan(arm_adata.layers['copy_norm']), 0.0, 1.0)
        weights_baf = np.where(np.isnan(arm_adata.layers['BAF']), 0.0, 1.0)
        weights = np.vstack([weights_copy, weights_baf])

    n_bins = stacked.shape[1]
    P = min(max_segments, n_bins)

    cost_matrix, backpointers = optimal_segmentation_dp(stacked.T, P, entry_weights=weights.T)

    # Extract breakpoints for each possible number of segments
    all_breakpoints = {}
    for p in range(P):
        all_breakpoints[p] = extract_breakpoints(backpointers[:, : p + 1])

    n_cells = arm_adata.shape[0]
    winner = select_n_segments(cost_matrix, gamma, n_cells)

    return all_breakpoints, winner


# ---------------------------------------------------------------------------
# Segment table construction
# ---------------------------------------------------------------------------


def breakpoints_to_segments(arm_adatas, arm_results):
    """Convert per-arm breakpoints into a genomic segments DataFrame."""
    rows = []

    for (arm_label, arm_adata), (all_breakpoints, winner) in zip(arm_adatas, arm_results):
        chrom = arm_label[:-1]
        arm_var = arm_adata.var

        boundaries = all_breakpoints[winner]
        assert boundaries[0] == 0
        assert boundaries[-1] == len(arm_var)

        for i in range(len(boundaries) - 1):
            seg_start = arm_var.iloc[boundaries[i]]["start"]
            seg_end = arm_var.iloc[boundaries[i + 1] - 1]["end"]
            rows.append({"chr": chrom, "start": seg_start, "end": seg_end})

    segments = pd.DataFrame(rows).sort_values(["chr", "start"]).reset_index(drop=True)
    return segments


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def find_segments_mspcf(adata, chromosome_regions, cores=1, gamma=0.12, trim_telomere=2, centromere_buffer=2.5, max_segments=40, tcn_only=False):
    """
    Run multi-sample piecewise constant fitting (MS-PCF) segmentation.

    Args:
        adata: AnnData with 'copy' and 'BAF' layers, var with 'chr'/'start'/'end'
        chromosome_regions: dict mapping chromosome name to {p_start, centromere, q_end}
        cores: number of parallel processes
        gamma: penalty per segment (higher = fewer segments)
        trim_telomere: bins to trim from chromosome ends (chrY only)
        centromere_buffer: MB buffer around centromeres to exclude (chrY only)
        max_segments: maximum segments per arm

    Returns:
        DataFrame with columns chr, start, end defining genomic segments
    """
    # Preprocess
    adata = filter_invalid_bins(adata, tcn_only=tcn_only)
    order = adata.var.sort_values(by=["chr", "start"]).index
    adata = adata[:, order].copy()

    # Split into arms
    arm_adatas = split_by_arm(
        adata, chromosome_regions, n_bins_trim_telomere=trim_telomere, centromere_buffer=centromere_buffer * 1e6, tcn_only=tcn_only
    )

    # Run segmentation on each arm
    task_args = [(arm, arm_adata, gamma, max_segments, tcn_only) for (arm, arm_adata) in arm_adatas]

    if cores == 1:
        results = [segment_arm(a) for a in task_args]
    else:
        with Pool(cores) as pool:
            results = pool.map(segment_arm, task_args)

    # Convert breakpoints to segment table
    segments = breakpoints_to_segments(arm_adatas, results)
    return segments


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def calculate_local_baf_variance(adata):
    adata = adata.copy()

    agg_X = np.sum

    agg_layers = {
        'alleleA': np.nansum,
        'alleleB': np.nansum,
        'totalcounts': np.nansum,
    }

    adata.obs['all_cells'] = 1
    adata_pseudobulk = scgenome.tl.aggregate_clusters(adata, agg_X, agg_layers, cluster_field='all_cells')
    with np.errstate(divide='ignore', invalid='ignore'):
        adata_pseudobulk.layers['BAF'] = adata_pseudobulk.layers['alleleB'] / adata_pseudobulk.layers['totalcounts']

    baf = adata_pseudobulk.var[['chr', 'start', 'end']].copy()
    baf['BAF'] = np.array(adata_pseudobulk.layers['BAF'][0])
    baf = baf.sort_values(['chr', 'start']).dropna()

    indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=4)
    fwd = baf['BAF'].rolling(window=indexer, min_periods=1).var()
    rev = baf['BAF'].iloc[::-1].rolling(window=indexer, min_periods=1).var().iloc[::-1]
    baf['local_baf_variance'] = np.minimum(np.nan_to_num(fwd.values, nan=np.inf), np.nan_to_num(rev.values, nan=np.inf))

    adata.var['local_baf_variance'] = baf['local_baf_variance']

    return adata

@click.command()
@click.argument('adata')
@click.argument('output_rebin_adata_filename')
@click.argument('output_segment_adata_filename')
@click.argument('output_segments_csv_filename')
@click.option("--cores", default=1, type=int)
@click.option("--gamma", default=0.4, type=float, help="Penalty for adding a segment")
@click.option("--trim_telomere", default=2, type=int, help="Bins to trim from telomeres (chrY only)")
@click.option("--centromere_buffer", default=2.5, type=float, help="MB buffer around centromeres (chrY only)")
@click.option("--chromosome_regions", required=True, type=click.Path(exists=True), help="JSON file with chromosome arm boundaries {chr: {p_start, centromere: [start, end], q_end}}")
@click.option("--tcn_only", is_flag=True, default=False, help="Segment using total copy number only (no BAF/allele data)")
def main(adata, output_rebin_adata_filename, output_segment_adata_filename, output_segments_csv_filename, cores, gamma, trim_telomere, centromere_buffer, chromosome_regions, tcn_only):

    adata = ad.read_h5ad(adata)
    adata = adata[:, (adata.var['has_allele_cn']) & (adata.var['chr'] != 'Y')].copy()

    with open(chromosome_regions) as f:
        chromosome_regions = json.load(f)

    if tcn_only:
        agg_layers = {"state": 'median'}
        agg_var = {"germline_state": ("germline_state", "median")}
        round_layers = ["state"]
    else:
        adata.layers['totalcounts'] = adata.layers['alleleA'] + adata.layers['alleleB']
        # adata = calculate_local_baf_variance(adata)
        # local_baf_variance_threshold = 0.01
        # adata.var['has_allele_cn'] = (
        #     np.array(np.isfinite(adata.layers['B']).all(axis=0)) &
        #     (adata.var['local_baf_variance'] < local_baf_variance_threshold))

        agg_layers = {"state": 'median', "B": 'median', "A": 'median'}
        agg_var = {
            "has_allele_cn": ("has_allele_cn", np.any),
            "germline_A": ("germline_A", "median"),
            "germline_B": ("germline_B", "median"),
        }
        round_layers = ["state", "B", "A"]

    segments = find_segments_mspcf(
        adata, chromosome_regions, cores=cores, gamma=gamma, trim_telomere=trim_telomere, centromere_buffer=centromere_buffer, tcn_only=tcn_only
    )

    # Rebin to segment-level medians
    segments_adata = scgenome.tl.rebin(
        adata,
        segments,
        agg_layers=agg_layers,
        agg_var=agg_var,
    )

    segments_adata.var.index.name = "segment"
    segments_adata.var["segment"] = segments_adata.var.index
    for layer in round_layers:
        segments_adata.layers[layer] = segments_adata.layers[layer].round()
    if output_segment_adata_filename is not None:
        segments_adata.write(output_segment_adata_filename)

    if output_rebin_adata_filename is not None:
        # Rebin back to 500kb bins
        rebin_adata = scgenome.tl.rebin_regular(
            segments_adata,
            bin_size=500_000,
            outer_join=False,
            agg_layers=agg_layers,
            agg_var={"segment": ("segment", "first")},
        )
        rebin_adata.var.index.name = "bin"

        for col in adata.var.columns:
            rebin_adata.var[col] = adata.var[col]

        rebin_adata.var['gc_null'] = rebin_adata.var['gc_null'].astype(bool)
        rebin_adata.var['is_blacklist'] = rebin_adata.var['is_blacklist'].astype(bool)
        rebin_adata.var['has_allele_cn'] = rebin_adata.var['has_allele_cn'].astype(bool)
        rebin_adata.var['include_snv'] = rebin_adata.var['include_snv'].astype(bool)
        rebin_adata.write(output_rebin_adata_filename)

    segments.to_csv(output_segments_csv_filename, index=False)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    main()
