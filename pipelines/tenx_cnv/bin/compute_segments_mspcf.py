import os
import logging
import sys
import click
import warnings
import json
import numpy as np
import pandas as pd
import anndata as ad
from multiprocessing import Pool
from datetime import datetime
import pyranges as pr

import scgenome.tl


scgenome.refgenome.set_genome_version('grch38')


grch38_centro = {
    'chr1': {'start': 121500001, 'end': 143000000},
    'chr2': {'start': 92000001, 'end': 96000000},
    'chr3': {'start': 88000001, 'end': 98500000},
    'chr4': {'start': 48000001, 'end': 52000000},
    'chr5': {'start': 46000001, 'end': 51500000},
    'chr6': {'start': 58500001, 'end': 62500000},
    'chr7': {'start': 58000001, 'end': 62000000},
    'chr8': {'start': 43000001, 'end': 47000000},
    'chr9': {'start': 42000001, 'end': 61500000},
    'chr10': {'start': 38000001, 'end': 41500000},
    'chr11': {'start': 51000001, 'end': 56000000},
    'chr12': {'start': 33000001, 'end': 38000000},
    'chr13': {'start': 1, 'end': 19000000},
    'chr14': {'start': 1, 'end': 18000000},
    'chr15': {'start': 1, 'end': 20500000},
    'chr16': {'start': 35500001, 'end': 47000000},
    'chr17': {'start': 22500001, 'end': 27500000},
    'chr18': {'start': 15500001, 'end': 21500000},
    'chr19': {'start': 20000001, 'end': 32000000},
    'chr20': {'start': 25500001, 'end': 30500000},
    'chr21': {'start': 1, 'end': 13000000},
    'chr22': {'start': 1, 'end': 17500000},
    'chrX': {'start': 58000001, 'end': 64000000},
    # 'chrY': {'start': 26500001, 'end': 57227415}, 
    'chrY': {'start': 26500001, 'end': 21000000},# HACK
}


def weighted_segmented_piecewise(X, P=2, entry_weights = None, verbose = False):
    """
    Finds P segments (i.e., P-1 internal breakpoints) that divide the columns of X such that the squared error within each segment is minimized.
    Returns:
        -A: np.ndarray of shape (X.shape[0], P) where penalty A[i, p] is the minimum error possible for segmenting X[:i+1] with p segments (i.e., p-1 internal breakpoints)
        -bp: np.ndarray of shape (X.shape[0], P) where bp[i, p] contains the start index (inclusive) of the optimal segment ending at i (inclusive)
    """
    assert np.all(np.logical_or(entry_weights == 0, entry_weights == 1)), "Non-binary entry weights are poorly defined in this implementation"
    
    n, s = X.shape
    segcost_memo = {}
    
    if entry_weights is None:
        entry_weights = np.ones((n, s))

    X_weighted = entry_weights * X
    running_sum = np.cumsum(X_weighted, axis = 0)
    running_denom = np.cumsum(entry_weights, axis = 0)
    
    def segment_cost(i, j):
        """
        Computes the squared error for a closed segment [i, j]
        """
        assert j >= i
        if (i, j) in segcost_memo:
            return segcost_memo[i, j]
        else:
            # identify tracks with NaNs for all bins in this segment
            if i == 0:
                # no second term in "running" expressions
                track_totals = running_denom[j]
                valid_tracks = np.where(track_totals > 0)[0]
                my_mean = (running_sum[j])[valid_tracks] / track_totals[valid_tracks]
                
            else:
                # second term is sum of all preceding elements
                track_totals = running_denom[j] - running_denom[i - 1]
                valid_tracks = np.where(track_totals > 0)[0]
                my_mean = (running_sum[j] - running_sum[i - 1])[valid_tracks] / track_totals[valid_tracks]
                
            result = np.sum(
                np.square(X[i:j + 1, valid_tracks] - my_mean) * entry_weights[i:j+1, valid_tracks]
            )
            segcost_memo[i, j] = result
            return result
    
    # penalty A[i, p] is the minimum error possible for fitting X[:i+1] with p+1 pieces (i.e., p internal breakpoints)
    A = np.zeros((n, P))
    backpoint = np.zeros((n, P), dtype=int)

    A[:, 0] = [segment_cost(0, i) for i in range(n)]

    for p in range(1, P):
        
        # t is the right bound (closed) of the proposed new segment
        for t in range(n):
        
            # t' is the left bound (closed) of the proposed new segment
            # search over t' in [0,t]
            best_cost = np.inf
            best_tprime = None
            for tprime in range(t + 1):
                # compute cost for adding a breakpoint at tprime 
                # i.e., minimum cost for segments [..., [_, tprime - 1], [tprime, t]]
                if tprime == 0:
                    # no prev. segments, avoid underflow in indexing
                    prevcost = 0
                else:
                    prevcost = A[tprime - 1, p - 1]
                cost = prevcost + segment_cost(tprime, t)
                if verbose:
                    print(f"t={t}, p={p}, tprime={tprime}, prevcost={prevcost}, cost={cost}")
                if cost < best_cost:
                    best_cost = cost
                    best_tprime = tprime

            if verbose:
                print(f"At t={t} and p={p}, selected t`={best_tprime}")
            A[t, p] = best_cost
            backpoint[t, p] = best_tprime   # if this throws a TypeError for int(None), then X may have NaNs

    return A, backpoint


def backtrack(bp, verbose = False):
    """
    Backtracks through given backpointer array, starting with the bottom-right corner.
    Returns a list of segment start indices (including the length of the array at the end).
    """
    
    n, p = bp.shape

    starts = [bp[-1, -1]]
    if verbose:
        print(f'Appending value at bp[{n-1}, {p-1}]: {bp[-1, -1]}')
    
    for i in range(p - 2, -1, -1):
        if starts[-1] == 0 and p < n:
            warnings.warn('Found 0-cost prefix, stopping backtracking early. This should only occur on noise-free toy data.')
            break
        
        # Find the start of the best segment ending at prev-1
        if verbose:
            print(f'Appending value at bp[{starts[-1] - 1}, {i}]: {bp[starts[-1] - 1, i]}')
        starts.append(bp[starts[-1] - 1, i])

    if verbose:
        print("Reversing order and appending n")
    thresholds = starts[::-1] + [n]

    assert thresholds[0] == 0, "Error in backtracking: did not get to start of array!"
    return thresholds


def preprocess_data(adata, n_bins_trim_telomere = 2, centromere_buffer_size = 2.5e6):
    """
    adata: AnnData with "copy" layer, "BAF" layer, and chromosome info in var
    n_bins_trum_telomere = int number of bins to ignore at the ends of each chr
    centromere_buffer_size = distance from centromere ends to ignore bins
    """
    
    chr2centro = grch38_centro

    pre_cent_idx = {}
    for i, (ch, df) in enumerate(adata.var.groupby('chr')):
        pre_idx = np.argmax(df.iloc[1:].start.to_numpy() - df.iloc[:-1].end.to_numpy())
        pre_cent_idx[ch] = pre_idx, df.iloc[pre_idx].end, df.iloc[pre_idx + 1].start, df.iloc[pre_idx + 1].start - df.iloc[pre_idx].end
    
    # Break down "copy" layer into per-chrom array
    chr_arr = adata.var.chr.to_numpy()   
    chr_breaks = np.where(chr_arr[:-1] != chr_arr[1:])[0]
    X_by_chr = {}
    my_thresholds = np.concatenate([[0], chr_breaks + 1, [len(chr_arr)]])
    for i in range(len(my_thresholds) - 1):
        start_idx = my_thresholds[i]
        end_idx = my_thresholds[i + 1]
        ch = chr_arr[start_idx + 1]

        X = adata.layers['copy'][:, start_idx:end_idx].copy()
        X = np.nan_to_num(X, 0)
        X_by_chr[ch] = X
    
    X_by_arm = {}
    valid_bins = {}
    
    # Separate into chromosome arms and trim centromere/telomere bins
    for ch, myX in X_by_chr.items():
        ch_var = adata.var.query(f'chr == "{ch}"')
        assert len(ch_var) == myX.shape[1], ch

        # Identify bins within 2.5 MB of centromere or 1 MB of telomere
        cent_start = chr2centro[ch]['start']
        cent_end = chr2centro[ch]['end']
        d = pre_cent_idx[ch]

        N = myX.shape[0]

        if ch in ['chr13', 'chr14', 'chr15', 'chr21', 'chr22', 'chrY']:
            # no bins before the centromere
            start_invalid_region = cent_start - centromere_buffer_size - 5
            end_invalid_region = cent_end + centromere_buffer_size + 5

            # get indices for invalid bins and trim X
            invalid_bin_idx = np.where(
                ((ch_var.start >= start_invalid_region) & (ch_var.start <= end_invalid_region)) |
                ((ch_var.end >= start_invalid_region) & (ch_var.end <= end_invalid_region)))[0]
            my_valid_bins = np.ones(myX.shape[1], dtype = bool)
            if len(invalid_bin_idx) > 0:
                assert invalid_bin_idx[0] == 0, (ch, invalid_bin_idx) # first invalid bin should be at the start of acrocentric chromosome
                assert invalid_bin_idx[-1] < myX.shape[1] - 1, (ch, invalid_bin_idx) # last invalid bin should be internal
                assert np.all(np.diff(invalid_bin_idx) == 1), ch # invalid bins should be contiguous at start of acrocentric chromosome

                my_valid_bins[invalid_bin_idx] = False

            my_valid_bins[(-1 * n_bins_trim_telomere):] = False
            X_q = myX[:, my_valid_bins]            
            X_by_arm[ch + 'q'] = X_q
            valid_bins[ch + 'q'] = my_valid_bins

        else:
            start_invalid_region = min(d[1], cent_start) - centromere_buffer_size - 5
            end_invalid_region = max(d[2], cent_end) + centromere_buffer_size + 5

            # get indices for invalid bins (i.e., centromere regions) and split X
            invalid_bin_idx = np.where(
                ((ch_var.start >= start_invalid_region) & (ch_var.start <= end_invalid_region)) |
                ((ch_var.end >= start_invalid_region) & (ch_var.end <= end_invalid_region)))[0]

            assert invalid_bin_idx[0] > 0, (ch, invalid_bin_idx) # first invalid bin should be internal
            assert invalid_bin_idx[-1] < myX.shape[1] - 1, (ch, invalid_bin_idx) # last invalid bin should be internal
            assert np.all(np.diff(invalid_bin_idx) == 1), ch # invalid bins should be contiguous in center of chromosome

            my_valid_bins_p = np.ones(myX.shape[1], dtype = bool)
            my_valid_bins_q = np.ones(myX.shape[1], dtype = bool)
            
            my_valid_bins_p[:n_bins_trim_telomere] = False
            my_valid_bins_p[invalid_bin_idx[0]:] = False
            X_p = myX[:, my_valid_bins_p]

            my_valid_bins_q[:invalid_bin_idx[-1] + 1] = False
            my_valid_bins_q[(-1 * n_bins_trim_telomere):] = False
            X_q = myX[:, my_valid_bins_q]
            
            X_by_arm[ch + 'p'] = X_p
            X_by_arm[ch + 'q'] = X_q
            valid_bins[ch + 'p'] = my_valid_bins_p
            valid_bins[ch + 'q'] = my_valid_bins_q
            
    outputs = {}
    outputs['X_by_chr'] = X_by_chr
    outputs['valid_bins'] = valid_bins
    outputs['X_by_arm'] = X_by_arm

    modal_cn = adata.obs['mean_ploidy'].to_numpy()
    outputs['modal_cn'] = modal_cn
    outputs['Xnorm_by_arm'] = {k:(v.T/modal_cn).T for k,v in X_by_arm.items()}
                
    return outputs


def run_mspcf_arm_gamma(param, max_P = 40):
    xnorm, gamma = param
    stacked = xnorm
    masknan_weights = np.ones(stacked.shape)
    masknan_weights[np.isnan(stacked)] = 0
    stacked = np.nan_to_num(stacked, nan = 0.5)
    
    A, bp = weighted_segmented_piecewise(stacked.T, P=min(max_P, stacked.shape[1]), entry_weights = masknan_weights.T)
    my_bpsets = {}
    for p in range(A.shape[1]):
        bps = backtrack(bp[:, :p + 1])
        my_bpsets[p] = bps
        
    n_cells = xnorm.shape[0]
    loss_curve = A[-1] + gamma * n_cells * (np.arange(A.shape[1]) + 1)
    winner = np.argmin(loss_curve)

    return A, bp, my_bpsets, winner


def bps2segments(inputs, results, adata):
    """
    Given breakpoints and input bins, map bins to segments and output table of segments.
    """
    startcol = []
    endcol = []
    chrcol = []
    for ch, vb in inputs['valid_bins'].items():
        # subset the adata to the bins given as input to the segmentation
        ch_adata = adata[:, adata.var.chr == ch[:-1]]
        assert ch_adata.shape[1] == len(vb)
        valid_adata = ch_adata[:, vb]

        # retrieve the set of identified breakpoints and do a sanity check
        _, _, bpsets, winner = results[ch]
        my_bps = np.array(bpsets[winner].copy())
        assert my_bps[0] == 0, ch
        assert my_bps[-1] == valid_adata.shape[1], ch
        # decrement the value of the last bp so that it can be used to get the end of the last segment

        # the start of each "breakpoint" bin is a segment start
        segment_starts = valid_adata.var.iloc[my_bps[:-1]].start
        segment_ends = valid_adata.var.iloc[my_bps[1:] - 1].end

        startcol.extend(segment_starts)
        endcol.extend(segment_ends)
        chrcol.extend([ch[:-1]] * len(segment_starts))
    segdf = pd.DataFrame({'chr':chrcol, 'start':startcol, 'end':endcol}).sort_values(by = ['chr', 'start']).reset_index(drop = True)
    return segdf


def find_segments_mspcf(
        adata,
        cores=1,
        gamma=0.12,
        trim_telomere=2,
        centromere_buffer=2.5,
    ):

    # bins must be sorted in genomic order
    adata = adata[:, adata.var.sort_values(by=['chr', 'start']).index].copy()

    inputs = preprocess_data(adata, 
                             n_bins_trim_telomere=trim_telomere,
                             centromere_buffer_size=centromere_buffer * 1e6)

    sorted_ch_keys = sorted(inputs['Xnorm_by_arm'].keys())

    assert cores >= 1, "Number of cores must be positive"
    if cores == 1:
        results = map(run_mspcf_arm_gamma, 
                      [(inputs['Xnorm_by_arm'][ch], gamma) for ch in sorted_ch_keys])
    else:
        with Pool(cores) as p:
            results = p.map(run_mspcf_arm_gamma, 
                            [(inputs['Xnorm_by_arm'][ch], gamma) for ch in sorted_ch_keys])
    results = {k:v for k,v in zip(sorted_ch_keys, results)}

    segments = bps2segments(inputs, results, adata)

    return segments


@click.command()
@click.argument('adata_filename')
@click.argument('output_rebin_adata_filename')
@click.argument('output_segment_adata_filename')
@click.option('cores', '--cores', default=1, type=int)
@click.option('gamma', '--gamma', default=0.4, type=float, help='Penalty for adding a segment')
@click.option('trim_telomere', '--trim_telomere', default=2, type=int, help='Number of bins to trim from telomeres')
@click.option('centromere_buffer', '--centromere_buffer', default=2.5, type=float, help='Number of MB from centromeres to ignore')
def run_mspcf(
        adata_filename,
        output_rebin_adata_filename,
        output_segment_adata_filename,
        cores,
        gamma,
        trim_telomere,
        centromere_buffer,
    ):

    adata = ad.read(adata_filename)

    # filtering based on blacklist bins
    adata = adata[:, ~adata.var['is_blacklist']].copy()

    # remove bins with no information
    invalid_bins = np.all(np.isnan(adata.layers['copy']), axis=0)
    adata = adata[:, ~invalid_bins].copy()

    segments = find_segments_mspcf(
        adata,
        cores=cores,
        gamma=gamma,
        trim_telomere=trim_telomere,
        centromere_buffer=centromere_buffer)
    
    # Rebin to find medians for identified segments
    segments_adata = scgenome.tl.rebin(
        adata,
        segments,
        agg_layers={
            'state': np.nanmedian,
        },
    )
    segments_adata.var.index.name = 'segment'
    segments_adata.var['segment'] = segments_adata.var.index
    segments_adata.layers['state'] = segments_adata.layers['state'].round()

    segments_adata.write(output_segment_adata_filename)

    # Rebin back to 500k bins to get original adata shape    
    rebin_adata = scgenome.tl.rebin_regular(
        segments_adata,
        bin_size=500000,
        outer_join=False,
        agg_layers={
            'state': np.nanmedian,
        },
        agg_var={
            'segment': ('segment', 'first'),
        },
    )
    rebin_adata.var.index.name = 'bin'

    # Restrict to original set of bins
    rebin_adata = rebin_adata[:, adata.var.index.intersection(rebin_adata.var.index)].copy()

    var_cols = [
        'gc',
        'cyto_band_name',
        'cyto_band_giemsa_stain',
        'arm',
        'replication_timing',
    ]
    for col in var_cols:
        rebin_adata.var[col] = adata.var[col]

    rebin_adata.write(output_rebin_adata_filename)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    run_mspcf()

