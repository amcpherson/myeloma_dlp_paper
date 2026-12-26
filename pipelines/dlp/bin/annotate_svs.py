#!/usr/bin/env python3

import os
import click
import pandas as pd
import numpy as np
import logging
import pyBigWig
import pyranges as pr

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def annotate_mappability(svs_df, mappability_bw, window_size=200):
    """
    Annotate SVs with mappability scores from a bigwig file using strand-oriented regions.

    Args:
        svs_df: DataFrame with SV breakpoints (must have columns: chromosome_1, position_1, chromosome_2, position_2, strand_1, strand_2)
        mappability_bw: Path to mappability bigwig file
        window_size: Size of region to check (default 200bp)

    Returns:
        DataFrame with mappability annotations added ('mappability_1' and 'mappability_2' columns)
    """
    logger.info(f"Annotating SVs with mappability scores (window_size={window_size}bp)...")

    svs_df = svs_df.copy()

    # Initialize mappability columns
    svs_df['mappability_1'] = np.nan
    svs_df['mappability_2'] = np.nan

    # Open the bigwig file
    bw = pyBigWig.open(mappability_bw)

    # Get mappability scores for each breakpoint region
    for idx, row in svs_df.iterrows():
        for bp_end in ('1', '2'):
            chrom = str(row['chromosome_' + bp_end])
            pos = int(row['position_' + bp_end])
            strand = row['strand_' + bp_end]

            if not chrom.startswith('chr'):
                chrom = 'chr' + chrom

            # Check if chromosome exists in bigwig
            if chrom not in bw.chroms():
                logger.warning(f"Chromosome {chrom} not found in mappability bigwig file")
                continue

            # Calculate region based on strand
            if strand == '+':
                start = pos - window_size
                end = pos
            else:
                start = pos
                end = pos + window_size
                
            # Get mean mappability score across the region
            score = bw.stats(chrom, start, end, type='mean')[0]
            svs_df.at[idx, 'mappability_' + bp_end] = score

    bw.close()

    logger.info(f"Annotated {len(svs_df)} SVs with mappability scores")

    return svs_df


def annotate_blacklist(svs_df, blacklist_bed, window_size=200):
    """
    Annotate SVs with blacklist overlap information based on strand-oriented regions.

    Args:
        svs_df: DataFrame with SV breakpoints (must have columns: chromosome_1, position_1, chromosome_2, position_2, strand_1, strand_2)
        blacklist_bed: Path to blacklist BED file
        window_size: Size of region to check (default 200bp)

    Returns:
        DataFrame with blacklist annotations added ('blacklist_fraction_1' and 'blacklist_fraction_2' columns)
    """
    logger.info(f"Annotating SVs with blacklist overlap (window_size={window_size}bp)...")

    svs_df = svs_df.copy()

    # Initialize blacklist fraction columns
    svs_df['blacklist_fraction_1'] = 0.0
    svs_df['blacklist_fraction_2'] = 0.0

    # Load blacklist regions using pyranges
    blacklist = pr.read_bed(blacklist_bed)

    # Prepare breakpoint dataframes in a loop
    bp_dfs = []
    for bp_end in ('1', '2'):
        bp_df = svs_df[[f'chromosome_{bp_end}', f'position_{bp_end}', f'strand_{bp_end}']].copy()
        
        # Calculate start/end based on strand
        bp_df['Start'] = np.where(
            bp_df[f'strand_{bp_end}'] == '+',
            bp_df[f'position_{bp_end}'] - window_size,
            bp_df[f'position_{bp_end}']
        )
        bp_df['End'] = np.where(
            bp_df[f'strand_{bp_end}'] == '+',
            bp_df[f'position_{bp_end}'],
            bp_df[f'position_{bp_end}'] + window_size
        )
        
        bp_df = bp_df[[f'chromosome_{bp_end}', 'Start', 'End']].copy()
        bp_df.columns = ['Chromosome', 'Start', 'End']
        bp_df['Chromosome'] = bp_df['Chromosome'].astype(str)
        if not bp_df['Chromosome'].str.startswith('chr').all():
            bp_df['Chromosome'] = 'chr' + bp_df['Chromosome']
        bp_df['idx'] = range(len(bp_df))
        bp_df['bp_type'] = f'bp{bp_end}'
        bp_dfs.append(bp_df)

    # Combine both breakpoints
    all_bp_df = pd.concat(bp_dfs, ignore_index=True)
    all_breakpoints = pr.PyRanges(all_bp_df)

    # Find overlaps with blacklist
    overlaps = all_breakpoints.overlap(blacklist)

    # Process overlaps to calculate fraction coverage
    if len(overlaps) > 0:
        overlaps_df = overlaps.df
        
        # Group overlaps by breakpoint index and type to sum total overlap length
        for (idx, bp_type), group in overlaps_df.groupby(['idx', 'bp_type']):
            # Sum the overlap lengths from all overlapping blacklist regions
            total_overlap_length = 0
            for _, overlap_row in group.iterrows():
                overlap_length = overlap_row['End'] - overlap_row['Start']
                total_overlap_length += overlap_length
            
            # Get original region length
            region_length = window_size
            fraction = total_overlap_length / region_length
            
            # Extract breakpoint number from bp_type (e.g., 'bp1' -> '1')
            bp_num = bp_type[-1]
            svs_df.at[idx, f'blacklist_fraction_{bp_num}'] = fraction

    logger.info(f"Annotated {len(svs_df)} SVs with blacklist overlap fractions")
    return svs_df


@click.command()
@click.option("--svs_breakpoints", required=True, type=str, help="Path to input SVs breakpoints CSV file")
@click.option("--mappability_bw", required=True, type=str, help="Path to mappability bigwig file")
@click.option("--blacklist_bed", required=True, type=str, help="Path to blacklist BED file")
@click.option("--output_breakpoints", required=True, type=str, help="Path to output annotated breakpoints CSV file")
def main(svs_breakpoints, mappability_bw, blacklist_bed, output_breakpoints):
    """
    Annotate structural variants with mappability and blacklist information.
    """
    logger.info("Starting SV annotation pipeline")
    logger.info(f"Input breakpoints: {svs_breakpoints}")
    logger.info(f"Mappability: {mappability_bw}")
    logger.info(f"Blacklist: {blacklist_bed}")
    logger.info(f"Output breakpoints: {output_breakpoints}")

    # Load SVs breakpoints data
    logger.info("Loading SVs breakpoints data...")
    breakpoints_df = pd.read_csv(svs_breakpoints, dtype={'chromosome_1': str, 'chromosome_2': str}, sep='\t')
    logger.info(f"Loaded {len(breakpoints_df)} SV breakpoints")

    # Annotate breakpoints with mappability and blacklist
    breakpoints_df = annotate_mappability(breakpoints_df, mappability_bw)
    breakpoints_df = annotate_blacklist(breakpoints_df, blacklist_bed)

    # Save annotated breakpoints
    logger.info(f"Saving annotated breakpoints to {output_breakpoints}")
    breakpoints_df.to_csv(output_breakpoints, index=False)

    logger.info("SV annotation completed successfully")


if __name__ == "__main__":
    main()