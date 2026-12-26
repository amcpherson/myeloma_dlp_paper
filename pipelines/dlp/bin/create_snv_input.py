import click
import anndata as ad
import numpy as np
import pandas as pd
import logging
import sys
from scipy.sparse import save_npz
import pickle
import pysam
from scipy.sparse import load_npz
import gzip

from scgenome.utils import create_sparse_matrices
import wgs_analysis.snvs.mutsig
import wgs_analysis.annotation.position
import mmdlp.snvs


def create_raw_snv_adata_from_files(
    snvs_csv, cells_csv, alt_counts_npz, ref_counts_npz
):
    sbmclone_alt = load_npz(alt_counts_npz)
    sbmclone_ref = load_npz(ref_counts_npz)

    sbmclone_cells = pd.read_csv(cells_csv)
    sbmclone_snvs = pd.read_csv(snvs_csv)

    sbmclone_cells = sbmclone_cells.set_index("cell_id")
    sbmclone_cells.index.name = "brief_cell_id"

    # Backwards compatibility
    if "snv_id" not in sbmclone_snvs.columns:
        sbmclone_snvs["snv_id"] = (
            sbmclone_snvs["chromosome"]
            + ":"
            + sbmclone_snvs["position"].astype(str)
            + ":"
            + sbmclone_snvs["ref"]
            + ">"
            + sbmclone_snvs["alt"]
        )

    sbmclone_snvs.set_index("snv_id", inplace=True)

    adata = ad.AnnData(
        obs=sbmclone_cells,
        var=sbmclone_snvs,
        layers={
            "alt": sbmclone_alt,
            "ref": sbmclone_ref,
        },
        dtype=int,
    )

    adata.layers["total"] = adata.layers["alt"] + adata.layers["ref"]

    adata.obs["sbmclone_cluster_id"] = adata.obs["block_assignment"]

    return adata


def annotate_cn(adata, cn_adata, ref_genome_fasta):
    # Subset sbmclone adata to those in the signals adata
    adata = adata[cn_adata.obs["brief_cell_id"].values].copy()

    cn_adata = cn_adata.copy()
    cn_adata.obs = cn_adata.obs.reset_index().set_index("brief_cell_id")

    # Add CN information to snv adata
    adata = mmdlp.snvs.add_cn_bin(adata, cn_adata.var.reset_index())
    adata.layers["state"] = cn_adata[adata.obs.index, adata.var["cn_bin"].values].layers["state"]
    adata.layers["A"] = cn_adata[adata.obs.index, adata.var["cn_bin"].values].layers["A"]
    adata.layers["B"] = cn_adata[adata.obs.index, adata.var["cn_bin"].values].layers["B"]
    adata.obs["cell_id"] = cn_adata.obs.loc[adata.obs.index, "cell_id"]
    adata.obs = adata.obs.reset_index().set_index("cell_id")

    # Annotation SNVs
    adata.var["chrom"] = adata.var["chromosome"]
    adata.var["coord"] = adata.var["position"]
    adata.var = wgs_analysis.snvs.mutsig.calculate_tri_nucleotide_context(
        adata.var, ref_genome_fasta
    )
    adata.var = wgs_analysis.annotation.position.annotate_adjacent_distance(adata.var)
    adata.var.drop(["chrom", "coord"], axis=1, inplace=True)

    adata.var["is_apobec_snv"] = adata.var.apply(
        lambda row: mmdlp.snvs.is_apobec_snv(
            row["ref"], row["alt"], row["tri_nucleotide_context"]
        ),
        axis=1,
    )
    return adata


def prepare_sbmclone_input(snv_adata):
    df1 = (
        snv_adata.to_df("alt")
        .unstack()
        .astype(int)
        .reset_index()
        .rename(columns={0: "alt_count"})
    )
    df2 = (
        snv_adata.to_df("ref")
        .unstack()
        .astype(int)
        .reset_index()
        .rename(columns={0: "ref_count"})
    )
    snv_counts = df1.merge(df2).merge(
        snv_adata.var[
            [
                "chromosome",
                "position",
                "ref",
                "alt",
                "tri_nucleotide_context",
                "adjacent_distance",
            ]
        ],
        left_on="snv_id",
        right_index=True,
    )

    snv_counts["genotype"] = (snv_counts.alt_count > 0) * 1

    matrices, index, columns = create_sparse_matrices(
        snv_counts, "cell_id", "snv_id", ["alt_count", "ref_count", "genotype"]
    )

    snv_info = (
        snv_counts[["chromosome", "position", "ref", "alt", "snv_id"]]
        .drop_duplicates()
        .set_index("snv_id")
    )
    snv_info_columns = (
        snv_info.loc[columns, :]
        .set_index(["chromosome", "position", "ref", "alt"])
        .index
    )

    return (
        matrices["genotype"],
        matrices["ref_count"],
        matrices["alt_count"],
        index,
        snv_info_columns,
    )


def create_phertilizer_input(
    cna_adata, snv_adata, snv_filename, total_filename, cell_list
):
    """
    inputs:
        cna_adata: anndata object with the signals for each cell
        snv_adata: anndata object with the snv counts for each cell
        snv_filename: output filename for snv counts table
        total_filename: output filename for binned total counts table
        cell_list: output filename for cell list
    """
    cell_ids = cna_adata.obs.index.intersection(snv_adata.obs.index).values
    snv_adata = snv_adata[cell_ids].copy()
    cna_adata = cna_adata[cell_ids].copy()

    # Integer cell ids
    snv_adata.obs["cell_idx"] = np.arange(snv_adata.shape[0])
    cna_adata.obs["cell_idx"] = snv_adata.obs["cell_idx"]

    # Create CN bins table
    bins_table = cna_adata.to_df().fillna(0).astype(int)
    bins_table.index = cna_adata.obs.loc[bins_table.index, "cell_idx"]
    bins_table.index.name = "cell"
    bins_table.to_csv(total_filename, sep="\t")

    # Create snv table
    snv_table = (
        snv_adata.to_df("alt")
        .melt(ignore_index=False, value_name="variant_reads")
        .set_index("snv_id", append=True)
    )
    snv_table["total_reads"] = (
        snv_adata.to_df("total")
        .melt(ignore_index=False, value_name="total")
        .set_index("snv_id", append=True)["total"]
    )
    snv_table = snv_table[snv_table.total_reads > 0]
    snv_table.reset_index(inplace=True)

    snv_table["chromosome"] = snv_adata.var.loc[
        snv_table["snv_id"], "chromosome"
    ].values
    snv_table["alt"] = snv_adata.var.loc[snv_table["snv_id"], "alt"].values
    snv_table["cell_idx"] = snv_adata.obs.loc[snv_table["cell_id"], "cell_idx"].values

    # Add dummy entries for cells that do not otherwise appear in the SNV table 
    seen_cells = set(snv_table['cell_idx'].unique())

    dummy_mutation = snv_table.iloc[0].to_dict().copy()
    dummy_mutation['variant_reads'] = 0
    dummy_mutation['total_reads'] = 0
    dummy_rows = []

    for cell_id in bins_table.index:
        if cell_id not in seen_cells:
            dummy_row = dummy_mutation.copy()
            dummy_row['cell_idx'] = cell_id
            dummy_rows.append(dummy_row)
            seen_cells.add(cell_id)

    snv_table = pd.concat([snv_table, pd.DataFrame(dummy_rows)]).reset_index(drop=True)
    snv_table[
        ["chromosome", "snv_id", "cell_idx", "alt", "variant_reads", "total_reads"]
    ].to_csv(snv_filename, index=False, sep="\t")

    # Write out cell index mapping
    snv_adata.obs.reset_index()[["cell_id", "cell_idx"]].to_csv(cell_list, index=False)


def read_mutect(filename):
    snv_rows = []

    with pysam.VariantFile(filename) as f:
        for record in f.fetch():
            if (
                len(record.alts) == 1
                and len(record.alts[0]) == 1
                and len(record.ref) == 1
                and record.filter.items()[0][0] == "PASS"
            ):
                snv_id = f"{record.chrom}:{record.pos}:{record.ref}>{record.alts[0][0]}"
                assert len(record.info["TLOD"]) == 1

                snv_rows.append(
                    {
                        "snv_id": snv_id,
                        "chr": record.chrom,
                        "pos": record.pos,
                        "ref": record.ref,
                        "alt": record.alts[0][0],
                        "TLOD": record.info["TLOD"][0],
                    }
                )

    snvdf = pd.DataFrame(snv_rows)
    return snvdf

def read_museq(filename):
    if filename.endswith('.vcf.gz'):
        with gzip.open(filename) as f:
            for line in f.readlines():
                if line.decode('utf-8').startswith('#CHROM'):
                    header_line = line.decode('utf-8')
                    break    
    else:
        with open(filename) as f:
            for line in f.readlines():
                if line.startswith('#CHROM'):
                    header_line = line
                    break
    colnames = header_line.strip().split()
    museq = pd.read_csv(filename, comment='#', sep='\t', names=colnames, dtype={'#CHROM':str},
                        usecols=['#CHROM', 'POS', 'REF', 'ALT', 'FILTER'])
    return museq

@click.command()
@click.option("--cna_adata", required=True, type=str)
@click.option("--snvs_csv", required=True, type=str)
@click.option("--cells_csv", required=True, type=str)
@click.option("--alt_counts_npz", required=True, type=str)
@click.option("--ref_counts_npz", required=True, type=str)
@click.option("--output_adata", required=True, type=str)
@click.option("--mutect_vcf", required=True, type=str, multiple=True)
@click.option("--museq_vcf", required=True, type=str, multiple=True)
@click.option("--phertilizer_snvs", required=True, type=str)
@click.option("--phertilizer_total", required=True, type=str)
@click.option("--phertilizer_celllist", required=True, type=str)
@click.option("--sbmclone_matrix", required=True, type=str)
@click.option("--sbmclone_cells", required=True, type=str)
@click.option("--sbmclone_snvs", required=True, type=str)
@click.option("--ref_genome_fasta", required=True, type=str)
@click.option(
    "--max_loh_allowed",
    required=False,
    type=float,
    default=0.05,
    help="Maximum allowed LOH heterogeneity for a bin to be included in the analysis",
)
@click.option(
    "--min_alt_reads",
    required=False,
    type=int,
    default=0,
    help="Minimum number of alternate reads to consider an SNV",
)
@click.option(
    "--min_tlod",
    required=False,
    type=float,
    default=0,
    help="Minimum Mutect TLOD to consider an SNV with insufficient VAF",
)
@click.option(
    "--min_vaf",
    required=False,
    type=float,
    default=0,
    help="Minimum VAF to consider an SNV with insufficient TLOD",
)
def create_snv_input(
    cna_adata,
    output_adata,
    mutect_vcf,
    museq_vcf,
    snvs_csv,
    cells_csv,
    alt_counts_npz,
    ref_counts_npz,
    phertilizer_snvs,
    phertilizer_total,
    phertilizer_celllist,
    sbmclone_matrix,
    sbmclone_cells,
    sbmclone_snvs,
    ref_genome_fasta,
    max_loh_allowed,
    min_alt_reads,
    min_tlod,
    min_vaf,
):

    # formerly create_raw_sbmclone_anndata.py
    snv_adata = create_raw_snv_adata_from_files(
        snvs_csv, cells_csv, alt_counts_npz, ref_counts_npz
    )
    # drop columns with isabl SBMClone results to avoid confusion
    snv_adata.obs = snv_adata.obs.drop(columns=snv_adata.obs.columns.intersection(['block_assignment', 'mean_cell_block_ari', 'mean_snv_block_ari', 'sbmclone_cluster_id']))
    snv_adata.var = snv_adata.var.drop(columns=snv_adata.var.columns.intersection(['block_assignment', 'mean_cell_block_ari', 'mean_snv_block_ari']))

    # formerly create_sbmclone_anndata.py
    cna_adata = ad.read_h5ad(cna_adata)
    snv_adata = annotate_cn(snv_adata, cna_adata, ref_genome_fasta)

    # load additional SNV data from mutect VCF
    if isinstance(mutect_vcf, str):
        snvdf = read_mutect(mutect_vcf)
    else:
        snvdf = pd.concat([read_mutect(f) for f in mutect_vcf], ignore_index=True)

    if isinstance(museq_vcf, str):
        museq_df = read_museq(museq_vcf)
    else:
        museq_df = pd.concat([read_museq(f) for f in museq_vcf], ignore_index=True)
    museq_df['snv_id'] = museq_df['#CHROM'] + ':' + museq_df['POS'].astype(str) + ':' + museq_df['REF'] + '>' + museq_df['ALT']
    # make sure that only these columns are present to avoid issues with duplicate handling
    assert set(museq_df.columns) == set(['#CHROM', 'ALT', 'FILTER', 'POS', 'REF', 'snv_id']), f"Museq VCF columns are not as expected: expected ['#CHROM', 'ALT', 'FILTER', 'POS', 'REF', 'snv_id'], got {museq_df.columns}"
    # duplicates were marked as PASS in at least one sample, so they have at least some non-indel supporting reads
    museq_df.loc[museq_df.duplicated(subset='snv_id', keep=False), 'FILTER'] = 'PASS'
    museq_df = museq_df.drop_duplicates()
    museq_df = museq_df.set_index('snv_id')

    orig_index = snv_adata.var.index.copy()
    snv_adata.var.index = [s.replace("-", ":") for s in snv_adata.var.index]
    snv_adata.var = (
        snv_adata.var.merge(
            # handle the case in which an SNV appears in multiple VCFs with different TLOD values
            snvdf.groupby('snv_id')['TLOD'].max().reset_index(), 
            left_index=True, right_on="snv_id", how="left"
        )
        .set_index("snv_id")
        .loc[snv_adata.var.index]
    )
    snv_adata.var['museq_filter'] = museq_df['FILTER']
    snv_adata.var['museq_filter'] = snv_adata.var['museq_filter'].fillna('missing')
    snv_adata.var.index = orig_index
    assert snv_adata.var['TLOD'].isna().sum() == 0, "Found missing TLOD values after merging with mutect VCF -- may have mismatch between SBMClone and variantcalling runs"

    # Remove SNVs without any alt reads
    snv_adata.var["total_alt_reads"] = (
        snv_adata.layers["alt"].toarray().sum(axis=0).astype(int)
    )
    snv_adata = snv_adata[:, snv_adata.var["total_alt_reads"] > 0].copy()

    # filter SNVs to those in bins without LOH heterogeneity
    snv_adata.var["prop_a_loh"] = np.mean(snv_adata.layers["A"] == 0, axis=0)
    snv_adata.var["prop_b_loh"] = np.mean(snv_adata.layers["B"] == 0, axis=0)
    snv_adata.var["prop_copy_1"] = np.mean(
        snv_adata.layers["state"] == 1, axis=0
    )
    snv_adata.var["homogeneous_loh"] = np.logical_and(
        np.logical_and(
            np.logical_or(
                snv_adata.var.prop_copy_1 == 1,
                snv_adata.var.prop_copy_1 < max_loh_allowed,
            ),
            np.logical_or(
                snv_adata.var.prop_a_loh == 1,
                snv_adata.var.prop_a_loh < max_loh_allowed,
            ),
        ),
        np.logical_or(
            snv_adata.var.prop_b_loh == 1,
            snv_adata.var.prop_b_loh < max_loh_allowed,
        ),
    )


    snv_adata.var["total_reads"] = (
        snv_adata.layers["total"].toarray().sum(axis=0).astype(int)
    )
    snv_adata.var["VAF"] = snv_adata.var.total_alt_reads / np.maximum(
        1, snv_adata.var.total_reads
    )

    snv_adata.var["include_snv"] = np.logical_and(
        snv_adata.var["homogeneous_loh"],
        np.logical_and(
            snv_adata.var["museq_filter"] == 'PASS',
            np.logical_and(
                snv_adata.var["total_alt_reads"] >= min_alt_reads,
                np.logical_or(
                    snv_adata.var["TLOD"] >= min_tlod,
                    snv_adata.var["VAF"] >= min_vaf,
                ),
            ),
        ),
    )
    snv_adata.write(output_adata)

    snv_adata = snv_adata[:, snv_adata.var["include_snv"]].copy()

    print('SNV adata:', snv_adata.shape, snv_adata.obs.index[:5])
    print('CNA adata:', cna_adata.shape, cna_adata.obs.index[:5])

    # make sure both tables use the same cells
    shared_cells = sorted(
        set(snv_adata.obs.index).intersection(set(cna_adata.obs.index))
    )
    snv_adata = snv_adata[shared_cells].copy()
    cna_adata = cna_adata[shared_cells].copy()

    create_phertilizer_input(
        cna_adata,
        snv_adata,
        phertilizer_snvs,
        phertilizer_total,
        phertilizer_celllist,
    )

    M, _, _, cells, snvs = prepare_sbmclone_input(snv_adata)
    save_npz(sbmclone_matrix, M)
    pd.DataFrame(index=cells).to_csv(sbmclone_cells)
    pd.DataFrame(index=snvs).to_csv(sbmclone_snvs)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    create_snv_input()
