import click
import pandas as pd
import anndata as ad
import numpy as np
import logging
import sys
import wgs_analysis.snvs.mutsig
import wgs_analysis.annotation.position
import mmdlp.snvs
import mmdlp.io


def convert_phertilizer_snvs_mmsig(phertdf, ref_genome_fasta):
    fields = ["chromosome", "position", "ref", "alt", "cn_bin"]
    cols = {k: [] for k in fields}

    for x in phertdf.mutation:
        if "-" in x:
            c = x.split("-")[0].split("_")[1]
            pos = int(x.split("-")[1].split(":")[0])
            r2a = x.split(":")[1]
        else:
            c = x.split(":")[0].split("_")[1]
            pos = int(x.split(":")[1])
            r2a = x.split(":")[2]

        ref, alt = r2a.split(">")
        start = pos - int(pos % 5e5) + 1
        end = start + int(5e5) - 1

        cols["chromosome"].append(c)
        cols["position"].append(pos)
        cols["ref"].append(ref)
        cols["alt"].append(alt)
        cols["cn_bin"].append(f"{c}:{start}-{end}")
    for k, col in cols.items():
        phertdf[k] = col

    phertdf = phertdf.rename(columns={"chromosome": "chrom", "position": "coord"})

    phertdf = wgs_analysis.snvs.mutsig.calculate_tri_nucleotide_context(
        phertdf, ref_genome_fasta
    )
    phertdf = wgs_analysis.annotation.position.annotate_adjacent_distance(phertdf)

    phertdf = phertdf.rename(
        columns={
            "chrom": "chromosome",
            "coord": "position",
            "phertilizer_cluster": "block_assignment",
        }
    )
    phertdf["is_apobec_snv"] = phertdf.apply(
        lambda row: mmdlp.snvs.is_apobec_snv(
            row["ref"], row["alt"], row["tri_nucleotide_context"]
        ),
        axis=1,
    )
    phertdf = phertdf.drop(columns=["mutation"])
    return phertdf


@click.command()
@click.option(
    "--raw_adata",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=str),
    help="Path to the raw AnnData object.",
)
@click.option(
    "--ref_genome_fasta",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=str),
    help="Path to reference genome fasta",
)
@click.option(
    "--phertilizer_cell_ids",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=str),
    help="Path to the CSV file containing Phertilizer cell IDs.",
)
@click.option(
    "--phertilizer_cells",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=str),
    help="Path to the CSV file containing Phertilizer cell clusters.",
)
@click.option(
    "--phertilizer_snvs",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=str),
    help="Path to the CSV file containing Phertilizer SNV clusters.",
)
@click.option(
    "--sbmclone_cells",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=str),
    help="Path to the CSV file containing SBMClone cell clusters.",
)
@click.option(
    "--sbmclone_snvs",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=str),
    help="Path to the CSV file containing SBMClone SNV clusters.",
)
@click.option(
    "--output_sbmclone",
    required=True,
    type=click.Path(dir_okay=False, path_type=str),
    help="Path to save the output SBMClone SNVs CSV file.",
)
@click.option(
    "--output_phertilizer",
    required=True,
    type=click.Path(dir_okay=False, path_type=str),
    help="Path to save the output Phertilizer SNVs CSV file.",
)
@click.option(
    "--output_adata",
    required=False,
    type=click.Path(dir_okay=False, path_type=str),
    help="Path to save the output AnnData object.",
)
def create_mmsig_inputs(
    raw_adata,
    ref_genome_fasta,
    phertilizer_cell_ids,
    phertilizer_cells,
    phertilizer_snvs,
    sbmclone_cells,
    sbmclone_snvs,
    output_adata,
    output_sbmclone,
    output_phertilizer,
):
    adata = ad.read_h5ad(raw_adata)
    adata.var["total_reads"] = np.array(adata.layers["total"].sum(axis=0))[0].astype(
        int
    )

    phertilizer_cell_ids = pd.read_csv(phertilizer_cell_ids)
    phertilizer_cells = pd.read_csv(phertilizer_cells)
    phertilizer_snvs = pd.read_csv(phertilizer_snvs)
    phertilizer_snvs["mutation_id"] = [
        r.mutation.split("_")[1] for _, r in phertilizer_snvs.iterrows()
    ]
    phertilizer_snvs = phertilizer_snvs.rename(columns={'cluster':'phertilizer_cluster'})
    adata.var = adata.var.merge(phertilizer_snvs[['mutation_id', 'phertilizer_cluster']], left_index=True, right_on='mutation_id',
                            how='left').set_index('mutation_id')


    sbmclone_cells = pd.read_csv(sbmclone_cells)
    sbmclone_snvs = pd.read_csv(sbmclone_snvs)
    # follow whichever convention in input data for SNV IDs
    if "-" in adata.var.index[0]:
        sbmclone_snvs["mutation_id"] = [
            f"{r.chromosome}-{r.position}:{r.ref}>{r.alt}"
            for _, r in sbmclone_snvs.iterrows()
        ]
    else:
        sbmclone_snvs["mutation_id"] = [
            f"{r.chromosome}:{r.position}:{r.ref}>{r.alt}"
            for _, r in sbmclone_snvs.iterrows()
        ]
    sbmclone_snvs = sbmclone_snvs.rename(columns={'block_assignment':'sbmclone_cluster_id'})
    adata.var = adata.var.merge(sbmclone_snvs[['mutation_id', 'sbmclone_cluster_id']], left_index=True, right_on='mutation_id',
                            how='left').set_index('mutation_id')
                            
    output_cols = [
        "chromosome",
        "position",
        "block_assignment",
        "ref",
        "alt",
        "cn_bin",
        "tri_nucleotide_context",
        "adjacent_distance",
        "is_apobec_snv",
    ]
    phertilizer_csv = convert_phertilizer_snvs_mmsig(phertilizer_snvs, ref_genome_fasta)
    mmdlp.io.to_csv(phertilizer_csv[output_cols], output_phertilizer, index=False)

    sbmclone_csv = adata.var.reset_index(names="mutation_id").dropna().rename(columns={'sbmclone_cluster_id':'block_assignment'})
    mmdlp.io.to_csv(sbmclone_csv[output_cols], output_sbmclone, index=False)

    if output_adata is not None:
        adata.write(output_adata)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    create_mmsig_inputs()
