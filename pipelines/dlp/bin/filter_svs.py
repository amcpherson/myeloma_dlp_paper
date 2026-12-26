import click
import anndata as ad
import numpy as np
import pandas as pd
import logging
import sys

import pandas as pd
import numpy as np
import click
import scgenome
import scipy
import mmdlp.io

memos = {}
def get_adjacent_bins(index_bin, var):
    if index_bin in memos:
        return memos[index_bin]

    # return the 2 bins flanking the index bin, except at the end of chromosomes
    chr = var.loc[index_bin, "chr"]
    start = var.loc[index_bin, "start"]
    end = var.loc[index_bin, "end"]
    var = var[var["chr"] == chr].copy()

    following_bin = var[var["start"] == end + 1]
    preceding_bin = var[var["end"] == start - 1]

    if len(preceding_bin) == 0:
        # at start of chromosome, include following bin only
        assert len(following_bin) == 1, index_bin
        assert var["start"].min() == start, index_bin
        result = [index_bin, following_bin.index[0]]
    elif len(following_bin) == 0:
        assert len(preceding_bin) == 1, index_bin
        assert var["end"].max() == end, index_bin
        result = [preceding_bin.index[0], index_bin]
    else:
        assert len(preceding_bin) == 1, index_bin
        assert len(following_bin) == 1, index_bin
        result = [preceding_bin.index[0], index_bin, following_bin.index[0]]
    memos[index_bin] = result
    return result


def annotate_containing_bins(destruct_breakpoints, bins):
    endpoint1_bins = []
    endpoint2_bins = []
    for _, r in destruct_breakpoints.iterrows():
        # endpoint 1
        bin1 = bins[
            (bins.chr == r.chromosome_1)
            & (bins.start <= r.position_1)
            & (bins.end > r.position_1)
        ]
        assert len(bin1) == 1, r
        endpoint1_bins.append(bin1.index[0])

        bin2 = bins[
            (bins.chr == r.chromosome_2)
            & (bins.start <= r.position_2)
            & (bins.end > r.position_2)
        ]
        assert len(bin2) == 1, r
        endpoint2_bins.append(bin2.index[0])
    destruct_breakpoints["endpoint1_bin"] = endpoint1_bins
    destruct_breakpoints["endpoint2_bin"] = endpoint2_bins

    return destruct_breakpoints


def count_cn_state_changepoints(hmmcopy_adata):
    changepoints = []

    bins = hmmcopy_adata.var
    for c in hmmcopy_adata.obs.index:
        # identify all breakpoint thresholds and tag both flanking bins
        my_state = hmmcopy_adata[:, bins.index][c].layers["state"][0]
        changes = np.where(my_state[:-1] != my_state[1:])[0]

        my_bp = np.zeros(bins.shape[0])
        for bp in changes:
            # check whether flanking bins are on the same chromosome
            if bins.iloc[bp].chr == bins.iloc[bp + 1].chr:
                my_bp[bp] = 1
                my_bp[bp + 1] = 1
        changepoints.append(my_bp)
    changepoints = np.vstack(changepoints)
    hmmcopy_adata.layers["state_changepoints"] = changepoints
    hmmcopy_adata.var["total_state_changepoints"] = np.sum(
        hmmcopy_adata.layers["state_changepoints"], axis=0
    ).astype(int)
    return hmmcopy_adata


@click.command()
@click.option("--reassignment_cna_adata", required=True, type=str)
@click.option("--destruct_counts", required=True, type=str)
@click.option("--destruct_breakpoints", required=True, type=str)
@click.option("--outfile", required=True, type=str)
@click.option(
    "--chromosomes",
    required=False,
    type=str,
    multiple=True,
    default=[str(i) for i in range(1, 23)] + ["X", "Y"],
)
@click.option("--min_unique_reads", required=False, type=int, default=3)
@click.option("--min_copy_changepoint", required=False, type=float, default=1)
@click.option("--patient_id", required=True, type=str)
def main(
    reassignment_cna_adata,
    destruct_counts,
    destruct_breakpoints,
    outfile,
    chromosomes,
    min_unique_reads,
    min_copy_changepoint,
    patient_id,
):
    hmmcopy_adata = ad.read_h5ad(reassignment_cna_adata)
    destruct_counts = pd.read_csv(destruct_counts)
    # annotate_svs.py writes the annotated breakpoints comma-separated
    destruct_breakpoints = pd.read_csv(
        destruct_breakpoints, dtype={"chromosome_1": str, "chromosome_2": str}
    )
    destruct_breakpoints = destruct_breakpoints[
        destruct_breakpoints["chromosome_1"].isin(chromosomes)
        & destruct_breakpoints["chromosome_2"].isin(chromosomes)
    ]
    df = hmmcopy_adata.obs.set_index("brief_cell_id")
    assert "phertilizer_cluster_filtered" not in df.columns
    cluster_col = "reassigned" if "reassigned" in df.columns else "phertilizer_cluster"

    # identify CN bins containing each SV breakpoint
    destruct_breakpoints = destruct_breakpoints[
        destruct_breakpoints["num_unique_reads"] >= min_unique_reads
    ].copy()
    destruct_breakpoints = annotate_containing_bins(
        destruct_breakpoints, hmmcopy_adata.var.copy()
    )

    destruct_counts = destruct_counts[
        destruct_counts["prediction_id"].isin(destruct_breakpoints["prediction_id"])
    ].copy()

    # identify CN state changepoints
    hmmcopy_adata = count_cn_state_changepoints(hmmcopy_adata)

    # go cell by cell and annotate supporting reads
    rows = []

    first_cell_id = hmmcopy_adata.obs.index[0]
    first_brief_cell_id = hmmcopy_adata.obs["brief_cell_id"].iloc[0]
    assert first_cell_id[-1 * len(first_brief_cell_id) :] == first_brief_cell_id
    patient_prefix = first_cell_id[: len(first_cell_id) - len(first_brief_cell_id)]

    for _, r in destruct_counts.iterrows():
        if (
            r["read_count"] > 0
            and patient_prefix + r["cell_id"] in hmmcopy_adata.obs.index
        ):
            endpoint1_bin = destruct_breakpoints.set_index("prediction_id").loc[
                r["prediction_id"], "endpoint1_bin"
            ]
            endpoint2_bin = destruct_breakpoints.set_index("prediction_id").loc[
                r["prediction_id"], "endpoint2_bin"
            ]

            has_state_change_e1 = (
                hmmcopy_adata[patient_prefix + r["cell_id"], endpoint1_bin].layers[
                    "state_changepoints"
                ][0][0]
                == 1
            )
            has_state_change_e2 = (
                hmmcopy_adata[patient_prefix + r["cell_id"], endpoint2_bin].layers[
                    "state_changepoints"
                ][0][0]
                == 1
            )

            copy_change_e1 = np.max(
                np.abs(
                    np.diff(
                        hmmcopy_adata[
                            patient_prefix + r["cell_id"],
                            get_adjacent_bins(
                                destruct_breakpoints.set_index("prediction_id").loc[
                                    r["prediction_id"], "endpoint1_bin"
                                ],
                                hmmcopy_adata.var,
                            ),
                        ].layers["copy"]
                    )
                )
            )
            copy_change_e2 = np.max(
                np.abs(
                    np.diff(
                        hmmcopy_adata[
                            patient_prefix + r["cell_id"],
                            get_adjacent_bins(
                                destruct_breakpoints.set_index("prediction_id").loc[
                                    r["prediction_id"], "endpoint2_bin"
                                ],
                                hmmcopy_adata.var,
                            ),
                        ].layers["copy"]
                    )
                )
            )
            if np.isnan(copy_change_e1):
                copy_change_e1 = 0
            if np.isnan(copy_change_e2):
                copy_change_e2 = 0

            rows.append(
                {
                    "patient_id": patient_id,
                    "cell_id": r.cell_id,
                    "prediction_id": r.prediction_id,
                    "read_count": r.read_count,
                    "endpoint1_bin": endpoint1_bin,
                    "endpoint2_bin": endpoint2_bin,
                    "endpoint1_state_change": has_state_change_e1,
                    "endpoint2_state_change": has_state_change_e2,
                    "endpoint1_copy_change": copy_change_e1,
                    "endpoint2_copy_change": copy_change_e2,
                }
            )

    # select SV breakpoints that correspond to copy number changepoints
    cell_sv_counts = pd.DataFrame(rows, columns=['patient_id', 'cell_id', 'prediction_id', 'read_count', 'endpoint1_bin', 'endpoint2_bin', 'endpoint1_state_change', 'endpoint2_state_change', 'endpoint1_copy_change', 'endpoint2_copy_change'])
    cell_sv_counts = cell_sv_counts[
        cell_sv_counts["endpoint1_state_change"]
        | cell_sv_counts["endpoint2_state_change"]
        | (cell_sv_counts["endpoint1_copy_change"] > min_copy_changepoint)
        | (cell_sv_counts["endpoint2_copy_change"] > min_copy_changepoint)
    ].copy()

    destruct_breakpoints = destruct_breakpoints[
        destruct_breakpoints["prediction_id"].isin(
            cell_sv_counts["prediction_id"].unique()
        )
    ].copy()

    cell_sv_counts["cluster_id"] = (patient_prefix + cell_sv_counts["cell_id"]).map(
        hmmcopy_adata.obs[cluster_col]
    )

    clone_ids = df[cluster_col].unique()
    new_cols = {
        f"clone{clone}_{field}": []
        for clone in clone_ids
        for field in ["reads", "supporting_cells", "coverage", "total_cells"]
    }
    for prediction_id in destruct_breakpoints["prediction_id"]:
        pred_df = cell_sv_counts[cell_sv_counts["prediction_id"] == prediction_id]
        for clone in clone_ids:
            clone_df = pred_df[pred_df.cluster_id == clone]
            if len(clone_df) > 0:
                new_cols[f"clone{clone}_reads"].append(clone_df.read_count.sum())
                new_cols[f"clone{clone}_supporting_cells"].append(len(clone_df))
            else:
                new_cols[f"clone{clone}_reads"].append(0)
                new_cols[f"clone{clone}_supporting_cells"].append(0)
            new_cols[f"clone{clone}_coverage"].append(
                df.groupby(cluster_col, observed=True).coverage_depth.sum().loc[clone]
            )
            new_cols[f"clone{clone}_total_cells"].append(
                df.groupby(cluster_col, observed=True).size()[clone]
            )

    for c, col in new_cols.items():
        destruct_breakpoints[c] = col
    mmdlp.io.to_csv(destruct_breakpoints, outfile, index=False)
    # destruct_breakpoints.to_csv(project_dir + f'/data/dlp/filtered_snvs/filtered_svs/manual/{patient_id}_filtered_svs.csv.gz')


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    main()
