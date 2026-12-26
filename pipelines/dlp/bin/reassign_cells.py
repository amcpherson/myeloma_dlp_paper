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


def get_block_means(
    snv_adata, obs_field="sbmclone_cluster_id", var_field="block_assignment"
):
    snv_adata.layers["is_present"] = (snv_adata.layers["alt"] > 0) * 1

    snv_adata.var[var_field] = snv_adata.var[var_field].astype(int)

    block_means = (
        snv_adata.to_df("is_present")
        .set_index(snv_adata.obs[obs_field], append=True)
        .groupby(level=1, observed=True)
        .mean()
        .T.set_index(snv_adata.var[var_field], append=True)
        .groupby(level=1, observed=True)
        .mean()
        .T
    )

    return block_means


def reassign_cells(
    cna_adata,
    snv_adata,
    cluster_field="phertilizer_cluster",
    dest_field="new_cluster",
    min_cn_improvement=5,
    cn_fuzzy_range=2,
    max_ploidy=np.inf,
    verbose=True,
):
    temp_adata = cna_adata.copy()
    snv_adata = snv_adata.copy()

    # compute block means
    snv_adata.obs[cluster_field] = cna_adata.obs[cluster_field]
    block_means = get_block_means(
        snv_adata, obs_field=cluster_field, var_field="phertilizer_cluster"
    )

    # construct cluster anndata
    cl_adata = scgenome.tl.aggregate_clusters(
        temp_adata[temp_adata.obs.ploidy <= max_ploidy],
        agg_layers={"copy": "mean", "state": "median"},
        cluster_field=cluster_field,
    )
    cl_adata = cl_adata[block_means.index.astype("str")].copy()

    # compute SNV and CNA distances (not all new fields are used within function)
    valid_cols = temp_adata.var.index[
        np.where(np.sum(np.isnan(temp_adata.layers["copy"]), axis=0) == 0)
    ]

    dist = scipy.spatial.distance.cdist(
        snv_adata.obsm["block_density"], block_means, metric="cosine"
    )
    for i, cl in enumerate(block_means.index):
        temp_adata.obs.loc[snv_adata.obs.index, f"dist_cluster{cl}_cosine"] = dist[:, i]
        # cells with no density in any block will end up with NaNs
        temp_adata.obs[f"dist_cluster{cl}_cosine"] = temp_adata.obs[
            f"dist_cluster{cl}_cosine"
        ].fillna(1)

    dist = scipy.spatial.distance.cdist(
        temp_adata[:, valid_cols].layers["copy"], cl_adata[:, valid_cols].layers["copy"]
    )
    for i, cl in enumerate(block_means.index):
        temp_adata.obs[f"dist_cluster{cl}_cna_euclidean"] = dist[:, i]

    '''
    dist = scipy.spatial.distance.cdist(
        temp_adata[:, temp_adata.var['has_allele_cn']].layers["state"],
        cl_adata[:, temp_adata.var['has_allele_cn']].layers["state"],
        metric="hamming",
    )
    for i, cl in enumerate(block_means.index):
        temp_adata.obs[f"dist_cluster{cl}_cna_binsdiff"] = (
            dist[:, i] * temp_adata.var['has_allele_cn'].sum()
        ).astype(int)
        temp_adata.obs[f"dist_cluster{cl}_cna_propdiff"] = dist[:, i]
    '''

    temp_adata.obs["snv_ideal_cluster"] = block_means.index[
        np.argmin(
            temp_adata.obs[[f"dist_cluster{cl}_cosine" for cl in block_means.index]].values,
            axis=1,
        )
    ]
    temp_adata.obs["cna_ideal_cluster"] = block_means.index[
        np.argmin(
            temp_adata.obs[
                [f"dist_cluster{cl}_cna_euclidean" for cl in block_means.index]
            ].values,
            axis=1,
        )
    ]

    # compare possible assignments
    rows = []
    for c, r in temp_adata.obs.iterrows():
        for cl in block_means.index:
            rows.append(
                {
                    "cell_id": c,
                    cluster_field: r[cluster_field],
                    "dest_cluster": cl,
                    "cna_delta": r[f"dist_cluster{cl}_cna_euclidean"]
                    - r[f"dist_cluster{r[cluster_field]}_cna_euclidean"],
                    "snv_delta": r[f"dist_cluster{cl}_cosine"]
                    - r[f"dist_cluster{r[cluster_field]}_cosine"],
                }
            )
    compdf = pd.DataFrame(rows)

    # compute new labels
    new_assignments = {}
    n_moves = 0

    for c, cdf in compdf.groupby("cell_id"):
        if (
            cdf.cna_delta.min() < -1 * min_cn_improvement
            and cna_adata.obs.loc[c, "ploidy"] <= max_ploidy
        ):
            moves = cdf[cdf.cna_delta < -1 * min_cn_improvement]

            # consider only those moves within a certain distance of the minimum
            moves = moves[moves.cna_delta - cn_fuzzy_range <= moves.cna_delta.min()]

            # take the remaining move with the smallest SNV cost
            move = moves[moves.snv_delta == moves.snv_delta.min()]
            assert len(move) == 1, (c, len(move), len(moves), moves)
            new_assignments[c] = move.dest_cluster.iloc[0]
            n_moves += 1
        else:
            new_assignments[c] = cdf[cluster_field].iloc[0]
    if verbose:
        print(f"Changing cluster assignment for {n_moves} cells")

    temp_adata.obs[dest_field] = (
        temp_adata.obs.index.map(new_assignments).astype(int).astype("category")
    )
    return temp_adata


def reassign_cells_recurrent(
    cna_adata,
    snv_adata,
    max_ploidy,
    min_cn_improvement=0.5,
    cn_fuzzy_range=0.1,
    verbose=False,
):
    working_adata = cna_adata.copy()
    working_adata.obs["curr_labels"] = working_adata.obs["phertilizer_cluster"]

    label_sets = [working_adata.obs["phertilizer_cluster"]]

    i = 0
    while True:
        if verbose:
            print(i)

        working_adata = reassign_cells(
            working_adata,
            snv_adata,
            cluster_field="curr_labels",
            max_ploidy=max_ploidy,
            verbose=False,
            cn_fuzzy_range=cn_fuzzy_range,
            min_cn_improvement=min_cn_improvement,
        )
        if np.array_equal(
            working_adata.obs["curr_labels"], working_adata.obs["new_cluster"]
        ):
            if verbose:
                print("Converged")
            break

        label_sets.append(working_adata.obs["new_cluster"])
        working_adata.obs["curr_labels"] = working_adata.obs["new_cluster"]

        i += 1

    merge_cols = ["snv_ideal_cluster", "cna_ideal_cluster"]
    for cl in working_adata.obs["phertilizer_cluster"].unique():
        merge_cols.append(f"dist_cluster{cl}_cna_euclidean")
        merge_cols.append(f"dist_cluster{cl}_cosine")

    cna_adata.obs = cna_adata.obs.merge(
        working_adata.obs[merge_cols], left_index=True, right_index=True
    ).loc[cna_adata.obs.index]

    for i in range(1, len(label_sets)):
        cna_adata.obs[f"reassigned_iter{i}"] = label_sets[i]
        cna_adata.obs[f"reassigned_iter{i}"] = cna_adata.obs[f"reassigned_iter{i}"].astype("category")
    cna_adata.obs["reassigned"] = label_sets[-1]
    return cna_adata, len(label_sets)



def add_filtered_results(
    adata,
    phertilizer_cell_ids,
    phertilizer_cells,
    phertilizer_snvs,
    sbmclone_cells,
    sbmclone_snvs,
    is_snv=False
):
    adata = adata.copy()
    adata.obs = adata.obs.drop(
        columns=adata.obs.columns.intersection(
            ["sbmclone_cluster_id", "phertilizer_cluster"]
        )
    )
    adata.var = adata.var.drop(
        columns=adata.var.columns.intersection(
            ["sbmclone_cluster_id", "phertilizer_cluster"]
        )
    )

    phertilizer_cell_ids = pd.read_csv(phertilizer_cell_ids)
    phertilizer_cells = pd.read_csv(phertilizer_cells)
    phertilizer_cells["cell_id"] = phertilizer_cell_ids.set_index("cell_idx").loc[
        phertilizer_cells.cell, "cell_id"
    ]

    
    phertilizer_snvs = pd.read_csv(phertilizer_snvs)
    phertilizer_snvs["mutation_id"] = [
        r.mutation.split("_")[1] for _, r in phertilizer_snvs.iterrows()
    ]

    adata.obs = (
        adata.obs.reset_index()
        .merge(
            phertilizer_cells.rename(
                columns={"cluster": "phertilizer_cluster"}
            )[["cell_id", "phertilizer_cluster"]],
            how="left",
            on="cell_id",
        )
        .set_index("cell_id")
    )

    if is_snv:
        adata.var = adata.var.merge(
            phertilizer_snvs.rename(columns={"cluster": "phertilizer_cluster"})[
                ["mutation_id", "phertilizer_cluster"]
            ],
            how="left",
            left_index=True,
            right_on="mutation_id",
        ).set_index("mutation_id")

    sbmclone_cells = pd.read_csv(sbmclone_cells)
    sbmclone_snvs = pd.read_csv(sbmclone_snvs)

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

    adata.obs = (
        adata.obs.reset_index()
        .merge(
            sbmclone_cells.rename(
                columns={
                    "block_assignment": "sbmclone_cluster_id",
                }
            )[["cell_id", "sbmclone_cluster_id"]],
            how="left",
            on="cell_id",
        )
        .set_index("cell_id")
    )

    if is_snv:
        adata.var = adata.var.merge(
            sbmclone_snvs.rename(columns={"block_assignment": "sbmclone_cluster_id"})[
                ["mutation_id", "sbmclone_cluster_id"]
            ],
            how="left",
            left_index=True,
            right_on="mutation_id",
        ).set_index("mutation_id")

    # convert to integers if no missing values
    if not adata.obs["sbmclone_cluster_id"].isna().any():
        adata.obs["sbmclone_cluster_id"] = adata.obs["sbmclone_cluster_id"].astype(int)
    if not adata.obs["phertilizer_cluster"].isna().any():
        adata.obs["phertilizer_cluster"] = adata.obs["phertilizer_cluster"].astype(int)

    return adata



@click.command()
@click.option("--cna_adata", required=True, type=str)
@click.option("--snv_adata", required=True, type=str)
@click.option("--phertilizer_cell_ids", required=True, type=str)
@click.option("--phertilizer_cells", required=True, type=str)
@click.option("--phertilizer_snvs", required=True, type=str)
@click.option("--sbmclone_cells", required=True, type=str)
@click.option("--sbmclone_snvs", required=True, type=str)
@click.option("--reassigned_cna_adata", required=True, type=str)
@click.option("--reassigned_snv_adata", required=True, type=str)
@click.option(
    "--max_ploidy",
    required=False,
    type=float,
    default=3.0,
    help="Maximum ploidy value for a cell to be considered for reassignment",
)
@click.option(
    "--min_cn_improvement",
    required=False,
    type=float,
    default=0.5,
    help="Minimum improvement in CN distance (Euclidean) to consider a reassignment",
)
@click.option(
    "--cn_fuzzy_range",
    required=False,
    type=float,
    default=0.1,
    help="Margin below maximum improvement distance to allow reassignment",
)
def main(
    cna_adata,
    snv_adata,
    phertilizer_cell_ids,
    phertilizer_cells,
    phertilizer_snvs,
    sbmclone_cells,
    sbmclone_snvs,
    reassigned_cna_adata,
    reassigned_snv_adata,
    max_ploidy,
    min_cn_improvement,
    cn_fuzzy_range,
):
    cna_adata = ad.read_h5ad(cna_adata)
    snv_adata = ad.read_h5ad(snv_adata)
    snv_adata = snv_adata[:, snv_adata.var["include_snv"]].copy()

    cna_adata = add_filtered_results(
        cna_adata,
        phertilizer_cell_ids,
        phertilizer_cells,
        phertilizer_snvs,
        sbmclone_cells,
        sbmclone_snvs,
        is_snv=False,
    )
    snv_adata = add_filtered_results(
        snv_adata,
        phertilizer_cell_ids,
        phertilizer_cells,
        phertilizer_snvs,
        sbmclone_cells,
        sbmclone_snvs,
        is_snv=True,
    )

    for table in [cna_adata.obs, snv_adata.obs, cna_adata.var, snv_adata.var]:
        for field in ["phertilizer_cluster", "sbmclone_cluster_id"]:
            if field in table.columns:
                if table[field].isna().any():
                    # sbmclone labels are carried along but not used for reassignment,
                    # so tolerate cells added since sbmclone was last run
                    if field == "sbmclone_cluster_id":
                        logging.warning(f"{field} has {table[field].isna().sum()} missing values")
                    else:
                        raise ValueError(f"{field} has missing values")
                table[field] = table[field].astype(str).astype("category")

    cell_densities = {}
    for bl, bldf in snv_adata.var.groupby("phertilizer_cluster"):
        cell_densities[bl] = np.array(
            (snv_adata[:, bldf.index].layers["alt"] > 0).mean(axis=1)
        ).flatten()
    snv_adata.obsm["block_density"] = pd.DataFrame(cell_densities).set_index(
        snv_adata.obs.index
    )
    snv_adata.obsm["block_density"].columns = snv_adata.obsm["block_density"].columns.astype(str)

    has_multiple_clusters = len(cna_adata.obs["phertilizer_cluster"].unique()) > 1
    if has_multiple_clusters:
        # use iterative reassignment - continue until labels don't change
        cna_adata, num_label_sets = reassign_cells_recurrent(
            cna_adata,
            snv_adata,
            max_ploidy=max_ploidy,
            min_cn_improvement=min_cn_improvement,
            cn_fuzzy_range=cn_fuzzy_range,
        )
        snv_adata.obs['reassigned'] = cna_adata.obs['reassigned']
    else:
        snv_adata.obs['reassigned'] = cna_adata.obs['reassigned'] = cna_adata.obs['phertilizer_cluster']

    cna_adata.obs.index = cna_adata.obs.index.astype(str)
    cna_adata.write(reassigned_cna_adata)

    snv_adata.obs.index = snv_adata.obs.index.astype(str)
    snv_adata.write(reassigned_snv_adata)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    main()
