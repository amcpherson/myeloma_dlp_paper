#!/usr/bin/env python
"""Timing of 52914 chromosome gains relative to SNVs, from pseudobulk SNV VAFs per allele CN state.

Replaces notebooks/cn_timing/cn_timing.md. As committed, that notebook does not
run top to bottom: its CN heatmap cell uses cluster_col and cluster_ids before
they are set, and it calls mmdlp.gaintiming without importing it. The heatmaps,
the exploratory fit on clones 5 and 6, and the VAF histograms are not panels
and are left out. Each fit in mmdlp.gaintiming clears the pyro parameter store
and sets its own seed, so leaving out the other fit does not change this one.

Writes:
    figures/multiallele/cn_timing_52914.svg     Fig 5
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

import mmdlp.gaintiming  # noqa: E402

PATIENT_ID = '52914'

# Chromosomes with gains to time
CHROMOSOMES = ['1', '2', '3', '6', '7', '10', '11', '15', '18']

ALLELE_CN_PALETTE = {
    '2/1': "#7b7dff",
    '2/2': "#4cbd8c",
    '2/0': "#ff6a7e",
}


def calc_gain_timing(adata):
    """Fit gain timing to the pseudobulk of an SNV adata, APOBEC SNVs excluded."""

    # Generate input dataframe
    input_data = adata.var.copy()
    input_data['alt'] = np.sum(adata.layers['alt'].toarray(), axis=0)
    input_data['ref'] = np.sum(adata.layers['ref'].toarray(), axis=0)
    input_data['total'] = input_data['alt'] + input_data['ref']
    input_data['A'] = np.median(adata.layers['A'], axis=0)
    input_data['B'] = np.median(adata.layers['B'], axis=0)
    input_data['state'] = np.median(adata.layers['state'], axis=0)
    input_data['vaf'] = input_data['alt'] / input_data['total']
    input_data['minor_cn'] = input_data[['A', 'B']].min(axis=1).astype(int)
    input_data['major_cn'] = input_data[['A', 'B']].max(axis=1).astype(int)

    input_data = input_data[(~input_data['is_apobec_snv'])]

    model_result = mmdlp.gaintiming.time_gains(
        input_data, min_snvs_per_fit=10)

    input_data['cn'] = input_data['major_cn'].astype(str) + '/' + input_data['minor_cn'].astype(str)

    posterior = []
    for (chromosome, major_cn, minor_cn), samples in model_result.items():
        posterior.append(
            pd.DataFrame(samples.timepoint_probs_samples).rename_axis('sample_index').reset_index().melt(
                id_vars='sample_index', var_name='timepoint', value_name='prob').assign(
                    chromosome=chromosome,
                    major_cn=major_cn,
                    minor_cn=minor_cn,
            )
        )
    posterior = pd.concat(posterior)
    posterior['cn'] = posterior['major_cn'].astype(str) + '/' + posterior['minor_cn'].astype(str)

    timing_result = {
        'input_data': input_data,
        'model_result': model_result,
        'posterior': posterior,
    }

    return timing_result


def plot_cn_timing(project_dir):
    snv_adata_filename = f'{project_dir}/data/dlp/reassigned_adatas/reassigned_snv_{PATIENT_ID}.h5'
    snv_adata = ad.read_h5ad(snv_adata_filename)

    # All clones
    cluster_col = 'reassigned'
    cluster_ids = snv_adata.obs[cluster_col].unique()
    subset = snv_adata[
        snv_adata.obs[cluster_col].isin(cluster_ids),
        snv_adata.var['chromosome'].isin(CHROMOSOMES)].copy()

    timing_result = calc_gain_timing(subset)

    print(timing_result['input_data'].groupby(['chromosome', 'cn']).size().unstack().to_string())

    fig = plt.figure(figsize=(2, 1.5))
    sns.violinplot(
        y='prob', x='chromosome', hue='cn', order=CHROMOSOMES,
        data=timing_result['posterior'].query('timepoint == 0'),
        linewidth=0,
        palette=ALLELE_CN_PALETTE)
    sns.despine()
    ax = plt.gca()
    sns.move_legend(ax, "lower left", bbox_to_anchor=(1, 0.5), frameon=False)
    plt.ylim((0, 1))

    _common.savefig(fig, f'figures/multiallele/cn_timing_{PATIENT_ID}.svg')


def main():
    _common.setup(__doc__.split('\n\n')[0])
    plot_cn_timing(_common.project_dir())


if __name__ == '__main__':
    main()
