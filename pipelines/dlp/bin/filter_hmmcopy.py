import os
import sys
import click
import logging
import scipy
import pandas as pd
import seaborn as sns
import scgenome
import matplotlib.pyplot as plt
import anndata as ad
import numpy as np
import panel as pn
from bokeh.resources import INLINE
from matplotlib.ticker import AutoMinorLocator

pn.extension()

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import mmdlp.cnstats


def compute_s_phase_features(adata):

    # Calculate replication timing correlations
    adata.obs['state_rt_spearman'] = np.nan
    adata.obs['copy_rt_spearman'] = np.nan

    for cell_id in adata.obs.index:
        cell_data = adata[cell_id, (adata.var['gc'] > 0) & (adata.var['replication_timing'].notnull())]
        adata.obs.loc[cell_id, 'state_rt_spearman'] = scipy.stats.spearmanr(
            np.array(cell_data.layers['state'][0]),
            cell_data.var['replication_timing'].values).statistic
        adata.obs.loc[cell_id, 'copy_rt_spearman'] = scipy.stats.spearmanr(
            np.array(cell_data.layers['copy'][0]),
            cell_data.var['replication_timing'].values).statistic

    # Remove poor gc regions
    adata_filtered = adata[:, adata.var['gc'] > 0]

    # Filter high copy regions
    mean_bin_copy = np.nanmean(adata_filtered.layers['copy'], axis=0)
    adata_filtered = adata_filtered[:, mean_bin_copy < 10]

    print(f'Computing changepoint matrix for {adata_filtered.shape[0]} cells')
    changepoint_matrix = mmdlp.cnstats.compute_cn_changepoint_matrix(adata_filtered)

    # Calculate total and unique breakpoints for each cell
    changepoint_cell_count = changepoint_matrix.sum(axis=1)
    adata.obs['n_brk'] = changepoint_matrix.sum(axis=0)
    adata.obs['n_uniq_brk'] = changepoint_matrix.loc[changepoint_cell_count == 1, :].sum(axis=0)

    # Calculate median prevalence of detected changepoints per cell
    changepoint_prevalence = changepoint_matrix.mean(axis=1)
    adata.obs['median_changepoint_prevalence'] = np.nan
    for cell_id in adata.obs.index:
        adata.obs.loc[cell_id, 'median_changepoint_prevalence'] = changepoint_prevalence[changepoint_matrix.loc[:, cell_id]].median()

    return adata


def calculte_longest_segment_stats(adata):
    # Calculate longer sections of null gc to blacklist
    gc_data = adata.var
    gc_data['gc_null'] = gc_data['gc'].isnull()
    blacklist_segments = mmdlp.cnstats.calculate_segments(gc_data, 'gc_null').query('gc_null').query('nbins >= 5')
    
    adata.var['is_blacklist'] = False
    for idx, row in blacklist_segments.iterrows():
        adata.var.loc[
            (adata.var['chr'] == row['chr']) &
            (adata.var['start'] >= row['start']) &
            (adata.var['end'] <= row['end']),
            'is_blacklist'] = True

    # Calculate the longest 135 segment
    adata.obs['longest_135_segment'] = -1
    for cell_id in adata.obs.index:
        cell_data = scgenome.tl.get_obs_data(
            adata, cell_id, var_columns=['chr', 'start', 'end', 'gc', 'is_blacklist'], layer_names=['state', 'copy'])
        cell_data.loc[cell_data['is_blacklist'], 'state'] = -1
        cell_segments = mmdlp.cnstats.calculate_segments(cell_data, 'state', additional={'copy': ('copy', np.nanmean)})
        cell_segments['length'] = cell_segments['end'] - cell_segments['start'] + 1
        cell_segments['length_bins'] = cell_segments['nbins'] * 500000
        cell_segments['fraction_bins'] = cell_segments['length_bins'] / cell_segments['length']
        adata.obs.loc[cell_id, 'longest_135_segment'] = cell_segments.loc[cell_segments['state'].isin([1, 3, 5]), 'length'].max()

    return adata


def threshold_plot(adata, obs_column, ascending=True, annotate=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 20), dpi=150, sharey=True)
    
    cell_ids = adata.obs.sort_values(obs_column, ascending=ascending).head(200).index
    
    cell_ids = cell_ids[::-1]

    g = scgenome.pl.plot_tcn_heatmap(
        adata[cell_ids],
        layer_name='state',
        ax=ax1,
    )

    rt_plot_data = g['adata'].obs

    ax2.barh(y=rt_plot_data.index, width=rt_plot_data[obs_column], height=1, color='0.75')
    if annotate is not None:
        ax2.axvline(annotate, ls=':', color='red')
    ax2.invert_yaxis()
    ax2.xaxis.set_minor_locator(AutoMinorLocator())
    ax2.grid(visible=True, which='major', axis='x')
    ax2.grid(visible=True, which='minor', axis='x', linestyle=':', linewidth=0.5)
    ax2.tick_params(which='both', width=2)
    ax2.tick_params(which='major', length=7)
    ax2.tick_params(which='minor', length=4)
    ax2.set_xlabel(obs_column)

    return fig, cell_ids


def filter_normal(adata, thresholds, column):

    autosomes = set([str(a) for a in range(1, 23)])
    adata.layers['copy_state_sq_diff'] = np.square(adata.layers['copy'] - adata.layers['state'])
    adata.var['mean_copy_state_sq_diff'] = np.array(np.nanmean(adata.layers['copy_state_sq_diff'], axis=0))
    mean_copy_state_sq_diff_threshold = np.percentile(adata.var['mean_copy_state_sq_diff'].dropna(), 90)
    bins = (adata.var['mean_copy_state_sq_diff'] < mean_copy_state_sq_diff_threshold) & (adata.var['chr'].isin(autosomes))
    adata.obs['state_var'] = np.array(adata[:, bins].to_df('state').var(axis=1))

    pane_dpi = 300
    pfig_height = 1200

    message = '''# Normal cell manual thresholding

    Select thresholds for removing normal cells.
    '''

    md = pn.pane.Markdown(message, width=800)
    column.append(md)

    fig, cell_ids = threshold_plot(adata[adata.obs['state_var'] > 0.001, adata.var['gc'] > 0], 'state_var', ascending=True, annotate=thresholds.get('state_var'))
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    column.append(pfig)
    plt.close()

    # Annotate
    if thresholds.get('state_var') is not None:
        adata.obs['is_normal'] = adata.obs['state_var'] <= thresholds.get('state_var')
    else:
        adata.obs['is_normal'] = False

    fig = plt.figure(figsize=(20, 20))
    g = scgenome.pl.plot_tcn_heatmap_fig(
        adata[:, adata.var['gc'] > 0],
        layer_name='state',
        annotation_fields=['is_normal'],
        obs_order_fields=['is_normal'],
        fig=fig,
    )
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    column.append(pfig)
    plt.close()

    # Filter normal cells
    if thresholds.get('state_var') is not None:
        adata = adata[adata.obs['state_var'] > thresholds.get('state_var')]

    return adata.copy(), column


def filter_s_phase(adata, thresholds, column):

    # Compute features for s phase classification
    adata = compute_s_phase_features(adata)

    # QC plot
    pane_dpi = 300
    pfig_height = 1200

    message = '''# S-phase manual thresholding

    Select thresholds for removing s phase cells.
    '''

    md = pn.pane.Markdown(message, width=800)
    column.append(md)

    fig, cell_ids = threshold_plot(adata, 'median_changepoint_prevalence', ascending=True, annotate=thresholds.get('median_changepoint_prevalence'))
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    column.append(pfig)
    plt.close()

    fig, cell_ids = threshold_plot(adata, 'n_brk', ascending=False, annotate=thresholds.get('n_brk'))
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    column.append(pfig)
    plt.close()

    fig, cell_ids = threshold_plot(adata, 'state_rt_spearman', ascending=False, annotate=thresholds.get('state_rt_spearman'))
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    column.append(pfig)
    plt.close()

    # Annotate and plot S-phase cells
    adata.obs['is_s_phase'] = False
    if thresholds.get('median_changepoint_prevalence') is not None:
        adata.obs['is_s_phase'] = adata.obs['median_changepoint_prevalence'] > thresholds.get('median_changepoint_prevalence')
    if thresholds.get('n_brk') is not None:
        adata.obs['is_s_phase'] = adata.obs['n_brk'] < thresholds.get('n_brk')
    if thresholds.get('state_rt_spearman') is not None:
        adata.obs['is_s_phase'] = adata.obs['state_rt_spearman'] < thresholds.get('state_rt_spearman')

    fig = plt.figure(figsize=(20, 20))
    g = scgenome.pl.plot_tcn_heatmap_fig(
        adata[:, adata.var['gc'] > 0],
        layer_name='state',
        annotation_fields=['is_s_phase'],
        obs_order_fields=['is_s_phase'],
        fig=fig,
    )
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    column.append(pfig)
    plt.close()

    if thresholds.get('median_changepoint_prevalence') is not None:
        adata = adata[adata.obs['median_changepoint_prevalence'] > thresholds.get('median_changepoint_prevalence')]
    if thresholds.get('n_brk') is not None:
        adata = adata[adata.obs['n_brk'] < thresholds.get('n_brk')]
    if thresholds.get('state_rt_spearman') is not None:
        adata = adata[adata.obs['state_rt_spearman'] < thresholds.get('state_rt_spearman')]

    return adata.copy(), column


def filter_noisy_ploidy(adata, thresholds, column):

    # Additional segment stats
    adata = calculte_longest_segment_stats(adata)

    # QC plot
    pane_dpi = 300
    pfig_height = 1200

    message = '''# Noisy ploidy manual thresholding

    Select thresholds for removing noisy ploidy cells.
    '''

    md = pn.pane.Markdown(message, width=800)
    column.append(md)

    fig, cell_ids = threshold_plot(adata, 'longest_135_segment', ascending=True, annotate=thresholds.get('longest_135_segment'))
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    column.append(pfig)
    plt.close()

    # Filter noisy ploidy cells
    if thresholds.get('longest_135_segment') is not None:
        adata = adata[adata.obs['longest_135_segment'] > thresholds.get('longest_135_segment')]

    return adata.copy(), column


@click.command()
@click.argument('adata_h5')
@click.argument('patient_id')
@click.argument('aliquot_id')
@click.argument('normal_thresholds_csv')
@click.argument('s_phase_thresholds_csv')
@click.argument('noisy_ploidy_thresholds_csv')
@click.argument('qc_html')
@click.argument('output_adata_h5')
def filter_hmmcopy(
        adata_h5,
        patient_id,
        aliquot_id,
        normal_thresholds_csv,
        s_phase_thresholds_csv,
        noisy_ploidy_thresholds_csv,
        qc_html,
        output_adata_h5,
    ):

    adata = ad.read_h5ad(adata_h5)

    # Filter low quality cells and control cells
    adata = adata[adata.obs['quality'] > 0.75]
    adata = adata[adata.obs['is_control'] == False]

    column = pn.Column(scroll=True)

    if len(adata) > 0:
        try:
            normal_thresholds = pd.read_csv(normal_thresholds_csv).set_index(['patient_id', 'aliquot_id']).loc[(patient_id, aliquot_id)].dropna()
        except KeyError:
            normal_thresholds = {}

        adata, column = filter_normal(adata, normal_thresholds, column)

    if len(adata) > 0:
        try:
            s_phase_thresholds = pd.read_csv(s_phase_thresholds_csv).set_index(['patient_id', 'aliquot_id']).loc[(patient_id, aliquot_id)].dropna()
        except KeyError:
            s_phase_thresholds = {}

        adata, column = filter_s_phase(adata, s_phase_thresholds, column)

    if len(adata) > 0:
        try:
            noisy_ploidy_thresholds = pd.read_csv(noisy_ploidy_thresholds_csv).set_index(['patient_id', 'aliquot_id']).loc[(patient_id, aliquot_id)].dropna()
        except KeyError:
            noisy_ploidy_thresholds = {}

        adata, column = filter_noisy_ploidy(adata, noisy_ploidy_thresholds, column)

    adata.write(output_adata_h5)
    column.save(qc_html, resources=INLINE)


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    filter_hmmcopy()

