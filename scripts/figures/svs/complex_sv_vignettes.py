#!/usr/bin/env python
"""Complex SV vignettes: a stable complex SV in 96548 across clones, and the chr13/16/17 SVs of 93808.

Replaces the figure part of notebooks/complex_svs_apobec/complex_sv_dashboard.md.
The notebook's per patient PDF export (written to results/complex_svs_apobec in
the data repo), interactive dashboard and unsaved heatmaps are left out.

Complex SV tables come from scripts/compute_complex_sv_tables.py, through
mmdlp.complexsvs.

Writes:
    figures/bespoke/apobec_svs/stable_complex_sv_96548_component_113_cnprofiles.svg     Fig 6
    figures/bespoke/apobec_svs/stable_complex_sv_96548_component_113_brkevidence.svg    Fig 6
    figures/bespoke/apobec_svs/93808_svs.svg                                            Fig 6
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import warnings  # noqa: E402

import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import scgenome  # noqa: E402
from scgenome.plotting.cn import RegionMapper  # noqa: E402

import mmdlp.complexsvs  # noqa: E402
import mmdlp.plots  # noqa: E402

warnings.simplefilter(action='ignore', category=FutureWarning)

# Component ids change whenever filtering changes, so the 96548 complex SV is selected by one
# of its breakpoints. Figure filenames keep the original label, as figures/panels/README.md lists them.
STABLE_SV_PATIENT_ID = '96548'
STABLE_SV_PREDICTION_ID = 612602
STABLE_SV_FIGURE_LABEL = 'component_113'


def load_cluster_cn_adata(project_dir, patient_id):
    """Clone median CN, from the signals adata with clones from the reassigned adata."""
    signals_filename = f'{project_dir}/data/dlp/signals/signals_{patient_id}.h5'
    adata = ad.read_h5ad(signals_filename)

    reassigned_adata_filename = f'{project_dir}/data/dlp/reassigned_adatas/corrected_reassigned_snv_{patient_id}.h5'
    reassigned_adata = ad.read_h5ad(reassigned_adata_filename)

    if 'reassigned' not in reassigned_adata.obs.columns:
        reassigned_adata.obs['reassigned'] = reassigned_adata.obs['phertilizer_cluster']

    adata.obs['reassigned'] = reassigned_adata.obs['reassigned']
    adata = adata[~adata.obs['reassigned'].isnull()]

    cl_adata = scgenome.tl.aggregate_clusters(
        adata, cluster_field='reassigned',
        agg_layers={'state': 'median', 'copy': 'mean'})

    cl_adata.layers['state'] = cl_adata.layers['state'].round().astype(int)

    return cl_adata


def plot_complex_sv_cn_profiles(component_id, destruct, complex_sv_breakpoints, read_counts, cl_adata, complex_svs, region=None):
    """Plot CN profiles for all clusters with SV arcs for a given complex SV component."""
    chromosomes = complex_svs.loc[complex_svs['component_id'] == component_id, 'chromosomes'].iloc[0].split(',')

    if region is None:
        region = chromosomes

    brk_ids = complex_sv_breakpoints.query(f'component_id == {component_id}')['prediction_id']
    brks = destruct[destruct['prediction_id'].isin(brk_ids)]

    # Read counts for this component
    component_read_counts = read_counts[read_counts['prediction_id'].isin(brk_ids)]

    clusters = cl_adata.obs.index.values

    fig, axes = plt.subplots(nrows=len(clusters), figsize=(6, 2 * len(clusters)), dpi=300)
    if len(clusters) == 1:
        axes = [axes]

    for cluster_id, ax in zip(clusters, axes):
        mapper = RegionMapper.from_regions(
            region, gap=10e6,
            major_spacing=5e7,
            minor_spacing=5e7)

        scgenome.pl.plot_tcn_profile(
            cl_adata, obs_id=cluster_id,
            ax=ax, s=5, squashy=True, region_mapper=mapper)

        ax.set_ylim((-0.1, 6))
        ax.get_legend().remove()

        cluster_brks = brks.merge(
            component_read_counts.query(f'read_count > 0 and reassigned == {cluster_id}'),
            on='prediction_id')

        if len(cluster_brks) > 0:
            scgenome.plotting.cn.plot_rearrangement_arcs(
                cluster_brks,
                height_diff_strand=0.25,
                height_same_strand=0.5,
                height_out_of_view=0.75,
                region_mapper=mapper,
                ax=ax)

        ax.set_xlabel('')
        ax.set_ylabel(f'Cluster {cluster_id}')

    plt.subplots_adjust(hspace=1.5, top=0.8)
    plt.suptitle(f'Component {component_id} — chromosomes {",".join(chromosomes)}')
    return fig


def plot_stable_complex_sv(project_dir):
    """CN profile of each 96548 clone with the complex SV's arcs, and read support per breakpoint."""
    patient_id = STABLE_SV_PATIENT_ID
    figure_label = STABLE_SV_FIGURE_LABEL

    complex_svs, complex_sv_breakpoints, read_counts, breakend_cn = mmdlp.complexsvs.load_complex_sv_tables(patient_id)
    destruct = mmdlp.complexsvs.load_breakpoints(patient_id)
    cl_adata = load_cluster_cn_adata(project_dir, patient_id)

    component_id = mmdlp.complexsvs.find_component(complex_sv_breakpoints, prediction_id=STABLE_SV_PREDICTION_ID)

    fig = plot_complex_sv_cn_profiles(component_id, destruct, complex_sv_breakpoints, read_counts, cl_adata, complex_svs, region=['6:60000000-'])
    fig.set_figwidth(3)
    _common.savefig(fig, f'figures/bespoke/apobec_svs/stable_complex_sv_{patient_id}_{figure_label}_cnprofiles.svg', bbox_inches='tight')

    # Breakpoint read counts per clone, normalized by the clone's total coverage depth
    reassigned_adata_filename = f'{project_dir}/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5'
    adata = ad.read_h5ad(reassigned_adata_filename)

    prediction_ids = complex_sv_breakpoints.query('component_id == @component_id')['prediction_id'].values

    plot_data = read_counts.set_index(['prediction_id', 'reassigned'])['read_count'].unstack().loc[prediction_ids]
    plot_data = plot_data / adata.obs.groupby('reassigned')['coverage_depth'].sum()

    fig = mmdlp.plots.plot_breakpoint_evidence(plot_data, figsize=(3.25, 2))

    _common.savefig(fig, f'figures/bespoke/apobec_svs/stable_complex_sv_{patient_id}_{figure_label}_brkevidence.svg', bbox_inches='tight')


def plot_93808_svs(project_dir):
    """Pseudobulk CN of 93808 chromosomes 13, 16 and 17 with arcs of every complex SV on them."""
    patient_id = '93808'

    complex_svs, complex_sv_breakpoints, read_counts, breakend_cn = mmdlp.complexsvs.load_complex_sv_tables(patient_id)
    destruct = mmdlp.complexsvs.load_breakpoints(patient_id)
    cl_adata = load_cluster_cn_adata(project_dir, patient_id)

    # All components involving chromosomes 13, 16, or 17 get component_id 0 to plot them together
    component_ids = complex_svs.loc[complex_svs['chromosomes'].str.contains('13|16|17'), 'component_id'].values
    complex_svs.loc[complex_svs['component_id'].isin(component_ids), 'component_id'] = 0
    complex_sv_breakpoints.loc[complex_sv_breakpoints['component_id'].isin(component_ids), 'component_id'] = 0

    # Pseudobulk over clones
    cl_adata.obs['cluster_id'] = 0
    cl_adata = scgenome.tl.aggregate_clusters(
        cl_adata, cluster_field='cluster_id',
        agg_layers={'state': 'median', 'copy': 'mean'})
    cl_adata.layers['state'] = cl_adata.layers['state'].round().astype(int)
    read_counts = read_counts.groupby('prediction_id')['read_count'].sum().reset_index()
    read_counts['reassigned'] = 0

    fig = plot_complex_sv_cn_profiles(0, destruct, complex_sv_breakpoints, read_counts, cl_adata, complex_svs, region=['13', '16', '17'])
    plt.subplots_adjust(hspace=1.5, top=0.4)
    fig.set_figwidth(8)
    fig.set_figheight(3)
    _common.savefig(fig, f'figures/bespoke/apobec_svs/{patient_id}_svs.svg', bbox_inches='tight')


def main():
    _common.setup(__doc__.split('\n\n')[0])
    project_dir = _common.project_dir()

    plot_stable_complex_sv(project_dir)
    plot_93808_svs(project_dir)


if __name__ == '__main__':
    main()
