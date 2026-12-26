"""Locations of project data and results, for notebooks and library code.

Every method spells out the full path from the project directory, so it is obvious from
reading one line where a file lives.

The snakemake rules build their paths inline from output_directory, and are not routed
through here: a rule that moves an output makes the corresponding reader fail immediately
and loudly, which is a cheaper guarantee than a shared lookup and costs no coupling between
the workflow environment and this package.
"""

import os


class Paths:
    """ Project paths, rooted at the project directory.

    With no argument the root comes from MMDLP_PROJECT_DIR.
    """

    def __init__(self, project_dir=None):
        if project_dir is None:
            project_dir = os.environ['MMDLP_PROJECT_DIR']

        self.project_dir = project_dir

    def __repr__(self):
        return f'Paths({self.project_dir!r})'

    # --- per patient pipeline outputs -------------------------------------------------

    def signals(self, patient_id):
        return f'{self.project_dir}/data/dlp/signals/signals_{patient_id}.h5'

    def reassigned_cna(self, patient_id):
        return f'{self.project_dir}/data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5'

    def reassigned_snv(self, patient_id):
        return f'{self.project_dir}/data/dlp/reassigned_adatas/reassigned_snv_{patient_id}.h5'

    def corrected_reassigned_cna(self, patient_id):
        return f'{self.project_dir}/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5'

    def corrected_reassigned_snv(self, patient_id):
        return f'{self.project_dir}/data/dlp/reassigned_adatas/corrected_reassigned_snv_{patient_id}.h5'

    def trio_events(self, patient_id):
        return f'{self.project_dir}/data/dlp/trio_events/events_{patient_id}.csv.gz'

    def clone_cell_events(self, patient_id):
        return f'{self.project_dir}/data/dlp/clone_cell_events/events_{patient_id}.csv.gz'

    def merged_clone_cell_events(self, patient_id):
        return f'{self.project_dir}/data/dlp/clone_cell_events/merged_events_{patient_id}.csv.gz'

    def nj_tree(self, patient_id):
        return f'{self.project_dir}/data/dlp/nj_tree/nj_tree_{patient_id}.new'

    def phertilizer_tree(self, patient_id):
        return f'{self.project_dir}/data/dlp/phertilizer/phertilizer_output/tree_{patient_id}_corrected.newick'

    def filtered_svs(self, patient_id):
        return f'{self.project_dir}/data/dlp/filtered_svs/{patient_id}_filtered_svs.csv.gz'

    def annotated_breakpoints(self, patient_id):
        return f'{self.project_dir}/data/dlp/annotated_svs/{patient_id}_annotated_breakpoints.csv'

    # --- complex SV tables, from scripts/compute_complex_sv_tables.py -----------------

    def complex_svs(self, patient_id):
        return f'{self.project_dir}/results/complex_svs/complex_svs_{patient_id}.csv'

    def complex_sv_breakpoints(self, patient_id):
        return f'{self.project_dir}/results/complex_svs/complex_sv_breakpoints_{patient_id}.csv'

    def complex_sv_read_counts(self, patient_id):
        return f'{self.project_dir}/results/complex_svs/breakpoint_read_counts_{patient_id}.csv'

    def complex_sv_breakend_cn(self, patient_id):
        return f'{self.project_dir}/results/complex_svs/breakend_cn_{patient_id}.csv'

    def mmsig_estimate(self, patient_id, method):
        return f'{self.project_dir}/data/dlp/mmsig/mmsig_output/{method}_mmsig_{patient_id}_mmsig_estimate.csv'

    def mmsig_bootstrap(self, patient_id, method):
        return f'{self.project_dir}/data/dlp/mmsig/mmsig_output/{method}_mmsig_{patient_id}_mmsig_bootstrap.csv'

    def recluster_tree(self, patient_id, method, cluster_col):
        return f'{self.project_dir}/data/dlp/recluster_snvs/{method}/trees/tree_{patient_id}-{cluster_col}.newick'

    def recluster_pseudobulk(self, patient_id, method, cluster_col):
        return f'{self.project_dir}/data/dlp/recluster_snvs/{method}/pseudobulk/pseudobulk_{patient_id}-{cluster_col}.h5ad'

    def recluster_mmsig_estimate(self, patient_id, method, cluster_col):
        return f'{self.project_dir}/data/dlp/recluster_snvs/{method}/mmsig/mmsig_output/{patient_id}-{cluster_col}_mmsig_estimate.csv'

    def recluster_mmsig_bootstrap(self, patient_id, method, cluster_col):
        return f'{self.project_dir}/data/dlp/recluster_snvs/{method}/mmsig/mmsig_output/{patient_id}-{cluster_col}_mmsig_bootstrap.csv'

    # --- cohort tables ----------------------------------------------------------------

    def hyperdiploid_calls(self):
        return f'{self.project_dir}/data/dlp/cn_events/hyperdiploid_calls.csv'

    def cell_event_counts(self):
        return f'{self.project_dir}/data/dlp/cn_events/cell_event_counts.csv'

    def outlier_cells(self):
        return f'{self.project_dir}/data/dlp/cn_events/outlier_cells.csv'

    def wgd_cells(self):
        return f'{self.project_dir}/data/dlp/cn_events/wgd_cells.csv'

    def cell_counts(self):
        return f'{self.project_dir}/data/dlp/cn_events/cell_counts.csv'
