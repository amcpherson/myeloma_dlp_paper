
# Cohort level CN event aggregation.
#
# Reads per patient events and produces one table for the whole cohort. These rules were
# lifted out of notebooks/cn_events/ so that no notebook is an input to anything else; see
# docs/REFACTOR.md step 3 and docs/DEVELOPING.md.
#
# outlier_cells and wgd_cells are consumed again per patient by filter_clone_cell_events in
# clonecellevents.smk, so the chain runs per patient -> cohort -> per patient. Keeping these
# rules in this workflow is what lets snakemake resolve that in a single run.

# Patients excluded from cohort CN event analysis. Matches the list that was hardcoded in
# notebooks/cn_events/outlier_cells.md.
cohort_excluded_patients = config.get(
    'cohort_excluded_patients', ['MAYO_002', 'MAYO_003', '110354'])

# Ordered by metadata/tables/patient_info.csv rather than the signals table, matching the
# order the notebook used. Row order of the outputs depends on this.
cohort_patient_ids = [
    p for p in patient_info['isabl_patient_id'].unique().tolist()
    if p not in cohort_excluded_patients]

# Hyperdiploid classification covers every patient, ordered by
# metadata/tables/individual_analyses.csv, matching the notebook it was lifted from. This is
# deliberately a different list and order to cohort_patient_ids above.
hyperdiploid_patient_ids = pd.read_csv(
    os.path.join(analysis_repo, 'metadata/tables/individual_analyses.csv')
)['isabl_patient_id'].unique().tolist()

# Clone level CN events cover every patient, ordered by metadata/tables/patient_info.csv,
# matching scripts/compute_cohort_cn_events.py which this replaced.
clone_cn_events_patient_ids = patient_info['isabl_patient_id'].unique().tolist()

# CN heterogeneity covers every patient, ordered by metadata/tables/patient_info.csv,
# matching notebooks/cn_events/cn_heterogeneity.md. Patients with no cells are dropped from
# the overview by summarize_cn_heterogeneity rather than excluded here.
cn_heterogeneity_patient_ids = patient_info['isabl_patient_id'].unique().tolist()

cohort_min_event_length = config.get('cohort_min_event_length', 10000000)
cohort_outlier_min_trio_events = config.get('cohort_outlier_min_trio_events', 5)
cohort_wgd_min_chr_gain_events = config.get('cohort_wgd_min_chr_gain_events', 15)

problem_cells_csv = analysis_repo + '/annotation/dlp/problem_cells.csv'


rule compute_cell_event_counts:
    input:
        signals=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5',
        clone_cell_events=output_directory + '/data/dlp/clone_cell_events/events_{patient_id}.csv.gz',
        trio_events=output_directory + '/data/dlp/trio_events/events_{patient_id}.csv.gz',
    params:
        min_event_length=cohort_min_event_length,
        outlier_min_trio_events=cohort_outlier_min_trio_events,
        wgd_min_chr_gain_events=cohort_wgd_min_chr_gain_events,
    output:
        counts=output_directory + '/data/dlp/cn_events/cell_event_counts/counts_{patient_id}.csv',
    resources:
        mem_mb=16000,
        runtime=60,
    shell:
        """
        {python_bin} {scripts_dir}/compute_cell_event_counts.py \
            {input.signals} {input.clone_cell_events} {input.trio_events} \
            {wildcards.patient_id} {output.counts} \
            --min_event_length {params.min_event_length} \
            --outlier_min_trio_events {params.outlier_min_trio_events} \
            --wgd_min_chr_gain_events {params.wgd_min_chr_gain_events}
        """


rule merge_cell_event_counts:
    input:
        counts=expand(
            output_directory + '/data/dlp/cn_events/cell_event_counts/counts_{patient_id}.csv',
            patient_id=cohort_patient_ids),
    params:
        counts=lambda wildcards, input: ' '.join(f'--input_filename {f}' for f in input.counts),
    output:
        cell_event_counts=output_directory + '/data/dlp/cn_events/cell_event_counts.csv',
    resources:
        mem_mb=8000,
        runtime=30,
    shell:
        """
        {python_bin} {scripts_dir}/concat_csvs.py {params.counts} {output.cell_event_counts}
        """


# Filtered views and the per patient denominator, all derived from the merged table.
rule summarize_cell_event_counts:
    input:
        cell_event_counts=output_directory + '/data/dlp/cn_events/cell_event_counts.csv',
    params:
        outlier_min_trio_events=cohort_outlier_min_trio_events,
        wgd_min_chr_gain_events=cohort_wgd_min_chr_gain_events,
    output:
        outlier_cells=output_directory + '/data/dlp/cn_events/outlier_cells.csv',
        wgd_cells=output_directory + '/data/dlp/cn_events/wgd_cells.csv',
        cell_counts=output_directory + '/data/dlp/cn_events/cell_counts.csv',
        qc_plot=output_directory + '/data/dlp/cn_events/qc/outlier_cells.png',
    resources:
        mem_mb=8000,
        runtime=30,
    shell:
        """
        {python_bin} {scripts_dir}/summarize_cell_event_counts.py \
            {input.cell_event_counts} \
            --output_outlier_cells {output.outlier_cells} \
            --output_wgd_cells {output.wgd_cells} \
            --output_cell_counts {output.cell_counts} \
            --output_qc_plot {output.qc_plot} \
            --outlier_min_trio_events {params.outlier_min_trio_events} \
            --wgd_min_chr_gain_events {params.wgd_min_chr_gain_events}
        """


rule merge_trio_events:
    input:
        events=expand(
            output_directory + '/data/dlp/trio_events/events_{patient_id}.csv.gz',
            patient_id=cohort_patient_ids),
    params:
        events=lambda wildcards, input: ' '.join(f'--input_filename {f}' for f in input.events),
    output:
        events=output_directory + '/data/dlp/cn_events/trio_events.csv.gz',
    resources:
        mem_mb=16000,
        runtime=30,
    shell:
        """
        {python_bin} {scripts_dir}/concat_csvs.py {params.events} {output.events}
        """


rule merge_clone_cell_events:
    input:
        events=expand(
            output_directory + '/data/dlp/clone_cell_events/merged_events_{patient_id}.csv.gz',
            patient_id=cohort_patient_ids),
    params:
        events=lambda wildcards, input: ' '.join(f'--input_filename {f}' for f in input.events),
    output:
        events=output_directory + '/data/dlp/cn_events/clone_cell_events.csv.gz',
    resources:
        mem_mb=16000,
        runtime=30,
    shell:
        """
        {python_bin} {scripts_dir}/concat_csvs.py {params.events} {output.events}
        """


rule classify_hyperdiploid_cells:
    input:
        signals=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5',
    output:
        calls=output_directory + '/data/dlp/cn_events/hyperdiploid/calls_{patient_id}.csv',
    resources:
        mem_mb=8000,
        runtime=60,
    shell:
        """
        {python_bin} {scripts_dir}/classify_hyperdiploid_cells.py \
            {input.signals} {wildcards.patient_id} {output.calls} \
            --no_allele_specific
        """


rule merge_hyperdiploid_calls:
    input:
        calls=expand(
            output_directory + '/data/dlp/cn_events/hyperdiploid/calls_{patient_id}.csv',
            patient_id=hyperdiploid_patient_ids),
    params:
        calls=lambda wildcards, input: ' '.join(f'--input_filename {f}' for f in input.calls),
    output:
        hyperdiploid_calls=output_directory + '/data/dlp/cn_events/hyperdiploid_calls.csv',
    resources:
        mem_mb=8000,
        runtime=30,
    shell:
        """
        {python_bin} {scripts_dir}/concat_csvs.py {params.calls} {output.hyperdiploid_calls}
        """


rule qc_hyperdiploid_calls:
    input:
        hyperdiploid_calls=output_directory + '/data/dlp/cn_events/hyperdiploid_calls.csv',
    output:
        qc_plot=output_directory + '/data/dlp/cn_events/qc/hyperdiploid_cells.png',
    resources:
        mem_mb=8000,
        runtime=30,
    shell:
        """
        {python_bin} {scripts_dir}/qc_hyperdiploid_calls.py \
            {input.hyperdiploid_calls} {output.qc_plot}
        """


rule call_clone_cn_events:
    input:
        cna_adata=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5',
        tree=output_directory + '/data/dlp/recluster_snvs/pyro/trees/tree_{patient_id}-reassigned.newick',
    params:
        patient_sex=lambda wildcards: patient_info.set_index('isabl_patient_id').loc[wildcards.patient_id, 'sex'],
    output:
        events=output_directory + '/data/dlp/cn_events/clone_cn_events/events_{patient_id}.csv',
        hyperdiploidy=output_directory + '/data/dlp/cn_events/clone_cn_events/hyperdiploidy_{patient_id}.csv',
    resources:
        mem_mb=16000,
        runtime=60,
    shell:
        """
        {python_bin} {scripts_dir}/call_clone_cn_events.py \
            {input.cna_adata} {input.tree} {params.patient_sex} {wildcards.patient_id} \
            {output.events} {output.hyperdiploidy}
        """


rule merge_clone_cn_events:
    input:
        events=expand(
            output_directory + '/data/dlp/cn_events/clone_cn_events/events_{patient_id}.csv',
            patient_id=clone_cn_events_patient_ids),
        hyperdiploidy=expand(
            output_directory + '/data/dlp/cn_events/clone_cn_events/hyperdiploidy_{patient_id}.csv',
            patient_id=clone_cn_events_patient_ids),
    params:
        events=lambda wildcards, input: ' '.join(f'--input_filename {f}' for f in input.events),
        hyperdiploidy=lambda wildcards, input: ' '.join(f'--input_filename {f}' for f in input.hyperdiploidy),
    output:
        events=output_directory + '/data/dlp/cn_events/cohort_clone_cn_events.csv',
        hyperdiploidy=output_directory + '/data/dlp/cn_events/cohort_clone_hyperdiploidy.csv',
    resources:
        mem_mb=8000,
        runtime=30,
    shell:
        """
        {python_bin} {scripts_dir}/concat_csvs.py {params.events} {output.events}
        {python_bin} {scripts_dir}/concat_csvs.py {params.hyperdiploidy} {output.hyperdiploidy}
        """


rule qc_clone_cn_events:
    input:
        events=output_directory + '/data/dlp/cn_events/cohort_clone_cn_events.csv',
        hyperdiploidy=output_directory + '/data/dlp/cn_events/cohort_clone_hyperdiploidy.csv',
    output:
        qc_plot=output_directory + '/data/dlp/cn_events/qc/cohort_clone_cn_events.png',
    resources:
        mem_mb=8000,
        runtime=30,
    shell:
        """
        {python_bin} {scripts_dir}/qc_clone_cn_events.py \
            {input.events} {input.hyperdiploidy} {output.qc_plot}
        """


rule compute_cn_heterogeneity:
    input:
        cna_adata=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5',
        hyperdiploid_calls=output_directory + '/data/dlp/cn_events/hyperdiploid_calls.csv',
    params:
        patient_sex=lambda wildcards: patient_info.set_index('isabl_patient_id').loc[wildcards.patient_id, 'sex'],
    output:
        cells=output_directory + '/data/dlp/cn_events/cn_heterogeneity/cells_{patient_id}.csv',
    resources:
        mem_mb=16000,
        runtime=60,
    shell:
        """
        {python_bin} {scripts_dir}/compute_cn_heterogeneity.py \
            {input.cna_adata} {params.patient_sex} {input.hyperdiploid_calls} {output.cells}
        """


rule merge_cn_heterogeneity:
    input:
        cells=expand(
            output_directory + '/data/dlp/cn_events/cn_heterogeneity/cells_{patient_id}.csv',
            patient_id=cn_heterogeneity_patient_ids),
    params:
        cells=lambda wildcards, input: ' '.join(f'--input_filename {f}' for f in input.cells),
    output:
        cells=output_directory + '/data/dlp/cn_events/cn_heterogeneity_cells.csv',
    resources:
        mem_mb=8000,
        runtime=30,
    shell:
        """
        {python_bin} {scripts_dir}/concat_csvs.py {params.cells} {output.cells}
        """


rule summarize_cn_heterogeneity:
    input:
        cells=output_directory + '/data/dlp/cn_events/cn_heterogeneity_cells.csv',
        patient_info=patient_info_filename,
    output:
        patient_overview=output_directory + '/data/dlp/cn_events/patient_overview.csv',
        qc_plot=output_directory + '/data/dlp/cn_events/qc/cn_heterogeneity.png',
    resources:
        mem_mb=8000,
        runtime=30,
    shell:
        """
        {python_bin} {scripts_dir}/summarize_cn_heterogeneity.py \
            {input.cells} {input.patient_info} \
            {output.patient_overview} {output.qc_plot}
        """


rule create_all_cohort_cn_events:
    input:
        output_directory + '/data/dlp/cn_events/cell_event_counts.csv',
        output_directory + '/data/dlp/cn_events/trio_events.csv.gz',
        output_directory + '/data/dlp/cn_events/clone_cell_events.csv.gz',
        output_directory + '/data/dlp/cn_events/outlier_cells.csv',
        output_directory + '/data/dlp/cn_events/wgd_cells.csv',
        output_directory + '/data/dlp/cn_events/cell_counts.csv',
        output_directory + '/data/dlp/cn_events/qc/outlier_cells.png',
        output_directory + '/data/dlp/cn_events/hyperdiploid_calls.csv',
        output_directory + '/data/dlp/cn_events/qc/hyperdiploid_cells.png',
        output_directory + '/data/dlp/cn_events/cohort_clone_cn_events.csv',
        output_directory + '/data/dlp/cn_events/cohort_clone_hyperdiploidy.csv',
        output_directory + '/data/dlp/cn_events/qc/cohort_clone_cn_events.png',
        output_directory + '/data/dlp/cn_events/cn_heterogeneity_cells.csv',
        output_directory + '/data/dlp/cn_events/patient_overview.csv',
        output_directory + '/data/dlp/cn_events/qc/cn_heterogeneity.png',
