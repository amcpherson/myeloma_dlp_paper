rule compute_clone_cell_events:
    input:
        adata=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5',
    params:
        patient_sex=lambda wildcards, input: patient_info.set_index('isabl_patient_id').loc[wildcards.patient_id, 'sex']
    output:
        events=output_directory + '/data/dlp/clone_cell_events/events_{patient_id}.csv.gz',
        cluster_adata=output_directory + '/data/dlp/clone_cell_events/cluster_adata_{patient_id}.h5ad',
    shell:
        """
        {python_bin} {scripts_dir}/compute_clone_cell_events.py {input.adata} {params.patient_sex} {output.events} {output.cluster_adata}
        """

rule filter_clone_cell_events:
    input:
        adata=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5',
        events=output_directory + '/data/dlp/clone_cell_events/events_{patient_id}.csv.gz',
        problematic_cells=problem_cells_csv,
        outlier_cells=output_directory + '/data/dlp/cn_events/outlier_cells.csv',
        wgd_cells=output_directory + '/data/dlp/cn_events/wgd_cells.csv',
    output:
        filtered_events=output_directory + '/data/dlp/clone_cell_events/filtered_events_{patient_id}.csv.gz',
        merged_events=output_directory + '/data/dlp/clone_cell_events/merged_events_{patient_id}.csv.gz',
    shell:
        """
        {python_bin} {scripts_dir}/filter_clone_cell_events.py {input.adata} {input.events} {input.problematic_cells} {input.outlier_cells} {input.wgd_cells} {output.filtered_events} {output.merged_events}
        """

rule create_all_clone_cell_events:
    input:
        expand(output_directory + '/data/dlp/clone_cell_events/events_{patient_id}.csv.gz', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/clone_cell_events/filtered_events_{patient_id}.csv.gz', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/clone_cell_events/merged_events_{patient_id}.csv.gz', patient_id=patient_ids),
