
rule compute_trio_events:
    input:
        adata=output_directory + '/data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5',
    params:
        patient_sex=lambda wildcards, input: patient_info.set_index('isabl_patient_id').loc[wildcards.patient_id, 'sex']
    output:
        events=output_directory + '/data/dlp/trio_events/events_{patient_id}.csv.gz',
    shell:
        """
        {python_bin} {scripts_dir}/compute_trio_events.py {input.adata} {params.patient_sex} {output.events}
        """

rule create_all_trio_events:
    input:
        expand(output_directory + '/data/dlp/trio_events/events_{patient_id}.csv.gz', patient_id=patient_ids),
