def get_wgd_candidates_inputs(wildcards):
    study_dataset_ids = sample_metadata.loc[sample_metadata['patient_id'] == wildcards.patient_id, ['study', 'dataset_id']].values
    return {
        'patient': output_directory+'/{study}/cnv/{patient_id}.h5ad',
        'dataset': [output_directory+f'/{study}/dataset_cnv/cnv_filtered_{dataset_id}.h5ad' for study, dataset_id in study_dataset_ids],
    }


rule wgd_candidates:
    input:
        unpack(get_wgd_candidates_inputs)
    params:
        dataset_args=lambda wildcards, input: ' '.join(f'--dataset_adata_filename {a}' for a in input.dataset)
    output:
        cells=output_directory+'/{study}/wgd_candidates/cells_{patient_id}.csv.gz',
        libraries=output_directory+'/{study}/wgd_candidates/libraries_{patient_id}.csv',
        candidates=output_directory+'/{study}/wgd_candidates/candidates_{patient_id}.h5ad',
        clones=output_directory+'/{study}/wgd_candidates/clones_{patient_id}.h5ad',
    shell:
        """
        {python_bin} {scripts_dir}/compute_wgd_candidates.py \
            {input.patient} {output.cells} {output.libraries} {output.candidates} {output.clones} \
            {params.dataset_args}
        """


rule create_all_wgd_candidates:
    input:
        expand(output_directory+'/{study}/wgd_candidates/cells_{patient_id}.csv.gz', zip, patient_id=patient_ids, study=patient_studies),
