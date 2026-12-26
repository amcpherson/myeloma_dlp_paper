

rule create_anndata:
    input:
        output_directory+'/{study}/raw_data/{dataset_id}_cnv_data.h5'
    params:
        study=lambda wildcards, input: sample_metadata.set_index('dataset_id').loc[wildcards.dataset_id, 'study'],
        patient_id=lambda wildcards, input: sample_metadata.set_index('dataset_id').loc[wildcards.dataset_id, 'patient_id'],
        description=lambda wildcards, input: sample_metadata.set_index('dataset_id').loc[wildcards.dataset_id, 'description'],
    output:
        output_directory+'/{study}/dataset_cnv/cnv_raw_{dataset_id}.h5ad'
    shell:
        """
        {python_bin} {scripts_dir}/create_10x_anndata.py \
            {input} {params.patient_id} {wildcards.dataset_id} {params.description} {output} \
            --rt_bigwig {rt_bigwig_filename}
        """


rule filter_hmmcopy:
    input:
        adata=output_directory+'/{study}/dataset_cnv/cnv_raw_{dataset_id}.h5ad'
    params:
        thresholds_yaml=output_directory+'/{study}/qc_thresholds/qc_{dataset_id}.yaml',
        patient_sex=lambda wildcards, input: sample_metadata.set_index('dataset_id').loc[wildcards.dataset_id, 'sex'],
    output:
        qc_html=output_directory+'/{study}/dataset_cnv/qc_{dataset_id}.html',
        output_adata_h5=output_directory+'/{study}/dataset_cnv/cnv_filtered_{dataset_id}.h5ad',
    shell:
        """
        {python_bin} {scripts_dir}/filter_10x_anndata.py {input.adata} \
            {params.thresholds_yaml} {output.qc_html} {output.output_adata_h5} \
            {qc_training_csv} {params.patient_sex}
        """


def get_merge_anndatas_inputs(wildcards):
    patient_id = wildcards.patient_id
    study_dataset_ids = sample_metadata.loc[sample_metadata['patient_id'] == patient_id, ['study', 'dataset_id']].values
    return {
        'dataset': [output_directory+f'/{study}/dataset_cnv/cnv_filtered_{dataset_id}.h5ad' for study, dataset_id in study_dataset_ids],
    }


rule merge_anndatas:
    input:
        unpack(get_merge_anndatas_inputs)
    params:
        merge_args=lambda wildcards, input: ' '.join(f'--input_filename {a}' for a in input.dataset)
    output:
        output_directory+'/{study}/cnv/{patient_id}.h5ad'
    shell:
        """
        {python_bin} {scripts_dir}/merge_10x_anndata.py \
            {params.merge_args} {output}
        """


rule create_all_anndatas:
    input:
        expand(output_directory+'/{study}/dataset_cnv/cnv_raw_{dataset_id}.h5ad', zip, dataset_id=dataset_ids, study=dataset_studies),
        expand(output_directory+'/{study}/dataset_cnv/cnv_filtered_{dataset_id}.h5ad', zip, dataset_id=dataset_ids, study=dataset_studies),
        expand(output_directory+'/{study}/dataset_cnv/qc_{dataset_id}.html', zip, dataset_id=dataset_ids, study=dataset_studies),
        expand(output_directory+'/{study}/cnv/{patient_id}.h5ad', zip, patient_id=patient_ids, study=patient_studies),
