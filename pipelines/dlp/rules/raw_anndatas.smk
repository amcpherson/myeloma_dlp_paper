
def get_hmmcopy_anndata_inputs(wildcards):
    aliquot_hmmcopy = hmmcopy_info.set_index('isabl_aliquot_id').loc[wildcards.aliquot_id]
    return {
        'metrics': aliquot_hmmcopy['MONDRIAN_HMMCOPY_metrics'],
        'reads': aliquot_hmmcopy['MONDRIAN_HMMCOPY_reads'],
    }


rule create_hmmcopy_anndata:
    input:
        unpack(get_hmmcopy_anndata_inputs)
    params:
        patient_id=lambda wildcards, input: hmmcopy_info.set_index('isabl_aliquot_id').loc[wildcards.aliquot_id, 'isabl_patient_id'],
        sample_id=lambda wildcards, input: hmmcopy_info.set_index('isabl_aliquot_id').loc[wildcards.aliquot_id, 'isabl_sample_id'],
    output:
        output_directory + '/data/dlp/hmmcopy/{patient_id}/hmmcopy_{aliquot_id}.h5ad'
    shell:
        """
        mkdir -p $(dirname {output})
        {python_bin} {scripts_dir}/create_hmmcopy_anndata.py {input.metrics} {input.reads} \
            {params.patient_id} {params.sample_id} {wildcards.aliquot_id} {output} \
            --rt_bigwig {rt_bigwig_filename} \
        """


def get_create_raw_signals_anndata_inputs(wildcards):
    patient_id = wildcards.patient_id
    patient_signals = signals_info.set_index('isabl_patient_id').loc[patient_id]
    return {
        'signals': patient_signals['SIGNALS_hscn'],
    }


rule create_signals_raw_anndata:
    input:
        unpack(get_create_raw_signals_anndata_inputs)
    output:
        output_directory + '/data/dlp/signals_raw/signals_raw_{patient_id}.h5'
    shell:
        """
        {python_bin} {scripts_dir}/create_raw_signals_anndata.py \
            {input.signals} {output}
        """


rule create_raw_anndatas:
    input:
        expand(output_directory + '/data/dlp/signals_raw/signals_raw_{patient_id}.h5', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/hmmcopy/{patient_id}/hmmcopy_{aliquot_id}.h5ad', zip, patient_id=aliquot_patient_ids, aliquot_id=aliquot_ids),
