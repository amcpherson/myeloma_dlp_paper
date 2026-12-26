
rule filter_hmmcopy:
    input:
        adata=output_directory + '/data/dlp/hmmcopy/{patient_id}/hmmcopy_{aliquot_id}.h5ad',
    output:
        qc_html=output_directory + '/data/dlp/hmmcopy/qc_thresholds_{patient_id}__{aliquot_id}.html',
        output_adata_h5=output_directory + '/data/dlp/hmmcopy/hmmcopy_filtered_{patient_id}__{aliquot_id}.h5ad',
    shell:
        """
        {python_bin} {scripts_dir}/filter_hmmcopy.py {input.adata} \
            {wildcards.patient_id} {wildcards.aliquot_id} \
            {normal_thresholds_csv} {s_phase_thresholds_csv} {noisy_ploidy_thresholds_csv} \
            {output.qc_html} \
            {output.output_adata_h5}
        """


rule fix_hmmcopy:
    input:
        hmmcopy=output_directory + '/data/dlp/hmmcopy/{patient_id}/hmmcopy_{aliquot_id}.h5ad',
        bin_stats=output_directory + '/data/dlp/bespoke/bin_bias.csv.gz',
    output:
        output_directory + '/data/dlp/hmmcopy_fixed/{patient_id}/hmmcopy_fixed_{aliquot_id}.h5ad'
    shell:
        """
        {python_bin} {scripts_dir}/fix_hmmcopy.py {input.hmmcopy} {input.bin_stats} {output}
        """


def get_concat_hmmcopy_anndata_inputs(wildcards):
    patient_id = wildcards.patient_id
    aliquot_ids = hmmcopy_info.set_index('isabl_patient_id').loc[patient_id:patient_id, 'isabl_aliquot_id'].values
    return {
        'hmmcopy': [output_directory + f'/data/dlp/hmmcopy/hmmcopy_filtered_{patient_id}__{aliquot_id}.h5ad' for aliquot_id in aliquot_ids],
    }


rule concat_hmmcopy_adata:
    input:
        unpack(get_concat_hmmcopy_anndata_inputs)
    params:
        hmmcopy_args=lambda wildcards, input: ' '.join(f'--input_filename {a}' for a in input.hmmcopy)
    output:
        output_directory + '/data/dlp/hmmcopy/hmmcopy_concat_{patient_id}.h5ad'
    shell:
        """
        {python_bin} {scripts_dir}/concat_anndata.py {params.hmmcopy_args} {output}
        """


def get_create_signals_anndata_inputs(wildcards):
    patient_id = wildcards.patient_id
    return {
        'hmmcopy': output_directory + f'/data/dlp/hmmcopy/hmmcopy_concat_{patient_id}.h5ad',
        'signals': output_directory + f'/data/dlp/signals_raw/signals_raw_{patient_id}.h5',
    }


rule create_signals_anndata:
    input:
        unpack(get_create_signals_anndata_inputs)
    params:
        patient_sex=lambda wildcards, input: patient_info.set_index('isabl_patient_id').loc[wildcards.patient_id, 'sex']
    output:
        output_directory + '/data/dlp/signals/signals_{patient_id}.h5'
    shell:
        """
        {python_bin} {scripts_dir}/create_signals_anndata.py \
            {wildcards.patient_id} {params.patient_sex} \
            {input.hmmcopy} {input.signals} {output}
        """


rule write_signals_csvs:
    input:
        output_directory + '/data/dlp/signals/signals_{patient_id}.h5'
    params:
        output_prefix=output_directory + '/data/dlp/signals_csvs/signals_{patient_id}'
    output:
        obs=output_directory + '/data/dlp/signals_csvs/signals_{patient_id}_obs.csv.gz',
        var=output_directory + '/data/dlp/signals_csvs/signals_{patient_id}_var.csv.gz',
    shell:
        """
        {python_bin} {scripts_dir}/write_anndata_csvs.py \
            {input} {params.output_prefix}
        """


rule create_concat_hmmcopy:
    input:
        expand(output_directory + '/data/dlp/hmmcopy/hmmcopy_concat_{patient_id}.h5ad', patient_id=hmmcopy_patient_ids),


rule create_all_signals:
    input:
        expand(output_directory + '/data/dlp/hmmcopy/qc_thresholds_{patient_id}__{aliquot_id}.html', zip, patient_id=aliquot_patient_ids, aliquot_id=aliquot_ids),
        expand(output_directory + '/data/dlp/signals/signals_{patient_id}.h5', patient_id=patient_ids),


rule write_signals_csvs_all:
    input:
        expand(output_directory + '/data/dlp/signals_csvs/signals_{patient_id}_obs.csv.gz', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/signals_csvs/signals_{patient_id}_var.csv.gz', patient_id=patient_ids),


rule create_all_hmmcopy_fixed:
    input:
        expand(output_directory + '/data/dlp/hmmcopy_fixed/{patient_id}/hmmcopy_fixed_{aliquot_id}.h5ad', zip, patient_id=aliquot_patient_ids, aliquot_id=aliquot_ids),
