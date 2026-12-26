
rule resegment_mspcf:
    input:
        adata=output_directory+'/{study}/cnv/{patient_id}.h5ad',
    output:
        rebin=output_directory+'/{study}/mspcf/rebin_{patient_id}.h5ad',
        segment=output_directory+'/{study}/mspcf/segment_{patient_id}.h5ad',
    shell:
        """
        {python_bin} {scripts_dir}/compute_segments_mspcf.py {input.adata} {output.rebin} {output.segment}
        """

rule create_all_mspcf:
    input:
        expand(output_directory+'/{study}/mspcf/rebin_{patient_id}.h5ad', zip, patient_id=patient_ids, study=patient_studies),
        expand(output_directory+'/{study}/mspcf/segment_{patient_id}.h5ad', zip, patient_id=patient_ids, study=patient_studies),
