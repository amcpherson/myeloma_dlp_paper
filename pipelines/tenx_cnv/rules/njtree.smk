
rule compute_nj_tree:
    input:
        adata=output_directory+'/{study}/mspcf/rebin_{patient_id}.h5ad',
    params:
        patient_sex=lambda wildcards, input: patient_metadata.set_index('patient_id').loc[wildcards.patient_id, 'sex']
    output:
        tree=output_directory+'/{study}/nj_tree/nj_tree_{patient_id}.new',
        adata=output_directory+'/{study}/nj_tree/adata_ar_{patient_id}.h5ad',
        events=output_directory+'/{study}/nj_tree/events_{patient_id}.csv.gz',
    shell:
        """
        {python_bin} {scripts_dir}/compute_nj_tree.py {input.adata} {params.patient_sex} {output.tree} {output.adata} {output.events}
        """

rule create_all_nj:
    input:
        expand(output_directory+'/{study}/nj_tree/nj_tree_{patient_id}.new', patient_id=patient_ids, study=patient_studies),
