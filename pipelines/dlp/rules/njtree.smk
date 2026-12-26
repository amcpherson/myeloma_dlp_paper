
rule compute_nj_tree:
    input:
        adata=output_directory + '/data/dlp/signals/signals_{patient_id}.h5',
    params:
        patient_sex=lambda wildcards, input: patient_info.set_index('isabl_patient_id').loc[wildcards.patient_id, 'sex']
    output:
        tree=output_directory + '/data/dlp/nj_tree/nj_tree_{patient_id}.new',
        adata=output_directory + '/data/dlp/nj_tree/adata_ar_{patient_id}.h5ad',
        events=output_directory + '/data/dlp/nj_tree/events_{patient_id}.csv.gz',
    shell:
        """
        {python_bin} {scripts_dir}/compute_nj_tree.py {input.adata} {params.patient_sex} {output.tree} {output.adata} {output.events}
        """

rule create_all_nj:
    input:
        expand(output_directory + '/data/dlp/nj_tree/nj_tree_{patient_id}.new', patient_id=patient_ids),
