
rule create_medicc2_input:
    input:
        resegmented_cn=output_directory+'/{study}/mspcf/segment_{patient_id}.h5ad',
    output:
        medicc2_input=output_directory+'/{study}/medicc2/input/{patient_id}.tsv',
    shell:
        """
        {python_bin} {scripts_dir}/prep_medicc2_input.py {input.resegmented_cn} {output.medicc2_input}
        """

rule run_medicc2:
    input:
        medicc2_input=output_directory+'/{study}/medicc2/input/{patient_id}.tsv',
    params:
        medicc2_output_dir=output_directory+'/{study}/medicc2/output/{patient_id}/',
    output:
        medicc2_tree=output_directory+'/{study}/medicc2/output/{patient_id}/{patient_id}_final_tree.new',
        medicc2_cn=output_directory+'/{study}/medicc2/output/{patient_id}/{patient_id}_final_cn_profiles.tsv',
        medicc2_events=output_directory+'/{study}/medicc2/output/{patient_id}/{patient_id}_copynumber_events_df.tsv',
    shell:
        """
        mkdir -p {params.medicc2_output_dir}

        if command -v docker &> /dev/null; then
            echo "Docker is available. Using Docker..."
            CMD="docker run --platform linux/x86_64 --rm -v {analysis_repo}:{analysis_repo} -v {output_directory}:{output_directory} amcpherson/medicc2:latest"
        elif command -v singularity &> /dev/null; then
            echo "Docker is not available. Falling back to Singularity..."
            CMD="singularity run --bind {analysis_repo}:{analysis_repo} --bind {output_directory}:{output_directory} docker://amcpherson/medicc2:latest"
        else
            echo "Neither Docker nor Singularity is installed, not using containers..."
            CMD=""
        fi

        ${{CMD}} medicc2 \
            -j 12 \
            --input-type t \
            --total-copy-numbers \
            --input-allele-columns cn \
            --verbose \
            --plot none \
            --events \
            {input} \
            {params.medicc2_output_dir}
        """

rule run_medicc2_ar:
    input:
        medicc2_tree=output_directory+'/{study}/medicc2/output/{patient_id}/{patient_id}_final_tree.new',
        medicc2_events=output_directory+'/{study}/medicc2/output/{patient_id}/{patient_id}_copynumber_events_df.tsv',
        rebin_cn=output_directory+'/{study}/mspcf/rebin_{patient_id}.h5ad',
    params:
        patient_sex=lambda wildcards, input: patient_metadata.set_index('patient_id').loc[wildcards.patient_id, 'sex']
    output:
        adata_ar=output_directory+'/{study}/medicc2/adata_ar_{patient_id}.h5ad',
        events=output_directory+'/{study}/medicc2/events_{patient_id}.csv.gz',
        tree=output_directory+'/{study}/medicc2/tree_{patient_id}.pickle',
    shell:
        """
        {python_bin} {scripts_dir}/compute_ancestral_reconstruction.py \
            {input.medicc2_tree} {input.medicc2_events} {input.rebin_cn} {params.patient_sex} \
            {output.adata_ar} {output.events} {output.tree}
        """

rule create_all_medicc2:
    input:
        expand(output_directory+'/{study}/medicc2/input/{patient_id}.tsv', zip, patient_id=patient_ids, study=patient_studies),
        expand(output_directory+'/{study}/medicc2/output/{patient_id}/{patient_id}_final_tree.new', zip, patient_id=patient_ids, study=patient_studies),
        expand(output_directory+'/{study}/medicc2/output/{patient_id}/{patient_id}_final_cn_profiles.tsv', zip, patient_id=patient_ids, study=patient_studies),
        expand(output_directory+'/{study}/medicc2/adata_ar_{patient_id}.h5ad', zip, patient_id=patient_ids, study=patient_studies),
        expand(output_directory+'/{study}/medicc2/events_{patient_id}.csv.gz', zip, patient_id=patient_ids, study=patient_studies),

