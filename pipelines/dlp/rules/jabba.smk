
jabba_img = config.get('jabba_img', 'mskilab/jabba:latest')


checkpoint create_jabba_inputs:
    """
    Create JaBbA inputs for each cluster in the reassigned CNA anndata.
    This is a checkpoint because it creates a dynamic number of outputs (one per cluster).
    """
    input:
        reassigned_cna_adata=output_directory + '/data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5',
        destruct_breakpoints=output_directory + '/data/dlp/destruct/destruct_breakpoints_{patient_id}.csv',
    output:
        manifest=output_directory + '/data/dlp/jabba/inputs/{patient_id}/manifest.txt',
    params:
        output_dir=output_directory + '/data/dlp/jabba/inputs/{patient_id}',
    resources:
        mem_mb=16000,
        runtime=60,
        partition='cpushort',
    shell:
        """
        {python_bin} {scripts_dir}/create_jabba_inputs.py \
            --reassigned_cna_adata {input.reassigned_cna_adata} \
            --destruct_breakpoints {input.destruct_breakpoints} \
            --output_dir {params.output_dir} \
            --patient_id {wildcards.patient_id}
        """


def get_jabba_cluster_ids(wildcards):
    """
    Get cluster IDs from the checkpoint output manifest.
    """
    checkpoint_output = checkpoints.create_jabba_inputs.get(patient_id=wildcards.patient_id).output.manifest
    with open(checkpoint_output) as f:
        cluster_ids = [line.strip() for line in f if line.strip()]
    return cluster_ids


rule run_jabba:
    """
    Run JaBbA for a single patient/cluster combination.
    """
    input:
        copynumber=output_directory + '/data/dlp/jabba/inputs/{patient_id}/{cluster_id}_copynumber.csv',
        breakpoints=output_directory + '/data/dlp/jabba/inputs/{patient_id}/{cluster_id}_breakpoints.bedpe',
    output:
        jabba_rds=output_directory + '/data/dlp/jabba/output/{patient_id}/{cluster_id}/jabba.rds',
    params:
        output_dir=output_directory + '/data/dlp/jabba/output/{patient_id}/{cluster_id}',
    resources:
        mem_mb=32000,
        runtime=60*24,
    shell:
        """
        mkdir -p {params.output_dir}
        
        if command -v docker &> /dev/null; then
            echo "Docker is available. Using Docker..."
            docker run --platform linux/x86_64 --rm \
                -v `pwd`:`pwd` \
                -v {output_directory}:{output_directory} \
                -w `pwd` \
                {jabba_img} jba \
                {input.breakpoints} \
                {input.copynumber} \
                --outdir {params.output_dir}
        elif command -v singularity &> /dev/null; then
            echo "Docker is not available. Falling back to Singularity..."
            singularity run \
                --bind `pwd`:`pwd` \
                --bind {output_directory}:{output_directory} \
                docker://{jabba_img} jba \
                {input.breakpoints} \
                {input.copynumber} \
                --outdir {params.output_dir}
        else
            echo "Neither Docker nor Singularity is installed!"
            exit 1
        fi
        """


def aggregate_jabba_outputs(wildcards):
    """
    Aggregate all JaBbA outputs for a patient after the checkpoint.
    """
    cluster_ids = get_jabba_cluster_ids(wildcards)
    return expand(
        output_directory + '/data/dlp/jabba/output/{patient_id}/{cluster_id}/jabba.rds',
        patient_id=wildcards.patient_id,
        cluster_id=cluster_ids
    )


rule aggregate_jabba_patient:
    """
    Aggregate all JaBbA outputs for a single patient.
    """
    input:
        aggregate_jabba_outputs
    output:
        done=output_directory + '/data/dlp/jabba/output/{patient_id}/jabba_complete.txt',
    shell:
        """
        echo "JaBbA completed for patient {wildcards.patient_id}" > {output.done}
        echo "Outputs:" >> {output.done}
        for f in {input}; do
            echo "  $f" >> {output.done}
        done
        """


rule create_all_jabba:
    """
    Run JaBbA for all patients.
    """
    input:
        expand(output_directory + '/data/dlp/jabba/output/{patient_id}/jabba_complete.txt', patient_id=patient_ids),
