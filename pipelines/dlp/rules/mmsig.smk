rule create_mmsig_inputs:
    input:
        raw_adata=output_directory + '/data/dlp/anndatas/snvs_{patient_id}.h5',
        sbmclone_cells = output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/cells.csv',
        sbmclone_snvs = output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/snvs.csv',
        phertilizer_cells=output_directory + '/data/dlp/phertilizer/phertilizer_output/cell_clusters_{patient_id}.csv',
        phertilizer_cell_ids=output_directory + '/data/dlp/phertilizer/phertilizer_input/cell_list_{patient_id}.txt',
        phertilizer_snvs=output_directory + '/data/dlp/phertilizer/phertilizer_output/snv_clusters_{patient_id}.csv',
    output:
        sbmclone_var=output_directory + '/data/dlp/mmsig/mmsig_input/sbmclone_{patient_id}_var.csv.gz',
        phertilizer_var=output_directory + '/data/dlp/mmsig/mmsig_input/phertilizer_{patient_id}_var.csv.gz',
    params:
        outdir=output_directory + '/data/dlp/mmsig/mmsig_input'
    resources:
        mem_mb=32000,
        runtime=59,
        partition='cpushort'
    shell:
        """
        mkdir -p {params.outdir}
        {python_bin} {scripts_dir}/create_mmsig_inputs.py \
            --raw_adata {input.raw_adata} \
            --ref_genome_fasta {genome_fasta_filename} \
            --sbmclone_cells {input.sbmclone_cells} \
            --sbmclone_snvs {input.sbmclone_snvs} \
            --phertilizer_cells {input.phertilizer_cells} \
            --phertilizer_snvs {input.phertilizer_snvs} \
            --phertilizer_cell_ids {input.phertilizer_cell_ids} \
            --output_sbmclone {output.sbmclone_var} \
            --output_phertilizer {output.phertilizer_var} \
        """

showed_warning = set()

def is_platinum_exposed(wildcards):
    if wildcards.patient_id in clinical_data.index:
        return 'TRUE' if clinical_data.loc[wildcards.patient_id, 'sample_exposure_to_platium'] == 'yes' else 'FALSE'
    else:
        if wildcards.patient_id not in showed_warning:
            print(f'WARNING: patient {wildcards.patient_id} is missing from clinical data table, assuming no platinum/melphalan exposure')
            showed_warning.add(wildcards.patient_id)
        return 'FALSE'
def is_melphalan_exposed(wildcards):
    if wildcards.patient_id in clinical_data.index:
        return 'TRUE' if clinical_data.loc[wildcards.patient_id, 'sample_exposure_to_mel'] == 'yes' else 'FALSE'
    else:
        if wildcards.patient_id not in showed_warning:
            print(f'WARNING: patient {wildcards.patient_id} is missing from clinical data table, assuming no platinum/melphalan exposure')
            showed_warning.add(wildcards.patient_id)
        return 'FALSE'
        
rule run_mmsig:
    input:
        snvs=output_directory + '/data/dlp/mmsig/mmsig_input/{method}_{patient_id}_var.csv.gz',
    params:
        include_platinum=is_platinum_exposed,
        include_mm1=is_melphalan_exposed,
    output:
        sig_robj=output_directory + '/data/dlp/mmsig/mmsig_output/{method}_mmsig_{patient_id}_mmsig.Robj',
        sig_estimate_csv=output_directory + '/data/dlp/mmsig/mmsig_output/{method}_mmsig_{patient_id}_mmsig_estimate.csv',
        sig_bootstrap_csv=output_directory + '/data/dlp/mmsig/mmsig_output/{method}_mmsig_{patient_id}_mmsig_bootstrap.csv',
    resources:
        runtime=59,
        mem_mb=16000,
        partition='cpushort'
    shell:
        """
        if command -v docker &> /dev/null; then
            echo "Docker is available. Using Docker..."
            CMD="docker run --platform linux/x86_64 --rm -v {analysis_repo}:{analysis_repo} -v {output_directory}:{output_directory} -v {r_packages_dir}:/user-library -v `pwd`:/home/rstudio {rocker_img}"
        elif command -v singularity &> /dev/null; then
            echo "Docker is not available. Falling back to Singularity..."
            CMD="singularity run --bind {analysis_repo}:{analysis_repo} --bind {output_directory}:{output_directory} -B {r_packages_dir}:/user-library -B `pwd`:/home/rstudio docker://{rocker_img}"
        else
            echo "Neither Docker nor Singularity is installed, not using containers..."
            CMD=""
        fi

        ${{CMD}} Rscript {scripts_dir}/run_mmsig.R \
            {input.snvs} {cosmic_ref} {output.sig_robj} {output.sig_estimate_csv} {output.sig_bootstrap_csv} {params.include_platinum} {params.include_mm1}
        """

rule run_all_mmsig:
    input:
        expand(output_directory + '/data/dlp/mmsig/mmsig_output/{method}_mmsig_{patient_id}_mmsig.Robj', method=['sbmclone', 'phertilizer'], patient_id=patient_ids),