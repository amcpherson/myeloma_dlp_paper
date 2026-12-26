
rule reassign_cells:
    input:
        cna_adata=output_directory + '/data/dlp/signals/signals_{patient_id}.h5',
        snv_adata=output_directory + '/data/dlp/anndatas/snvs_{patient_id}.h5',
        phertilizer_cell_ids=output_directory + '/data/dlp/phertilizer/phertilizer_input/cell_list_{patient_id}.txt',
        phertilizer_cells=output_directory + '/data/dlp/phertilizer/phertilizer_output/cell_clusters_{patient_id}.csv',
        phertilizer_snvs=output_directory + '/data/dlp/phertilizer/phertilizer_output/snv_clusters_{patient_id}.csv',
        sbmclone_cells=output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/cells.csv',
        sbmclone_snvs=output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/snvs.csv',
    params:
        max_ploidy=reassignment_max_ploidy,
        min_cn_improvement=reassignment_min_cn_improvement,
        cn_fuzzy_range=reassignment_cn_fuzzy_range
    output:
        reassigned_cna_adata=output_directory + '/data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5',
        reassigned_snv_adata=output_directory + '/data/dlp/reassigned_adatas/reassigned_snv_{patient_id}.h5'
    resources:
        runtime=59,
        mem_mb=16000,
        partition='cpushort'
    shell:
        """
        {python_bin} {scripts_dir}/reassign_cells.py \
            --cna_adata {input.cna_adata} \
            --snv_adata {input.snv_adata} \
            --reassigned_cna_adata {output.reassigned_cna_adata} \
            --reassigned_snv_adata {output.reassigned_snv_adata} \
            --phertilizer_cell_ids {input.phertilizer_cell_ids} \
            --phertilizer_cells {input.phertilizer_cells} \
            --phertilizer_snvs {input.phertilizer_snvs} \
            --sbmclone_cells {input.sbmclone_cells} \
            --sbmclone_snvs {input.sbmclone_snvs} \
            --max_ploidy {params.max_ploidy} \
            --min_cn_improvement {params.min_cn_improvement} \
            --cn_fuzzy_range {params.cn_fuzzy_range} \
        """

rule create_summary_html:
    input:
        expand(output_directory + '/data/dlp/filtered_svs/{patient_id}_filtered_svs.csv.gz', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/reassigned_adatas/reassigned_snv_{patient_id}.h5', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/mmsig/mmsig_output/sbmclone_mmsig_{patient_id}_mmsig_estimate.csv', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/mmsig/mmsig_output/sbmclone_mmsig_{patient_id}_mmsig_bootstrap.csv', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/mmsig/mmsig_output/phertilizer_mmsig_{patient_id}_mmsig_estimate.csv', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/mmsig/mmsig_output/phertilizer_mmsig_{patient_id}_mmsig_bootstrap.csv', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/nj_tree/nj_tree_{patient_id}.new', patient_id=patient_ids),
    params:
        patients=','.join(patient_ids)
    output:
        output_directory + '/data/dlp/summary/reassigned_overview.html'
    resources:
        runtime=59,
        mem_mb=32000,
        partition='cpushort'
    shell:
        """
        {python_bin} {scripts_dir}/create_rconnect_html.py \
            --repo_dir {analysis_repo} \
            --project_dir {output_directory} \
            --outfile {output} \
            --patient_ids {params.patients}
        """

rule run_reassignment:
    input:
        expand(output_directory + '/data/dlp/reassigned_adatas/reassigned_snv_{patient_id}.h5', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5', patient_id=patient_ids)

