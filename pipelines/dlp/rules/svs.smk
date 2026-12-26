
def get_create_destruct_inputs(wildcards):
    patient_id = wildcards.patient_id
    patient_destruct = hmmcopy_info.set_index('isabl_patient_id').loc[patient_id:patient_id]

    patient_destruct = patient_destruct.dropna()
    
    if (patient_destruct['MONDRIAN_DESTRUCT_destruct_somatic_breakpoints'].isna().any() 
            or patient_destruct['MONDRIAN_DESTRUCT_destruct_counts'].isna().any()):
        n_na_breakpoints = patient_destruct['MONDRIAN_DESTRUCT_destruct_somatic_breakpoints'].isna().sum()
        n_na_counts = patient_destruct['MONDRIAN_DESTRUCT_destruct_counts'].isna().sum()
        raise ValueError(f"Missing DESTRUCT results for patient: {patient_id} (missing breakpoints: {n_na_breakpoints}/{len(patient_destruct)}, counts: {n_na_counts}/{len(patient_destruct)})")

    return {
        'breakpoints': patient_destruct['MONDRIAN_DESTRUCT_destruct_somatic_breakpoints'],
        'counts': patient_destruct['MONDRIAN_DESTRUCT_destruct_counts'],
    }


rule create_destruct:
    input:
        unpack(get_create_destruct_inputs)
    output:
        breakpoints=output_directory + '/data/dlp/destruct/destruct_breakpoints_{patient_id}.csv',
        counts=output_directory + '/data/dlp/destruct/destruct_counts_{patient_id}.csv.gz',
    params:
        breakpoints_args=lambda wildcards, input: ' '.join(f'--input_filename {a}' for a in input.breakpoints),
        counts_args=lambda wildcards, input: ' '.join(f'--input_filename {a}' for a in input.counts),
    shell:
        """
        {python_bin} {scripts_dir}/concat_csvs.py {params.breakpoints_args} {output.breakpoints}
        {python_bin} {scripts_dir}/concat_csvs.py {params.counts_args} {output.counts}
        """


rule annotate_svs:
    input:
        breakpoints=output_directory + '/data/dlp/destruct/destruct_breakpoints_{patient_id}.csv',
        mappability_bw=config.get('mappability_bw', ''),
        blacklist_bed=config.get('blacklist_bed', ''),
    output:
        output_directory + '/data/dlp/annotated_svs/{patient_id}_annotated_breakpoints.csv'
    resources:
        runtime=59,
        mem_mb=8000,
        partition='cpushort'
    shell:
        """
        {python_bin} {scripts_dir}/annotate_svs.py \
            --svs_breakpoints {input.breakpoints} \
            --mappability_bw {input.mappability_bw} \
            --blacklist_bed {input.blacklist_bed} \
            --output_breakpoints {output}
        """


rule filter_svs:
    input:
        reassignment_cna_adata=output_directory + '/data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5',
        destruct_counts=output_directory + '/data/dlp/destruct/destruct_counts_{patient_id}.csv.gz',
        destruct_breakpoints=output_directory + '/data/dlp/annotated_svs/{patient_id}_annotated_breakpoints.csv',
    params:
        min_unique_reads=svfilter_min_unique_reads,
        min_copy_changepoint=svfilter_min_copy_changepoint,
    output:
        output_directory + '/data/dlp/filtered_svs/{patient_id}_filtered_svs.csv.gz'
    resources:
        runtime=59,
        mem_mb=16000,
        partition='cpushort'
    shell:
        """
        {python_bin} {scripts_dir}/filter_svs.py \
            --reassignment_cna_adata {input.reassignment_cna_adata} \
            --destruct_counts {input.destruct_counts} \
            --destruct_breakpoints {input.destruct_breakpoints} \
            --outfile {output} \
            --min_unique_reads {params.min_unique_reads} \
            --min_copy_changepoint {params.min_copy_changepoint} \
            --patient_id {wildcards.patient_id}
        """



rule csv_to_vcf:
    input:
        output_directory + '/data/dlp/filtered_svs/{patient_id}_filtered_svs.csv.gz'
    output:
        vcf = output_directory + '/data/dlp/svtyper/{patient_id}/{patient_id}_breakpoints.vcf',
        bedpe = output_directory + '/data/dlp/svtyper/{patient_id}/{patient_id}_breakpoints.bedpe'
    threads: 1
    resources:
        mem_mb=1000*128,
        runtime=60*24*7,
    shell:
        '''
        CMD="singularity run --bind {output_directory}:{output_directory} --bind {analysis_repo}:{analysis_repo} -B {r_packages_dir}:/user-library -B `pwd`:/home/rstudio docker://{rocker_img}"
        ${{CMD}} Rscript {scripts_dir}/csv_to_vcf.R {wildcards.patient_id} {input} {output.vcf} {output.bedpe}
        '''

def get_bam_file(wildcards):
    my_bams = bams_info.loc[bams_info['isabl_aliquot_id'] == wildcards.aliquot_id, 'MONDRIAN_ALIGNMENT_bam']
    assert len(my_bams) == 1, f"expected 1 bam file for patient {wildcards.patient} and aliquot {wildcards.aliquot_id}, got {len(my_bams)}"
    return my_bams.values[0]

rule run_svtyper:
    input:
        vcf = output_directory + '/data/dlp/svtyper/{patient}/{patient}_breakpoints.vcf',
        bam_file = get_bam_file
    output:
        vcf = output_directory + '/data/dlp/svtyper/{patient}/{aliquot_id}_breakpoints.svtyper.vcf',
        readname = output_directory + '/data/dlp/svtyper/{patient}/{aliquot_id}_breakpoints.svtyper.readnames',
    threads: 6
    conda: "svtyper3"
    resources:
        mem_mb=1000*96,
        runtime=60*24*7,
    shell:
        """
        svtyper \
            -i {input.vcf} \
            -B {input.bam_file} \
            --read_names_out \
            --output_cell_ids \
            -m 25 \
            --both_sides \
            --output_matrices \
            -o {output.vcf}
        """    

rule create_all_destruct:
    input:
        expand(output_directory + '/data/dlp/destruct/destruct_breakpoints_{patient_id}.csv', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/destruct/destruct_counts_{patient_id}.csv.gz', patient_id=patient_ids),

rule run_sv_filtering:
    input:
        expand(output_directory + '/data/dlp/filtered_svs/{patient_id}_filtered_svs.csv.gz', patient_id=patient_ids)

rule run_all_svtyper:
    input:
        [output_directory + f'/data/dlp/svtyper/{r["isabl_patient_id"]}/{r["isabl_aliquot_id"]}_breakpoints.svtyper.vcf' for _, r in bams_info.iterrows()
        if r['isabl_patient_id'] in patient_ids 
        # only run SVtyper if the filtered SVs file exists and is not empty - otherwise Marc's R script fails
        if (os.path.exists(output_directory + f'/data/dlp/filtered_svs/{r["isabl_patient_id"]}_filtered_svs.csv.gz')
        and len(pd.read_csv(output_directory + f'/data/dlp/filtered_svs/{r["isabl_patient_id"]}_filtered_svs.csv.gz')) > 0)]
