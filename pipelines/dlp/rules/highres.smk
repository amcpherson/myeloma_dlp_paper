
def get_highres_inputs(wildcards):
    patient_bams_info = bams_info.set_index('isabl_patient_id').loc[wildcards.patient_id]
    if wildcards.bam_type == '_controls':
        return {
            'tumor': patient_bams_info['MONDRIAN_ALIGNMENT_control_bam'],
        }
    else:
        return {
            'tumor': patient_bams_info['MONDRIAN_ALIGNMENT_bam'],
        }


hmmcopy_utils_bin = config.get('hmmcopy_utils_bin', 'hmmcopy_utils')

chromosomes=[str(a) for a in range(1, 23)] + ['X', 'Y']

rule run_highres_readcounter:
    input:
        unpack(get_highres_inputs),
    output:
        csv=temp_directory+'/highres{bam_type}/highres_{patient_id}_chr{chromosome}.csv.gz',
    params:
        binsize=50000,
        min_mapq=20,
    shell:
        """
        {hmmcopy_utils_bin} readcounter \
            --infile {input.tumor} \
            --outdir {output.csv} \
            -w {params.binsize} \
            -m {params.min_mapq} \
            --ncores 16  --tabular \
            --chromosomes {wildcards.chromosome}
        """


rule create_highres_anndata:
    input:
        csvs=lambda wildcards: expand(temp_directory+f'/highres{wildcards.bam_type}/highres_{wildcards.patient_id}_chr{{chromosome}}.csv.gz', chromosome=chromosomes)
    params:
        csvs_args=lambda wildcards, input: ' '.join(f'--counts_filenames {a}' for a in input.csvs)
    output:
        output_directory + '/data/dlp/highres{bam_type}/highres_{patient_id}.h5ad',
    shell:
        """
        {python_bin} {scripts_dir}/create_highres_anndata.py \
            {params.csvs_args} \
            --patient_id {wildcards.patient_id} \
            --anndata_filename {output} \
            --fasta_filename {genome_fasta_filename}
        """


rule run_all_highres_anndata:
    input:
        expand(output_directory + '/data/dlp/highres{bam_type}/highres_{patient_id}.h5ad', patient_id=patient_ids, bam_type=['', '_controls']),

