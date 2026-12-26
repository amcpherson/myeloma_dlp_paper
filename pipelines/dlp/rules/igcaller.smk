
igcaller_python_bin = config['igcaller_python_bin']
igcaller_script = config['igcaller_script']


def get_igcaller_inputs(wildcards):
    patient_bams_info = bams_info.set_index('isabl_patient_id').loc[wildcards.patient_id]
    return {
        'tumor': patient_bams_info['MONDRIAN_ALIGNMENT_bam'],
        'normal': patient_bams_info['normal_bam'],
    }


rule create_ig_bam:
    input:
        unpack(get_igcaller_inputs),
    output:
        tumor=output_directory + '/data/dlp/igcaller/{patient_id}/tumor.bam',
        normal=output_directory + '/data/dlp/igcaller/{patient_id}/normal.bam',
    params:
        mapq=15,
        coordsToSubset='14:106052774-107288051 22:22380000-23266000 2:89131589-90274600',
    shell:
        """
        samtools view -h -F 1024 -q {params.mapq} -b {input.tumor} {params.coordsToSubset} > {output.tumor}
        samtools index {output.tumor}
        samtools view -h -F 1024 -q {params.mapq} -b {input.normal} {params.coordsToSubset} > {output.normal}
        samtools index {output.normal}
        """


rule igcaller:
    input:
        tumor=output_directory + '/data/dlp/igcaller/{patient_id}/tumor.bam',
        normal=output_directory + '/data/dlp/igcaller/{patient_id}/normal.bam'
    params:
        result_directory=output_directory + '/data/dlp/igcaller/{patient_id}/results/',
    output:
        output_directory + '/data/dlp/igcaller/{patient_id}/results/oncogenic_IG_rearrangements.tsv',
        output_directory + '/data/dlp/igcaller/{patient_id}/results/oncogenic_IG_rearrangements_barcodes.tsv',
    shell:
        """
        prefix=`basename -s .bam {input.tumor}`
        {igcaller_python_bin} {igcaller_script} -V hg19 -C ensembl \
            -T {input.tumor} -N {input.normal} -R {genome_fasta_filename} \
            --singleCell \
            --outputPath {params.result_directory}
        mv {params.result_directory}/${{prefix}}_IgCaller/${{prefix}}_output_CSR.tsv {params.result_directory}/CSR.tsv
        mv {params.result_directory}/${{prefix}}_IgCaller/${{prefix}}_output_filtered.tsv {params.result_directory}/filtered.tsv
        mv {params.result_directory}/${{prefix}}_IgCaller/${{prefix}}_output_IGH.tsv {params.result_directory}/IGH.tsv
        mv {params.result_directory}/${{prefix}}_IgCaller/${{prefix}}_output_IGK.tsv {params.result_directory}/IGK.tsv
        mv {params.result_directory}/${{prefix}}_IgCaller/${{prefix}}_output_IGL.tsv {params.result_directory}/IGL.tsv
        mv {params.result_directory}/${{prefix}}_IgCaller/${{prefix}}_output_oncogenic_IG_rearrangements.tsv {params.result_directory}/oncogenic_IG_rearrangements.tsv
        mv {params.result_directory}/${{prefix}}_IgCaller/${{prefix}}_output_oncogenic_IG_rearrangements_barcodes.tsv {params.result_directory}/oncogenic_IG_rearrangements_barcodes.tsv
        """


rule run_all_igcaller:
    input:
        expand(output_directory + '/data/dlp/igcaller/{patient_id}/results/oncogenic_IG_rearrangements.tsv', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/igcaller/{patient_id}/results/oncogenic_IG_rearrangements_barcodes.tsv', patient_id=patient_ids),
