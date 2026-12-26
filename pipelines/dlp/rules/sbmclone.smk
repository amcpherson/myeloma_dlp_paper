def get_isabl_sbmclone_outputs(wildcards):
    patient_id = wildcards.patient_id
    patient_sbmclone = sbmclone_info.set_index('isabl_patient_id').loc[patient_id]
    return {
        'snvs': patient_sbmclone['SBMCLONE_snvs'],
        'cells': patient_sbmclone['SBMCLONE_cells'],
        'alt_counts_npz': patient_sbmclone['SBMCLONE_alt_counts_npz'],
        'ref_counts_npz': patient_sbmclone['SBMCLONE_ref_counts_npz'],
    }
    
def get_mutect_vcfs(wildcards):
    patient_mutect = snv_info.set_index('isabl_patient_id').loc[wildcards.patient_id:wildcards.patient_id, 'MONDRIAN_VARIANTCALLING_mutect'].values.tolist()
    return patient_mutect

def get_museq_vcfs(wildcards):
    patient_museq = snv_info.set_index('isabl_patient_id').loc[wildcards.patient_id:wildcards.patient_id, 'MONDRIAN_VARIANTCALLING_museq'].values.tolist()
    return patient_museq

# sbmclone parameters
seeds = np.arange(sbmclone_restarts)


rule create_snv_input:
    input:
        unpack(get_isabl_sbmclone_outputs),
        cna_adata=output_directory + '/data/dlp/signals/signals_{patient_id}.h5',
        mutect_vcfs=get_mutect_vcfs,
        museq_vcfs=get_museq_vcfs,
    params:
        mutect_arg=lambda wildcards, input: ' '.join(['--mutect_vcf ' + f for f in input.mutect_vcfs]),
        museq_arg=lambda wildcards, input: ' '.join(['--museq_vcf ' + f for f in input.museq_vcfs]),
    output:
        filtered_adata=output_directory + '/data/dlp/anndatas/snvs_{patient_id}.h5',
        phertilizer_snvs=output_directory + '/data/dlp/phertilizer/phertilizer_input/variant_reads_{patient_id}.tsv',
        phertilizer_total=output_directory + '/data/dlp/phertilizer/phertilizer_input/total_reads_{patient_id}.tsv',
        phertilizer_celllist=output_directory + '/data/dlp/phertilizer/phertilizer_input/cell_list_{patient_id}.txt',
        sbmclone_matrix=output_directory + '/data/dlp/sbmclone/sbmclone_input/genotype_matrix_{patient_id}.npz',
        sbmclone_cells=output_directory + '/data/dlp/sbmclone/sbmclone_input/cells_{patient_id}.csv',
        sbmclone_snvs=output_directory + '/data/dlp/sbmclone/sbmclone_input/snvs_{patient_id}.csv'
    resources:
        mem_mb=32000,
        runtime=59,
        #partition='cpushort'
    shell:
        """
        {python_bin} {scripts_dir}/create_snv_input.py \
            --cna_adata {input.cna_adata} \
            --output_adata {output.filtered_adata} \
            --alt_counts_npz {input.alt_counts_npz} \
            --ref_counts_npz {input.ref_counts_npz} \
            --snvs_csv {input.snvs} \
            --cells_csv {input.cells} \
            {params.mutect_arg} \
            {params.museq_arg} \
            --phertilizer_snvs {output.phertilizer_snvs} \
            --phertilizer_total {output.phertilizer_total} \
            --phertilizer_celllist {output.phertilizer_celllist} \
            --sbmclone_matrix  {output.sbmclone_matrix} \
            --sbmclone_cells {output.sbmclone_cells} \
            --sbmclone_snvs {output.sbmclone_snvs} \
            --ref_genome_fasta {genome_fasta_filename} \
            --max_loh_allowed {max_loh_allowed} \
            --min_alt_reads {min_alt_reads} \
            --min_tlod {min_TLOD} \
            --min_vaf {min_VAF}
        """

rule run_sbmclone:
    input:
        matrix = output_directory + '/data/dlp/sbmclone/sbmclone_input/genotype_matrix_{patient_id}.npz',
    output:
        output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/result_{patient_id}.{seed}.pickle'
    resources:
        runtime=60*24*7,
        mem_mb=32000,
    params:
        seed = "{seed}",
        outdir = output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}',
    conda: "sbmclone"
    shell:
        """
        mkdir -p {params.outdir}
        {python_sbmclone_bin} {scripts_dir}/run_sbmclone.py {input.matrix} {output} {params.seed} --max_blocks {sbmclone_max_blocks}
        """

rule process_sbmclone_output:
    input:
        runs = expand(output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/result_{patient_id}.{seed}.pickle', seed = seeds, allow_missing = True),
        matrix=output_directory + '/data/dlp/sbmclone/sbmclone_input/genotype_matrix_{patient_id}.npz',
        cells=output_directory + '/data/dlp/sbmclone/sbmclone_input/cells_{patient_id}.csv',
        snvs=output_directory + '/data/dlp/sbmclone/sbmclone_input/snvs_{patient_id}.csv'
    output:
        matrix_fig = output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/matrix_fig.png',
        obj_fig = output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/objectives.png',
        cell_ari_fig = output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/row_block_ari.png',
        row_ari_fig = output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/col_block_ari.png',
        density_fig = output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/density_fig.png',
        cell_table = output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/cells.csv',
        snv_table = output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/snvs.csv'
        # this script also produces a bunch of other outputs that are not enumerated here
    conda: "sbmclone"
    resources:
        mem_mb=32000,
        runtime=59,
        partition='cpushort'
    shell:
        """
        {python_sbmclone_bin} {scripts_dir}/process_sbmclone_output.py {input.runs} {input.matrix} {input.cells} {input.snvs} {output.matrix_fig}
        """


rule run_all_sbmclone:
    input:
        expand(output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/cells.csv', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/sbmclone/sbmclone_output/{patient_id}/snvs.csv', patient_id=patient_ids),
