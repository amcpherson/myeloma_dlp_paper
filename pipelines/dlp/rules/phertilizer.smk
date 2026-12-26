rule run_phertilizer:
    input: 
        variant=output_directory + '/data/dlp/phertilizer/phertilizer_input/variant_reads_{patient_id}.tsv',
        total=output_directory + '/data/dlp/phertilizer/phertilizer_input/total_reads_{patient_id}.tsv',
    output:
        cc=output_directory + '/data/dlp/phertilizer/phertilizer_output/cell_clusters_{patient_id}.csv',
        sc=output_directory + '/data/dlp/phertilizer/phertilizer_output/snv_clusters_{patient_id}.csv',
        tree=output_directory + '/data/dlp/phertilizer/phertilizer_output/tree_{patient_id}.png',
        txt=output_directory + '/data/dlp/phertilizer/phertilizer_output/text_{patient_id}.txt',
    resources:
        mem_mb=32000,
        runtime=59,
        partition='cpushort'
    shell:
        """
        export PATH=$PATH:{phertilizer_path}
        {phertilizer_bin} -f {input.variant} --bin_count_data {input.total} --tree {output.tree} \
            --tree_text {output.txt} -n {output.cc} -m {output.sc} -s {phertilizer_seed} --starts {phertilizer_restarts} --post_process
        """


rule create_all_phertilizer:
    input:
        expand(output_directory + '/data/dlp/phertilizer/phertilizer_output/cell_clusters_{patient_id}.csv', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/phertilizer/phertilizer_output/snv_clusters_{patient_id}.csv', patient_id=patient_ids),

