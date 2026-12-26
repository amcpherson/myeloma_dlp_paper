
# Clone-level medicc2.
#
# Snakemake port of scripts/run_medicc_clusters.sh. Cells are aggregated into clones,
# resegmented with mspcf, and medicc2 is then run over the clone profiles using the
# corrected phertilizer tree as a fixed topology.
#
# This is distinct from the cell-level medicc2 removed in 4162b87e: the input here is one
# profile per clone rather than per cell. Outputs mirror the layout of the reference run
# in results/bespoke/medicc_clusters/ so the two can be compared directly.

medicc2_clusters_dir = output_directory + '/data/dlp/medicc2_clusters'

# Defaults reproduce the hardcoded values in scripts/run_medicc_clusters.sh so that a new
# run is comparable to the reference run. Unlike the cell-level rules, thresholds are not
# taken per-patient from annotation/dlp/.
medicc2_clusters_gamma = config.get('medicc2_clusters_gamma', 0.05)
medicc2_clusters_segment_length_threshold = config.get('medicc2_clusters_segment_length_threshold', 2000000)
medicc2_clusters_threads = config.get('medicc2_clusters_threads', 1)
medicc2_img = config.get('medicc2_img', 'amcpherson/medicc2:latest')
chromosome_regions_json = config.get(
    'chromosome_regions_json', analysis_repo + '/reference/GRCh37_telomeres_centromeres.json')


rule create_medicc2_clusters_adata:
    input:
        cna_adata=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5',
        snv_adata=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_snv_{patient_id}.h5',
    params:
        patient_sex=lambda wildcards: patient_info.set_index('isabl_patient_id').loc[wildcards.patient_id, 'sex'],
    output:
        clusters=medicc2_clusters_dir + '/clusters_{patient_id}.h5ad',
    resources:
        mem_mb=32000,
        runtime=60,
    shell:
        """
        {python_bin} {scripts_dir}/create_clusters_adata.py \
            {input.cna_adata} {input.snv_adata} {params.patient_sex} {output.clusters}
        """


rule resegment_medicc2_clusters_mspcf:
    input:
        adata=medicc2_clusters_dir + '/clusters_{patient_id}.h5ad',
        chromosome_regions=chromosome_regions_json,
    params:
        gamma=medicc2_clusters_gamma,
    output:
        rebin=medicc2_clusters_dir + '/mspcf/rebin_{patient_id}.h5ad',
        segment=medicc2_clusters_dir + '/mspcf/segment_{patient_id}.h5ad',
        segments=medicc2_clusters_dir + '/mspcf/segments_{patient_id}.csv',
    resources:
        mem_mb=32000,
        runtime=60*4,
    shell:
        """
        {python_bin} {scripts_dir}/mspcf.py \
            {input.adata} {output.rebin} {output.segment} {output.segments} \
            --chromosome_regions {input.chromosome_regions} \
            --gamma {params.gamma}
        """


rule create_medicc2_clusters_input:
    input:
        segment=medicc2_clusters_dir + '/mspcf/segment_{patient_id}.h5ad',
        phertilizer_tree=output_directory + '/data/dlp/phertilizer/phertilizer_output/tree_{patient_id}_corrected.newick',
    params:
        segment_length_threshold=medicc2_clusters_segment_length_threshold,
    output:
        medicc2_input=medicc2_clusters_dir + '/medicc2/input/{patient_id}.tsv',
        tree_diploid=medicc2_clusters_dir + '/medicc2/input/tree_{patient_id}_with_diploid.newick',
    resources:
        mem_mb=16000,
        runtime=60,
    shell:
        """
        {python_bin} {scripts_dir}/prep_medicc2_input.py \
            {input.segment} {output.medicc2_input} \
            --segment_length_threshold {params.segment_length_threshold} \
            --phertilizer_tree {input.phertilizer_tree} \
            --phertilizer_tree_diploid {output.tree_diploid}
        """


rule run_medicc2_clusters:
    input:
        medicc2_input=medicc2_clusters_dir + '/medicc2/input/{patient_id}.tsv',
        tree_diploid=medicc2_clusters_dir + '/medicc2/input/tree_{patient_id}_with_diploid.newick',
    params:
        medicc2_output_dir=medicc2_clusters_dir + '/medicc2/output/{patient_id}',
    threads: medicc2_clusters_threads
    resources:
        mem_mb=64000,
        runtime=60*24*3,
    output:
        medicc2_tree=medicc2_clusters_dir + '/medicc2/output/{patient_id}/{patient_id}_final_tree.new',
        medicc2_cn=medicc2_clusters_dir + '/medicc2/output/{patient_id}/{patient_id}_final_cn_profiles.tsv',
        medicc2_events=medicc2_clusters_dir + '/medicc2/output/{patient_id}/{patient_id}_copynumber_events_df.tsv',
    shell:
        """
        mkdir -p {params.medicc2_output_dir}

        if command -v docker &> /dev/null; then
            echo "Docker is available. Using Docker..."
            CMD="docker run --platform linux/x86_64 --rm -v {analysis_repo}:{analysis_repo} -v {output_directory}:{output_directory} {medicc2_img}"
        elif command -v singularity &> /dev/null; then
            echo "Docker is not available. Falling back to Singularity..."
            CMD="singularity run --bind {analysis_repo}:{analysis_repo} --bind {output_directory}:{output_directory} docker://{medicc2_img}"
        else
            echo "Neither Docker nor Singularity is installed, not using containers..."
            CMD=""
        fi

        ${{CMD}} medicc2 \
            -j {threads} \
            --input-type t \
            --input-allele-columns cn_a,cn_b \
            --tree {input.tree_diploid} \
            --verbose \
            --plot none \
            --events \
            --wgd-x2 \
            {input.medicc2_input} \
            {params.medicc2_output_dir}
        """


rule create_all_medicc2_clusters:
    input:
        expand(medicc2_clusters_dir + '/clusters_{patient_id}.h5ad', patient_id=patient_ids),
        expand(medicc2_clusters_dir + '/mspcf/segment_{patient_id}.h5ad', patient_id=patient_ids),
        expand(medicc2_clusters_dir + '/medicc2/input/{patient_id}.tsv', patient_id=patient_ids),
        expand(medicc2_clusters_dir + '/medicc2/output/{patient_id}/{patient_id}_final_tree.new', patient_id=patient_ids),
