import yaml
sbmclone_patients = yaml.safe_load(open(analysis_repo + '/annotation/dlp/sbmclone_trees.yaml'))['trees'].keys()
print(f'{len(patient_ids)} patients, {len(sbmclone_patients)} patients with SBMClone trees')

# apply manual corrections to phertilizer tree (for now, only applies to P01-066 hyperdiploid clone)
rule correct_phertilizer_tree:
    input:
        phertilizer_tree=output_directory + '/data/dlp/phertilizer/phertilizer_output/text_{patient_id}.txt',
        snv_adata=output_directory + '/data/dlp/reassigned_adatas/reassigned_snv_{patient_id}.h5',
        cna_adata=output_directory + '/data/dlp/reassigned_adatas/reassigned_cna_{patient_id}.h5',
    params:
        patient_id=lambda wildcard: wildcard.patient_id
    output:
        corrected_phertilizer_tree=output_directory + '/data/dlp/phertilizer/phertilizer_output/tree_{patient_id}_corrected.newick',
        snv_adata=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_snv_{patient_id}.h5',
        cna_adata=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5',
    shell:
        """
        {python_bin} {scripts_dir}/correct_phertilizer_tree.py \
        --input_txt {input.phertilizer_tree} \
        --output_newick {output.corrected_phertilizer_tree} \
        --snv_adata {input.snv_adata} \
        --cna_adata {input.cna_adata} \
        --output_snv_adata {output.snv_adata} \
        --output_cna_adata {output.cna_adata} \
        --patient_id {params.patient_id}
        """

rule cluster_snvs_iterative:
    input:
        reassigned_cna_adata=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5',
        reassigned_snv_adata=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_snv_{patient_id}.h5',
        phertilizer_tree=output_directory + '/data/dlp/phertilizer/phertilizer_output/tree_{patient_id}_corrected.newick',
    params:
        zero_density=snv_clustering_zero_density,
        min_nonzero_density=snv_clustering_min_nonzero_density,
        # should probably be an input but annoying because it prompts many reruns on changes
        sbmclone_trees_yaml=analysis_repo + '/annotation/dlp/sbmclone_trees.yaml',    
    output:
        clustered_snvs_pseudobulk=output_directory + '/data/dlp/recluster_snvs/iterative/pseudobulk/pseudobulk_{patient_id}-{cluster_col}.h5ad',
        output_tree=output_directory + '/data/dlp/recluster_snvs/iterative/trees/tree_{patient_id}-{cluster_col}.newick',
        mmsig_input=output_directory + '/data/dlp/recluster_snvs/iterative/mmsig/mmsig_input/{patient_id}-{cluster_col}_var.csv.gz',
        archetypes_plot=output_directory + '/data/dlp/recluster_snvs/iterative/plots/plots_{patient_id}_{cluster_col}__archetypes.png',
        sankey_iterative_plot=output_directory + '/data/dlp/recluster_snvs/iterative/plots/plots_{patient_id}_{cluster_col}__sankey_iterative.png',
        sankey_naive_plot=output_directory + '/data/dlp/recluster_snvs/iterative/plots/plots_{patient_id}_{cluster_col}__sankey_naive.png',
        vaf_heatmap_plot=output_directory + '/data/dlp/recluster_snvs/iterative/plots/plots_{patient_id}_{cluster_col}__vaf_heatmap.png',
    resources:
        mem_mb=64000,
        runtime=3*24*60
    shell:
        """
        {python_bin} {scripts_dir}/recluster_snvs_archetypes.py \
            --cna_adata {input.reassigned_cna_adata} \
            --snv_adata {input.reassigned_snv_adata} \
            --patient_id {wildcards.patient_id} \
            --tree_filename {input.phertilizer_tree} \
            --sbmclone_trees_yaml {params.sbmclone_trees_yaml} \
            --pseudobulk_anndata {output.clustered_snvs_pseudobulk} \
            --output_tree_filename {output.output_tree} \
            --mmsig_input {output.mmsig_input} \
            --plots_prefix {output_directory}/data/dlp/recluster_snvs/iterative/plots/plots_{wildcards.patient_id}_{wildcards.cluster_col}_ \
            --cluster_col {wildcards.cluster_col} \
            --zero_density {params.zero_density} \
            --min_nonzero_density {params.min_nonzero_density} \
        """


rule cluster_snvs_pyro:
    input:
        reassigned_cna_adata=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5',
        reassigned_snv_adata=output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_snv_{patient_id}.h5',
        phertilizer_tree=output_directory + '/data/dlp/phertilizer/phertilizer_output/tree_{patient_id}_corrected.newick',
    params:
        zero_density=snv_clustering_zero_density,
        min_nonzero_density=snv_clustering_min_nonzero_density,
        # should probably be an input but annoying because it prompts many reruns on changes
        sbmclone_trees_yaml=analysis_repo + '/annotation/dlp/sbmclone_trees.yaml',    
    output:
        clustered_snvs_pseudobulk=output_directory + '/data/dlp/recluster_snvs/pyro/pseudobulk/pseudobulk_{patient_id}-{cluster_col}.h5ad',
        output_tree=output_directory + '/data/dlp/recluster_snvs/pyro/trees/tree_{patient_id}-{cluster_col}.newick',
        mmsig_input=output_directory + '/data/dlp/recluster_snvs/pyro/mmsig/mmsig_input/{patient_id}-{cluster_col}_var.csv.gz',
        archetypes_plot=output_directory + '/data/dlp/recluster_snvs/pyro/plots/plots_{patient_id}_{cluster_col}__archetypes.png',
        sankey_pyro_plot=output_directory + '/data/dlp/recluster_snvs/pyro/plots/plots_{patient_id}_{cluster_col}__sankey_pyro.png',
        vaf_heatmap_plot=output_directory + '/data/dlp/recluster_snvs/pyro/plots/plots_{patient_id}_{cluster_col}__vaf_heatmap.png',
    resources:
        mem_mb=64000,
        runtime=3*24*60
    shell:
        """
        {python_bin} {scripts_dir}/recluster_snvs_pyro.py \
            --cna_adata {input.reassigned_cna_adata} \
            --snv_adata {input.reassigned_snv_adata} \
            --patient_id {wildcards.patient_id} \
            --tree_filename {input.phertilizer_tree} \
            --sbmclone_trees_yaml {params.sbmclone_trees_yaml} \
            --pseudobulk_anndata {output.clustered_snvs_pseudobulk} \
            --output_tree_filename {output.output_tree} \
            --mmsig_input {output.mmsig_input} \
            --plots_prefix {output_directory}/data/dlp/recluster_snvs/pyro/plots/plots_{wildcards.patient_id}_{wildcards.cluster_col}_ \
            --cluster_col {wildcards.cluster_col} \
        """

rule run_mmsig_clustered:
    input:
        snvs=output_directory + '/data/dlp/recluster_snvs/{method}/mmsig/mmsig_input/{patient_id}-{cluster_col}_var.csv.gz'
    params:
        include_platinum=is_platinum_exposed,
        include_mm1=is_melphalan_exposed,
    output:
        sig_robj=output_directory + '/data/dlp/recluster_snvs/{method}/mmsig/mmsig_output/{patient_id}-{cluster_col}_mmsig.Robj',
        sig_estimate_csv=output_directory + '/data/dlp/recluster_snvs/{method}/mmsig/mmsig_output/{patient_id}-{cluster_col}_mmsig_estimate.csv',
        sig_bootstrap_csv=output_directory + '/data/dlp/recluster_snvs/{method}/mmsig/mmsig_output/{patient_id}-{cluster_col}_mmsig_bootstrap.csv',
    resources:
        runtime=59,
        mem_mb=16000,
        partition='cpushort',
        slurm_partition='cpushort'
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

rule create_recluster_summary_html:
    input:
        expand(output_directory + '/data/dlp/recluster_snvs/{method}/pseudobulk/pseudobulk_{patient_id}-{cluster_col}.h5ad', patient_id=patient_ids, cluster_col=['sbmclone_cluster_id', 'reassigned'], method=['iterative', 'pyro']),
        expand(output_directory + '/data/dlp/recluster_snvs/{method}/trees/tree_{patient_id}-{cluster_col}.newick', patient_id=patient_ids, cluster_col=['sbmclone_cluster_id', 'reassigned'], method=['iterative', 'pyro']),
        expand(output_directory + '/data/dlp/recluster_snvs/{method}/mmsig/mmsig_output/{patient_id}-{cluster_col}_mmsig_bootstrap.csv', patient_id=patient_ids, cluster_col=['sbmclone_cluster_id', 'reassigned'], method=['iterative', 'pyro']),
        expand(output_directory + '/data/dlp/recluster_snvs/{method}/mmsig/mmsig_output/{patient_id}-{cluster_col}_mmsig_estimate.csv', patient_id=patient_ids, cluster_col=['sbmclone_cluster_id', 'reassigned'], method=['iterative', 'pyro']),
        expand(output_directory + '/data/dlp/recluster_snvs/{method}/plots/plots_{patient_id}_{cluster_col}__archetypes.png', patient_id=patient_ids, cluster_col=['sbmclone_cluster_id', 'reassigned'], method=['iterative', 'pyro']),
        expand(output_directory + '/data/dlp/recluster_snvs/{method}/plots/plots_{patient_id}_{cluster_col}__sankey_{method}.png', patient_id=patient_ids, cluster_col=['sbmclone_cluster_id', 'reassigned'], method=['iterative', 'pyro']),
        expand(output_directory + '/data/dlp/recluster_snvs/{method}/plots/plots_{patient_id}_{cluster_col}__vaf_heatmap.png', patient_id=patient_ids, cluster_col=['sbmclone_cluster_id', 'reassigned'], method=['iterative', 'pyro']),
        expand(output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_snv_{patient_id}.h5', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/reassigned_adatas/corrected_reassigned_cna_{patient_id}.h5', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/mmsig/mmsig_output/{method}_mmsig_{patient_id}_mmsig.Robj', method=['sbmclone', 'phertilizer'], patient_id=patient_ids),
        expand(output_directory + '/data/dlp/nj_tree/nj_tree_{patient_id}.new', patient_id=patient_ids),
        expand(output_directory + '/data/dlp/phertilizer/phertilizer_output/text_{patient_id}.txt', patient_id=patient_ids),
    params:
        patients=','.join(patient_ids)
    output:
        output_directory + '/data/dlp/summary/recluster_snvs_{method}_summary.html'
    resources:
        runtime=59,
        mem_mb=64000,
        partition='cpushort'
    shell:
        """
        {python_bin} {scripts_dir}/create_recluster_rconnect_html.py \
            --repo_dir {analysis_repo} \
            --project_dir {output_directory} \
            --outfile {output} \
            --patient_ids {params.patients} \
            --reclustering_method {wildcards.method}
        """

rule run_all_cluster_snvs:
    input:
        output_directory + '/data/dlp/summary/recluster_snvs_iterative_summary.html',
        output_directory + '/data/dlp/summary/recluster_snvs_pyro_summary.html',