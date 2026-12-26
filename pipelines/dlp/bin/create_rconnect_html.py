
import os
import pandas as pd
import numpy as np
import seaborn as sns
import scgenome
import matplotlib.pyplot as plt
import panel as pn
from bokeh.resources import INLINE
import warnings

import mmdlp.dataload
import mmdlp.rconnectplot
import mmdlp.plots
import click
import shutil 

pn.extension()



def get_reassignment_tabs(reassignment_adata, snv_adata, tree, cl_adata, patient_id, figsize, pane_dpi, pfig_height, min_cn_improvement):
    tabs = pn.Tabs()

    tree_cells = [a.name for a in tree.get_terminals()]
    shared_cells = sorted(set(tree_cells).intersection(set(reassignment_adata.obs.index)))
    for c in tree_cells:
        if c not in shared_cells:
            tree.prune(c)
    
    reassignment_adata = reassignment_adata[shared_cells].copy()
    reassignment_adata.obs['phertilizer_cluster'] = reassignment_adata.obs['phertilizer_cluster'].astype(int).astype('category')
    snv_adata = snv_adata[shared_cells].copy()
    
    cell_densities = {}
    for bl, bldf in snv_adata.var.groupby('phertilizer_cluster', observed=True):
        cell_densities[int(bl)] = np.array((snv_adata[:, bldf.index].layers['alt'] > 0).mean(axis=1)).flatten()
    snv_adata.obsm['block_density'] = pd.DataFrame(cell_densities).set_index(snv_adata.obs.index)

    has_multiple_clusters = len(reassignment_adata.obs['phertilizer_cluster'].unique()) > 1

    if not has_multiple_clusters:
        # first tab: phertilizer cluster order
        tree1 = mmdlp.rconnectplot.rebalance_tree(tree, reassignment_adata, 'phertilizer_cluster')
        fig = plt.figure(figsize=figsize, dpi=pane_dpi)
        g = scgenome.pl.plot_tcn_heatmap_fig(
            reassignment_adata, tree=tree1, fig=fig, layer_name='state', 
            annotation_fields=['phertilizer_cluster', 'sbmclone_cluster_id', 'aliquot_id'], var_annotation_fields=['include_snv'])
        plt.suptitle(f'{patient_id} (no cells reassigned; {len(shared_cells)} cells total)',)
        pfig = pn.pane.Matplotlib(g['fig'], dpi=pane_dpi, tight=True)
        pfig.height = pfig_height
        tabs.append(('total', pfig))
        plt.close()


        reassignment_adata = mmdlp.plots.add_allele_state_layer(reassignment_adata)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fig = plt.figure(figsize=figsize, dpi=pane_dpi)
            g = scgenome.pl.plot_heatmap_fig(
                reassignment_adata[:, reassignment_adata.var['has_allele_cn']], tree=tree1, fig=fig, layer_name='allele_state', 
                annotation_fields=['phertilizer_cluster', 'sbmclone_cluster_id', 'aliquot_id'],
                cmap=mmdlp.plots.allele_state_cmap,
                var_annotation_fields=['include_snv'],
            )
        plt.suptitle(f'{patient_id} (no cells reassigned; {len(shared_cells)} cells total)',)
        pfig = pn.pane.Matplotlib(g['fig'], dpi=pane_dpi, tight=True)
        pfig.height = pfig_height
        tabs.append(('allele', pfig))
        plt.close()
    
    else:
        num_reassigned = (reassignment_adata.obs[['phertilizer_cluster', 'reassigned']].astype(int).diff(axis=1).iloc[:, 1] != 0).sum() 
        label_sets = [f'reassigned_iter{i}' for i in range(1, 50) if f'reassigned_iter{i}' in reassignment_adata.obs.columns]
        if len(label_sets) == 0:
            label_sets = ['reassigned']
        
        reassignment_adata.obs['snv_ideal_cluster'] = reassignment_adata.obs['snv_ideal_cluster'].astype(int).astype('category')
        reassignment_adata.obs['cna_ideal_cluster'] = reassignment_adata.obs['cna_ideal_cluster'].astype(int).astype('category')
        reassignment_adata.obs['reassigned'] = reassignment_adata.obs['reassigned'].astype(int).astype('category')

        # reassigned cluster order
        tree2 = mmdlp.rconnectplot.rebalance_tree(tree, reassignment_adata, 'reassigned')
    
        fig = plt.figure(figsize=figsize, dpi=pane_dpi)
        g = scgenome.pl.plot_tcn_heatmap_fig(
            reassignment_adata, tree=tree2, fig=fig, layer_name='state', 
            annotation_fields=['phertilizer_cluster', 'reassigned', 'sbmclone_cluster_id', 'aliquot_id'],
            var_annotation_fields=['include_snv'])
        plt.suptitle(f'{patient_id} ({num_reassigned}/{len(shared_cells)} cells reassigned)',)
        pfig = pn.pane.Matplotlib(g['fig'], dpi=pane_dpi, tight=True)
        pfig.height = pfig_height
        tabs.append(('total', pfig))
        plt.close()

        
        reassignment_adata = mmdlp.plots.add_allele_state_layer(reassignment_adata)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fig = plt.figure(figsize=figsize, dpi=pane_dpi)
            g = scgenome.pl.plot_heatmap_fig(
                reassignment_adata[:, reassignment_adata.var['has_allele_cn']], tree=tree2, fig=fig, layer_name='allele_state', 
                annotation_fields=['phertilizer_cluster', 'reassigned', 'sbmclone_cluster_id', 'aliquot_id'],
                cmap=mmdlp.plots.allele_state_cmap,
                var_annotation_fields=['include_snv']
            )
        plt.suptitle(f'{patient_id} ({num_reassigned}/{len(shared_cells)} cells reassigned)',)
        pfig = pn.pane.Matplotlib(g['fig'], dpi=pane_dpi, tight=True)
        pfig.height = pfig_height
        tabs.append(('allele', pfig))
        plt.close()
        
        recurrent_fig = plt.figure(figsize=figsize, dpi=pane_dpi)
        g = scgenome.pl.plot_tcn_heatmap_fig(
            reassignment_adata, tree=tree2, fig=recurrent_fig, layer_name='state', 
            annotation_fields=['phertilizer_cluster'] + label_sets,
            var_annotation_fields=['include_snv'])
    
        plt.suptitle(f'{patient_id} ({num_reassigned}/{len(shared_cells)} cells reassigned)',)
        pfig = pn.pane.Matplotlib(recurrent_fig, dpi=pane_dpi, tight=True)
        pfig.height = pfig_height
        tabs.append(('iterations', pfig))
        plt.close()    

        # reassignment QC plots
        block_means = mmdlp.rconnectplot.get_block_means(snv_adata, obs_field='phertilizer_cluster', var_field='phertilizer_cluster')
        #cl_adata = scgenome.tl.aggregate_clusters(reassignment_adata, agg_layers={'copy':'mean', 'state':'median'}, cluster_col='phertilizer_cluster')
        #cl_adata = cl_adata[block_means.index.astype('str')].copy()

        
        pseudobulk_fig = mmdlp.rconnectplot.plot_cluster_pseudobulks(cl_adata, block_means)
        pfig = pn.pane.Matplotlib(pseudobulk_fig, dpi=pane_dpi, tight=True)
        pfig.height = int((2/3) * pfig_height)
        tabs.append(('pseudobulk', pfig))
        plt.close()

        variance_fig = mmdlp.rconnectplot.plot_cn_cluster_variance(reassignment_adata, cl_adata, initial_cluster_field='phertilizer_cluster', final_cluster_field='reassigned', pane_dpi=pane_dpi)
        pfig = pn.pane.Matplotlib(variance_fig, dpi=pane_dpi, tight=True)
        pfig.height = pfig_height
        tabs.append(('variance', pfig))
        plt.close()        
        
        candidate_reassignment_fig = mmdlp.rconnectplot.plot_candidate_move_distances(reassignment_adata, block_means, patient_id + ' candidate reassignment distances', min_cn_improvement=min_cn_improvement)
        pfig = pn.pane.Matplotlib(candidate_reassignment_fig, dpi=pane_dpi, tight=True)
        pfig.height = pfig_height
        tabs.append(('distances', pfig))
        plt.close()
        
        reassignment_matrix_fig = mmdlp.rconnectplot.plot_reassignment_matrix(reassignment_adata, f'reassignments for patient {patient_id}')
        pfig = pn.pane.Matplotlib(reassignment_matrix_fig, dpi=pane_dpi, tight=True)
        pfig.height = pfig_height
        tabs.append(('moves', pfig))
        plt.close()    
    return tabs



def get_comparison_tabs(patient_data, patient_id, temp_fig_dir, include_sbmclone_tree=True,
                        pfig_height=300, pane_dpi=150):
    sbmclone_tree = patient_data.get('sbmclone_tree', None)
    snv_adata = patient_data['snv_adata']
    phertilizer_tree =  patient_data['phertilizer_tree']
    phertilizer_mmsig = patient_data['phertilizer_mmsig']
    sbmclone_mmsig = patient_data['sbmclone_mmsig'] 
    
    # generate plots that will be stored as images and recombined later
    # these use sns.clustermap which generates its own figure
    blocks_fig = mmdlp.rconnectplot.plot_blocks(snv_adata.layers['alt'], 
                             snv_adata.obs['phertilizer_cluster'].astype(int).values, 
                             snv_adata.var['phertilizer_cluster'].astype(int).values,
                            title='Phertilizer')
    blocks_fig.tight_layout()
    blocks_fig.savefig(temp_fig_dir + f'/{patient_id}_phertilizer_blocks.png', dpi = 300)
    plt.close()
    blocks_fig = mmdlp.rconnectplot.plot_blocks(snv_adata.layers['alt'], 
                             snv_adata.obs['sbmclone_cluster_id'].astype(int).values, 
                             snv_adata.var['sbmclone_cluster_id'].astype(int).values,
                            title='SBMClone')
    blocks_fig.tight_layout()
    blocks_fig.savefig(temp_fig_dir + f'/{patient_id}_sbmclone_blocks.png', dpi = 300)
    plt.close()

    # these use plotly so can't be easily arranged in a matplotlib figure
    _, cell_sankey = mmdlp.rconnectplot.get_sankey_fig(snv_adata.obs, 'sbmclone_cluster_id', 'phertilizer_cluster', 'SBMClone_', 'Phertilizer_')
    _, snv_sankey = mmdlp.rconnectplot.get_sankey_fig(snv_adata.var.copy(),  'sbmclone_cluster_id', 'phertilizer_cluster', 'SBMClone_', 'Phertilizer_')
    
    snv_blocks = snv_adata.var.copy()
    snv_blocks['chrom'] = snv_blocks['chromosome']
    snv_blocks['coord'] = snv_blocks['position']

    tabs = pn.Tabs()

    fig = mmdlp.rconnectplot.plot_block_trees(snv_adata, sbmclone_tree, phertilizer_tree, cell_sankey, snv_sankey, patient_id, include_sbmclone_tree=include_sbmclone_tree)
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    tabs.append(('trees+blocks', pfig))
    plt.close()

    fig = mmdlp.rconnectplot.plot_blocks_comparison(temp_fig_dir, cell_sankey, 'Cell cluster correspondence', patient_id)
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    tabs.append(('blocks', pfig))
    plt.close()

    bootstrap_sbmclone = patient_data['sbmclone_mmsig_bootstrap'] if 'sbmclone_mmsig_bootstrap' in patient_data.keys() else None
    bootstrap_phertilizer = patient_data['phertilizer_mmsig_bootstrap'] if 'phertilizer_mmsig_bootstrap' in patient_data.keys() else None

    fig = plt.figure(figsize=(12,6), dpi = 150)
    plt.subplot(1, 2, 1)
    mmdlp.rconnectplot.plot_signatures(sbmclone_mmsig, plt.gca(), errordf=bootstrap_sbmclone)
    sns.move_legend(plt.gca(), loc='lower left', bbox_to_anchor=(1.1, 0.25), frameon=False)
    plt.title("SBMClone")
    plt.subplot(1, 2, 2)
    mmdlp.rconnectplot.plot_signatures(phertilizer_mmsig, plt.gca(), errordf=bootstrap_phertilizer)
    plt.gca().get_legend().remove()
    plt.title("Phertilizer")
    plt.tight_layout()
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    tabs.append(('signatures', pfig))
    plt.close()   

    fig = mmdlp.rconnectplot.plot_snvs_spectra(snv_blocks, 'sbmclone_cluster_id', 'SBMClone', pane_dpi=pane_dpi)
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    tabs.append(('S spectra', pfig))
    plt.close()
    
    fig = mmdlp.rconnectplot.plot_snvs_spectra(snv_blocks, 'phertilizer_cluster', 'Phertilizer', pane_dpi=pane_dpi)
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    tabs.append(('P spectra', pfig))
    plt.close()
    
    fig = mmdlp.rconnectplot.plot_snvs_genome(snv_blocks, 'sbmclone_cluster_id', 'SBMClone', pane_dpi=pane_dpi)
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    tabs.append(('S genome', pfig))
    plt.close()
    
    fig = mmdlp.rconnectplot.plot_snvs_genome(snv_blocks, 'phertilizer_cluster', 'Phertilizer', pane_dpi=pane_dpi)
    pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
    pfig.height = pfig_height
    tabs.append(('P genome', pfig))
    plt.close()


    
    return tabs


@click.command()
@click.option('--project_dir', type=str, required=True, help='Path to mmdlp_data directory')
@click.option('--repo_dir', type=str, required=True, help='Path to mmdlp directory')
@click.option('--patient_ids', type=str, required=True, help='Comma-separated list of patient IDs to include')
@click.option('--outfile', type=str, required=True, help='Output filename')
@click.option('--pane_dpi', type=int, default=300, help='DPI for panel figures')
@click.option('--pfig_height', type=int, default=600, help='Height for panel figures')
@click.option('--figsize', type=(int, int), default=(8,6), help='Figure size for matplotlib figures')
@click.option('--dpi', type=int, default=250, help='DPI for matplotlib figures')
@click.option('--min_cn_improvement', type=float, default=0.5, help='Minimum CN improvement to consider a reassignment valid')
def main(project_dir, repo_dir, pane_dpi, pfig_height, figsize, dpi, min_cn_improvement, outfile, patient_ids):
    patient_ids = patient_ids.split(',')

    all_data = {}

    header = '''
    * signatures: bars are annotated with '*' if the bootstrap lower bound (0.025CI) is >0.
    * SVs: black=shared by all clones, green=shared by a subset of clones, magenta=clone-specific
    '''

    column = pn.Column(scroll=True)
    md = pn.pane.Markdown(header, width = 800)
    column.append(md)

    os.makedirs('temp_plots', exist_ok=True)

    for patient_id in sorted(patient_ids):
        patient_data = mmdlp.dataload.load_patient_data(project_dir, repo_dir, patient_id)

        comparison_tabs = get_comparison_tabs(patient_data, patient_id, 'temp_plots', include_sbmclone_tree=False,
                                              pfig_height=pfig_height, pane_dpi=pane_dpi)

        ### panels showing reassignment
        reassignment_tabs = get_reassignment_tabs(reassignment_adata=patient_data['adata'], 
                                                snv_adata=patient_data['snv_adata'], 
                                                tree=patient_data['nj_tree'], 
                                                cl_adata=patient_data['cl_adata'],
                                                patient_id=patient_id, 
                                                figsize=figsize, pfig_height=pfig_height, pane_dpi= pane_dpi,
                                                min_cn_improvement=min_cn_improvement)
        
        #######

        if 'sv_df' in patient_data.keys():
            sv_fig = mmdlp.rconnectplot.plot_sv_pseudobulks(patient_data['cl_adata'], patient_data['sv_df'], patient_id, pane_dpi=pane_dpi)
            pfig = pn.pane.Matplotlib(sv_fig, dpi=pane_dpi, tight=True)
            pfig.height = pfig_height
            comparison_tabs.append(('SVs', pfig))
            plt.close()


        all_data[patient_id] = patient_data
            
        column.append(pn.Card(
            reassignment_tabs + comparison_tabs,
            title=f'{patient_id}  ({patient_data["snv_adata"].shape[0]} cells, {patient_data["snv_adata"].var["include_snv"].sum()} SNVs)',
            styles={'background': 'WhiteSmoke'}))

    shutil.rmtree('temp_plots')
    column.save(outfile, resources=INLINE)

if __name__ == "__main__":
    main()