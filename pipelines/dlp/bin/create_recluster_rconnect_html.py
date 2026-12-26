
import os
import numpy as np
import scgenome
import matplotlib.pyplot as plt
import panel as pn
from bokeh.resources import INLINE
import warnings

import mmdlp.dataload
import mmdlp.rconnectplot
import mmdlp.sigtreeplot
import mmdlp.plots

import PIL
import click
import shutil 

pn.extension()

@click.command()
@click.option('--project_dir', type=str, required=True, help='Path to mmdlp_data directory')
@click.option('--repo_dir', type=str, required=True, help='Path to mmdlp directory')
@click.option('--patient_ids', type=str, required=True, help='Comma-separated list of patient IDs to include')
@click.option('--reclustering_method', type=str, required=True, help='Method used for reclustering (iterative or pyro)')
@click.option('--outfile', type=str, required=True, help='Output filename')
@click.option('--pane_dpi', type=int, default=300, help='DPI for panel figures')
@click.option('--pfig_height', type=int, default=600, help='Height for panel figures')
@click.option('--figsize', type=(int, int), default=(8,6), help='Figure size for matplotlib figures')
@click.option('--dpi', type=int, default=250, help='DPI for matplotlib figures')
def main(project_dir, repo_dir, patient_ids, reclustering_method, outfile, pane_dpi, pfig_height, figsize, dpi):
    patient_ids = patient_ids.split(',')

    header = f'''
        Summary of {reclustering_method}-based reclustering of SNVs on tree branches.

        NOTE: For "orig" results in "signatures" tab, block indices are as in the original results which *do not* match archetypes.
        For "reclustered" results in all tabs (including "signatures"), block indices are consistently labeled and match archetypes, 
        including comparisons bewtween clusterings in Sankey and VAF plots.
    '''

    column = pn.Column(scroll=True)
    md = pn.pane.Markdown(header, width = 800)
    column.append(md)

    pfig_height=pfig_height
    pane_dpi=dpi
    figsize=figsize

    if reclustering_method == 'pyro':
        recluster_col = 'pyro_archetype'
    elif reclustering_method == 'iterative':
        recluster_col = 'iterative_cluster'
    else:
        raise ValueError(f'Unrecognized method: {reclustering_method} (expected "iterative" or "pyro")')


    for patient_id in sorted(patient_ids):
        patient_data = mmdlp.dataload.load_patient_data(project_dir, repo_dir, patient_id)
        tabs = pn.Tabs()
        
        reassignment_adata = patient_data['adata']
        tree = patient_data['nj_tree']

        tree_cells = [a.name for a in tree.get_terminals()]
        shared_cells = sorted(set(tree_cells).intersection(set(reassignment_adata.obs.index)))
        for c in tree_cells:
            if c not in shared_cells:
                tree.prune(c)

        reassignment_adata = reassignment_adata[shared_cells].copy()
        reassignment_adata.obs['phertilizer_cluster'] = reassignment_adata.obs['phertilizer_cluster'].astype(int).astype('category')
        
        
        has_multiple_clusters = len(reassignment_adata.obs['phertilizer_cluster'].unique()) > 1

        reassignment_adata = mmdlp.plots.add_allele_state_layer(reassignment_adata)

        if has_multiple_clusters:   
            annotation_fields = ['phertilizer_cluster', 'reassigned', 'sbmclone_cluster_id', 'aliquot_id']
            plot_tree = mmdlp.rconnectplot.rebalance_tree(tree, reassignment_adata, 'reassigned')
            num_reassigned = (reassignment_adata.obs[['phertilizer_cluster', 'reassigned']].astype(int).diff(axis=1).iloc[:, 1] != 0).sum() 
        else:
            annotation_fields = ['phertilizer_cluster', 'sbmclone_cluster_id', 'aliquot_id']
            plot_tree = mmdlp.rconnectplot.rebalance_tree(tree, reassignment_adata, 'phertilizer_cluster')
            num_reassigned = 0

        fig = plt.figure(figsize=figsize, dpi=pane_dpi)
        g = scgenome.pl.plot_tcn_heatmap_fig(
            reassignment_adata, tree=plot_tree, fig=fig, layer_name='state', 
            annotation_fields=annotation_fields, var_annotation_fields=['include_snv'])
        plt.suptitle(f'{patient_id} ({num_reassigned}/{len(shared_cells)} cells reassigned)',)
        pfig = pn.pane.Matplotlib(g['fig'], dpi=pane_dpi, tight=True)
        pfig.height = pfig_height
        tabs.append(('total', pfig))
        plt.close()

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fig = plt.figure(figsize=figsize, dpi=pane_dpi)
            g = scgenome.pl.plot_heatmap_fig(
                reassignment_adata[:, reassignment_adata.var['has_allele_cn']], tree=plot_tree, fig=fig, layer_name='allele_state', 
                annotation_fields=annotation_fields,
                cmap=mmdlp.plots.allele_state_cmap,
                var_annotation_fields=['include_snv'],
            )
        plt.suptitle(f'{patient_id} ({num_reassigned}/{len(shared_cells)} cells reassigned)',)
        pfig = pn.pane.Matplotlib(g['fig'], dpi=pane_dpi, tight=True)
        pfig.height = pfig_height
        tabs.append(('allele', pfig))
        plt.close()
        
        # plot signature comparison
        fig, axs = plt.subplots(2, 2, figsize=(8, 6))
        mmdlp.rconnectplot.plot_signatures(patient_data['sbmclone_mmsig'], ax=axs[0][0], errordf=patient_data['sbmclone_mmsig_bootstrap'])
        axs[0][0].set_title("orig sbmclone")
        mmdlp.rconnectplot.plot_signatures(patient_data['phertilizer_mmsig'], ax=axs[0][1], errordf=patient_data['phertilizer_mmsig_bootstrap'])
        axs[0][1].set_title("orig phertilizer")
        
        
        mmdlp.rconnectplot.plot_signatures(patient_data[f'{reclustering_method}_reclustered_sbmclone_mmsig'], ax=axs[1][0], errordf=patient_data[f'{reclustering_method}_reclustered_sbmclone_mmsig_bootstrap'])
        axs[1][0].set_title("reclustered sbmclone")
        mmdlp.rconnectplot.plot_signatures(patient_data[f'{reclustering_method}_reclustered_reassigned_mmsig'], ax=axs[1][1], errordf=patient_data[f'{reclustering_method}_reclustered_reassigned_mmsig_bootstrap'])
        axs[1][1].set_title("reclustered phertilizer")
        
        axs[0][0].get_legend().remove()
        axs[0][1].get_legend().remove()
        axs[1][0].get_legend().remove()
        axs[1][1].get_legend().remove()
        
        plt.suptitle(patient_id)
        plt.tight_layout()
        pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
        pfig.height = pfig_height
        tabs.append(('signatures', pfig))
        plt.close()

        max_clusters = 1
        min_clusters = np.inf
        for abbv, method, cluster_col in [('P', 'phertilizer', 'reassigned'), ('S', 'sbmclone', 'sbmclone_cluster_id')]:
            n_clusters = len(patient_data[f'{reclustering_method}_reclustered_{cluster_col.split("_")[0]}_mmsig']['sample'].unique())
            min_clusters = min(min_clusters, n_clusters)
            max_clusters = max(max_clusters, n_clusters)
            
            snv_blocks = patient_data[f'{reclustering_method}_reclustered_{cluster_col.split("_")[0]}_pseudobulk'].var.copy()
            snv_blocks['chrom'] = snv_blocks['chromosome']
            snv_blocks['coord'] = snv_blocks['position']
                    
            # compare VAFs
            fig = plt.figure(figsize=(6,6))
            plt.axis('off')
            plt.imshow(PIL.Image.open(project_dir + f'/data/dlp/recluster_snvs/{reclustering_method}/plots/plots_{patient_id}_{cluster_col}__vaf_heatmap.png'), aspect='auto')
            pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
            pfig.height = pfig_height
            tabs.append((f'{abbv} VAFs', pfig))
            plt.close()
            
            fig = plt.figure(figsize=figsize, dpi=pane_dpi)
            tree, clone_sizes, sig_matrix = mmdlp.sigtreeplot.preprocess_tree_data(patient_data, method=method, reclustering_method=reclustering_method)
            ax = mmdlp.sigtreeplot.plot_clone_tree(tree, clone_sizes, sig_matrix,
                                                                   hue_order=mmdlp.sigtreeplot.sig_order, palette=mmdlp.sigtreeplot.sig_color,
                                                                   ax=plt.gca(), scale_cell_fraction=0.05)
            ax.set_title(f'{patient_id} {method} tree')
            pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True, format='svg')
            pfig.height = pfig_height
            tabs.append((f'{abbv} tree', pfig))
            plt.close()


            fig = mmdlp.rconnectplot.plot_snvs_spectra(snv_blocks, recluster_col, method, pane_dpi=pane_dpi)
            pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True, format='svg')
            pfig.height = pfig_height
            tabs.append((f'{abbv} spectra', pfig))
            plt.close()
            
            fig = mmdlp.rconnectplot.plot_snvs_genome(snv_blocks, recluster_col, method, pane_dpi=pane_dpi)
            pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True, format='svg')
            pfig.height = pfig_height
            tabs.append((f'{abbv} genome', pfig))
            plt.close()
            
            fig = plt.figure(figsize=(4,3))
            plt.axis('off')
            plt.imshow(PIL.Image.open(project_dir + f'/data/dlp/recluster_snvs/{reclustering_method}/plots/plots_{patient_id}_{cluster_col}__archetypes.png'), aspect='auto')
            pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
            pfig.height = pfig_height
            tabs.append((f'{abbv} archetypes', pfig))
            plt.close()
            
            fig = plt.figure(figsize=(4,4))
            plt.axis('off')
            plt.imshow(PIL.Image.open(project_dir + f'/data/dlp/recluster_snvs/{reclustering_method}/plots/plots_{patient_id}_{cluster_col}__sankey_{reclustering_method}.png'), aspect='auto')
            pfig = pn.pane.Matplotlib(fig, dpi=pane_dpi, tight=True)
            pfig.height = pfig_height
            tabs.append((f'{abbv} sankey', pfig))
            plt.close()
        
        column.append(pn.Card(tabs,
            title=f'{patient_id}  ({patient_data["snv_adata"].shape[0]} cells, {patient_data["snv_adata"].var["include_snv"].sum()} SNVs, {min_clusters}-{max_clusters} clusters)',
            styles={'background': 'WhiteSmoke'}))
    column.save(outfile, resources=INLINE)

if __name__ == "__main__":
    main()