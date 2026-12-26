import pandas as pd
import anndata as ad
import click

import scgenome
from scgenome.tools.ranges import dataframe_to_pyranges, pyranges_to_dataframe


def create_anndata(counts_filename):
    counts = pd.read_csv(counts_filename, dtype={'chromosome': str}, low_memory=False)
    counts = counts.rename(columns={'chromosome': 'chr'})

    adata = scgenome.pp.create_cn_anndata(
        counts,
        X_column='count',
        layers_columns={})

    return adata


@click.command()
@click.option('--counts_filenames', required=True, multiple=True)
@click.option('--patient_id', required=True)
@click.option('--anndata_filename', required=True)
@click.option('--fasta_filename', required=True)
def create_highres_anndata(counts_filenames, patient_id, anndata_filename, fasta_filename):

    adatas = []
    for filename in counts_filenames:
        adatas.append(create_anndata(filename))
    adata = ad.concat(adatas, axis=1)

    gc = scgenome.tl.count_gc(adata.var.reset_index(), fasta_filename, proportion=True)
    adata.var['gc'] = gc.set_index('bin')['gc']
    assert adata.var['gc'].notna().all(), "GC content calculation failed, some bins have no GC content."

    adata.obs['patient_id'] = patient_id
    adata.write(anndata_filename)
    

if __name__ == '__main__':
    create_highres_anndata()
