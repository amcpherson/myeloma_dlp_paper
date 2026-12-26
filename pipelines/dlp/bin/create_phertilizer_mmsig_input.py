import click
import pandas as pd
import wgs_analysis.snvs.mutsig
import wgs_analysis.annotation.position
from mmdlp.snvs import is_apobec_snv
import mmdlp.io

@click.command()
@click.argument('snv_clusters', type=str)
@click.argument('outfile', type=str)
@click.argument('ref_genome_fasta', type=str)
def main(
    snv_clusters,
    outfile,
    ref_genome_fasta,
):        
    phertdf = pd.read_csv(snv_clusters)

    fields = ['chromosome', 'position', 'ref', 'alt', 'cn_bin']
    cols = {k:[] for k in fields}

    for x in phertdf.mutation:
        if '-' in x:
            c = x.split('-')[0].split('_')[1]
            pos = int(x.split('-')[1].split(':')[0])
            r2a = x.split(':')[1]
        else:
            c = x.split(':')[0].split('_')[1]
            pos = int(x.split(':')[1])
            r2a = x.split(':')[2]
        
        ref, alt = r2a.split('>')
        start = pos - int(pos % 5e5) + 1 
        end = start + int(5e5) - 1
        
        cols['chromosome'].append(c)
        cols['position'].append(pos)
        cols['ref'].append(ref)
        cols['alt'].append(alt)
        cols['cn_bin'].append(f'{c}:{start}-{end}')
    for k, col in cols.items():
        phertdf[k] = col

    phertdf = phertdf.rename(columns={'chromosome':'chrom', 'position':'coord'})

    phertdf = wgs_analysis.snvs.mutsig.calculate_tri_nucleotide_context(phertdf, ref_genome_fasta)
    phertdf = wgs_analysis.annotation.position.annotate_adjacent_distance(phertdf)

    phertdf = phertdf.rename(columns={'chrom':'chromosome', 'coord':'position', 'cluster':'block_assignment'})
    phertdf['is_apobec_snv'] = phertdf.apply(lambda row: is_apobec_snv(row['ref'], row['alt'], row['tri_nucleotide_context']), axis=1)
    phertdf = phertdf.drop(columns=['mutation'])
    phertdf['snv_id'] = phertdf.chromosome + ':' + phertdf.position.astype(str) + ':' + phertdf.ref + '>' + phertdf.alt
    mmdlp.io.to_csv(phertdf, outfile, index=False)

if __name__ == '__main__':
    main()