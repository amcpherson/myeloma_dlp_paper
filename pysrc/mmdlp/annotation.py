
import scgenome
from scgenome.tools.ranges import dataframe_to_pyranges, pyranges_to_dataframe


def add_rt_from_bigwig(adata, bigwig_filename, column_name, chr_prefix="chr"):
    bins = dataframe_to_pyranges(adata.var)
    rt = scgenome.tl.mean_from_bigwig(bins, bigwig_filename, column_name, chr_prefix=chr_prefix)
    rt = pyranges_to_dataframe(rt)

    def create_bin_name(data):
        bin_name = data['chr'].astype(str) + ':' + data['start'].astype(str) + '-' + data['end'].astype(str)
        return bin_name

    rt['bin'] = create_bin_name(rt)
    adata.var = adata.var.merge(rt.set_index('bin')[[column_name]], left_index=True, right_index=True, how='left')

    return adata


def add_germline_states(adata, patient_sex):
    """ Fixes that should be upstream
    """

    if patient_sex == 'MALE':
        adata.var['germline_A'] = 1
        adata.var['germline_B'] = 1
        adata.var.loc[adata.var['chr'].isin(['X', 'Y']), 'germline_B'] = 0

    else:
        adata.var['germline_A'] = 1
        adata.var['germline_B'] = 1
        adata.var.loc[adata.var['chr'].isin(['Y']), ['germline_A', 'germline_B']] = 0

    adata.var['germline_state'] = adata.var['germline_A'] + adata.var['germline_B']

    return adata

