import tqdm
import scgenome


hyperdiploid_chromosomes = ['3', '5', '7', '9', '11', '15', '19', '21']


def classify_hyperdiploid(adata, allele_specific=False, fraction_chromosome=0.8, max_ploidy=None):
    """ Classify cells as hyperdiploid.

    A chromosome counts as gained when more than ``fraction_chromosome`` of its bins are
    at CN 3 or above, which assumes a diploid baseline. In a cell whose whole genome is at
    CN 4 or more, every chromosome would pass. With ``max_ploidy`` set, cells whose
    ``adata.obs['ploidy']`` is at least that value are not classified: they get no gains
    and are not hyperdiploid. The DLP pipeline uses 3.5. That leaves out cells with
    most of the genome at CN 4 or more, and keeps cells near ploidy 3.4 whose
    hyperdiploid chromosomes sit at 4 and the rest at 2 or 3.
    """

    adata.obs['n_hyperdiploid_gains'] = 0
    adata.obs['is_hyperdiploid'] = 0
    adata.obs['hyperdiploid_gained_chromosomes'] = ''

    for cell_id in tqdm.tqdm(adata.obs.index):
        if max_ploidy is not None and adata.obs.loc[cell_id, 'ploidy'] >= max_ploidy:
            adata.obs.loc[cell_id, 'is_hyperdiploid'] = False
            continue

        if allele_specific:
            cell_data = scgenome.tl.get_obs_data(adata[:, ~adata.var['is_blacklist']], cell_id, layer_names=['A', 'B'])
            cell_data = cell_data.dropna(subset=['A', 'B'])

            # Remove chr prefix if necessary
            cell_data['chr'] = cell_data['chr'].astype(str).str.replace('chr', '')

            cell_data['a_gained'] = False
            cell_data.loc[(cell_data['A'] >= 2) & (cell_data['B'] == 1), 'a_gained'] = True

            cell_data['b_gained'] = False
            cell_data.loc[(cell_data['A'] == 1) & (cell_data['B'] >= 2), 'b_gained'] = True

            gains = cell_data.groupby(['chr'])[['a_gained', 'b_gained']].mean().loc[hyperdiploid_chromosomes]

        else:
            cell_data = scgenome.tl.get_obs_data(adata[:, ~adata.var['is_blacklist']], cell_id, layer_names=['state'])
            cell_data = cell_data.dropna(subset=['state'])

            # Remove chr prefix if necessary
            cell_data['chr'] = cell_data['chr'].astype(str).str.replace('chr', '')

            cell_data['gained'] = False
            cell_data.loc[cell_data['state'] >= 3, 'gained'] = True

            gains = cell_data.groupby(['chr'])[['gained']].mean().loc[hyperdiploid_chromosomes]

        hyperdiploid_gains = gains[(gains > fraction_chromosome).any(axis=1)].index
        n_hyperdiploid_gains = hyperdiploid_gains.size
        hyperdiploid_gained_chromosomes = ','.join(hyperdiploid_gains.astype(str))

        adata.obs.loc[cell_id, 'n_hyperdiploid_gains'] = n_hyperdiploid_gains
        adata.obs.loc[cell_id, 'is_hyperdiploid'] = n_hyperdiploid_gains >= 2
        adata.obs.loc[cell_id, 'hyperdiploid_gained_chromosomes'] = hyperdiploid_gained_chromosomes

    return adata


def classify_arm_cn_changes(adata, fraction_arm=0.8):

    adata.obs['1q_gain'] = False
    adata.obs['16q_loss'] = False
    adata.obs['13q_loss'] = False
    adata.obs['17p_loss'] = False

    for cell_id in tqdm.tqdm(adata.obs.index):
        cell_data = scgenome.tl.get_obs_data(adata, cell_id, layer_names=['A', 'B'])
        cell_data = cell_data.dropna(subset=['A', 'B'])

        cell_data['a_gained'] = False
        cell_data.loc[(cell_data['A'] >= 2) & (cell_data['B'] == 1), 'a_gained'] = True

        cell_data['b_gained'] = False
        cell_data.loc[(cell_data['A'] == 1) & (cell_data['B'] >= 2), 'b_gained'] = True

        cell_data['a_lost'] = False
        cell_data.loc[(cell_data['A'] == 0) & (cell_data['B'] <= 1), 'a_lost'] = True

        cell_data['b_lost'] = False
        cell_data.loc[(cell_data['A'] <= 1) & (cell_data['B'] == 0), 'b_lost'] = True

        cn_changes = cell_data.groupby(['chr', 'arm'], observed=True)[['a_gained', 'b_gained', 'a_lost', 'b_lost']].mean()

        cn_changes['gained'] = (cn_changes[['a_gained', 'b_gained']] > fraction_arm).any(axis=1)
        cn_changes['gained_allele'] = cn_changes[['a_gained', 'b_gained']].idxmax(axis=1)
        cn_changes.loc[~cn_changes['gained'], 'gained_allele'] = 'none'

        cn_changes['lost'] = (cn_changes[['a_lost', 'b_lost']] > fraction_arm).any(axis=1)
        cn_changes['lost_allele'] = cn_changes[['a_lost', 'b_lost']].idxmax(axis=1)
        cn_changes.loc[~cn_changes['lost'], 'lost_allele'] = 'none'

        adata.obs.loc[cell_id, '1q_gain'] = cn_changes.loc[('1', 'q'), 'gained']
        adata.obs.loc[cell_id, '16q_loss'] = cn_changes.loc[('16', 'q'), 'lost']
        adata.obs.loc[cell_id, '13q_loss'] = cn_changes.loc[('13', 'q'), 'lost']
        adata.obs.loc[cell_id, '17p_loss'] = cn_changes.loc[('17', 'p'), 'lost']

        adata.obs.loc[cell_id, '1q_gain'] = cn_changes.loc[('1', 'q'), 'gained_allele']
        adata.obs.loc[cell_id, '16q_loss'] = cn_changes.loc[('16', 'q'), 'lost_allele']
        adata.obs.loc[cell_id, '13q_loss'] = cn_changes.loc[('13', 'q'), 'lost_allele']
        adata.obs.loc[cell_id, '17p_loss'] = cn_changes.loc[('17', 'p'), 'lost_allele']

    return adata


def classify_1q_gain(adata, chromosome='1', fraction_arm=0.8, fraction_partial=0.5):
    """Class of 1q change per cell, from the fraction of 1q bins at CN 3 or above 3.

    Sets ``adata.obs['1q_gain_class']`` to amp or gain when more than ``fraction_arm`` of
    the arm is at that level, partial amp or partial gain when more than
    ``fraction_partial`` is, and none otherwise. ``chromosome`` is chromosome 1's name in
    ``adata.var['chr']``: '1' for DLP, 'chr1' for 10x.
    """
    adata.obs['1q_gain_class'] = 'none'

    for cell_id in adata.obs.index:
        cell_data = scgenome.tl.get_obs_data(adata, cell_id, layer_names=['state'])
        cell_data = cell_data.dropna(subset=['state'])

        cell_data['gain'] = False
        cell_data.loc[(cell_data['state'] == 3), 'gain'] = True

        cell_data['amp'] = False
        cell_data.loc[(cell_data['state'] > 3), 'amp'] = True

        cn_changes = cell_data.groupby(['chr', 'arm'], observed=True)[['gain', 'amp']].mean().loc[(chromosome, 'q')]

        if cn_changes['amp'] > fraction_arm:
            adata.obs.loc[cell_id, '1q_gain_class'] = 'amp'
        elif cn_changes['gain'] > fraction_arm:
            adata.obs.loc[cell_id, '1q_gain_class'] = 'gain'
        elif cn_changes['amp'] > fraction_partial:
            adata.obs.loc[cell_id, '1q_gain_class'] = 'partial amp'
        elif cn_changes['gain'] > fraction_partial:
            adata.obs.loc[cell_id, '1q_gain_class'] = 'partial gain'

    return adata
