"""Lazy per patient data access.

Replaces the eager dict that load_patient_data returned. Artifacts load on first attribute
access, so a caller that wants one anndata pays for one anndata, and retiring an artifact
breaks only the analyses that actually use it rather than every caller.

Supports item access as well as attributes, so existing patient_data['adata'] call sites
keep working unchanged.
"""

import io
import os
from functools import lru_cache

import anndata as ad
import pandas as pd
import yaml
import Bio.Phylo


import mmdlp.annotation
import mmdlp.clones
import mmdlp.dataload
import mmdlp.paths


# Methods and clusterings the reclustering rules run, for the legacy key names
RECLUSTERING_METHODS = ['iterative', 'pyro']
RECLUSTERING_CLUSTERS = ['reassigned', 'sbmclone']
RECLUSTERING_ARTIFACTS = ['pseudobulk', 'tree', 'mmsig', 'mmsig_bootstrap']


class Unavailable(KeyError):
    """ A known artifact that does not exist for this patient.

    A KeyError so that item access and get() behave like the dict this replaces, while
    attribute access still raises something explicit rather than returning None.
    """


# Artifacts no longer produced by any rule, with what to use instead
RETIRED = {
    'rebin_adata': (
        'mspcf was removed in 2080b541. Clone level resegmentation now lives in '
        'medicc_clusters.smk as medicc2_clusters/mspcf/rebin_{patient_id}.h5ad.'),
    'medicc2_tree': (
        'cell level medicc2 was removed in 4162b87e. Use nj_tree, which the rconnect '
        'QC panels now read, or the clone level trees under medicc2_clusters/.'),
}


@lru_cache(maxsize=None)
def _patient_info(repo_dir):
    return pd.read_csv(
        os.path.join(repo_dir, 'metadata/tables/patient_info.csv')).set_index('isabl_patient_id')


@lru_cache(maxsize=None)
def _yaml_annotation(repo_dir, name):
    with open(os.path.join(repo_dir, 'annotation/dlp', name)) as f:
        return yaml.safe_load(f)


def _cached_property(loader):
    """ A property that loads once and remembers, keyed on the attribute name.

    functools.cached_property would do, but this keeps the cache in one dict so that
    __getitem__ and loaded() can see what has been materialised.
    """
    name = loader.__name__

    def getter(self):
        if name not in self._loaded:
            self._loaded[name] = loader(self)
        return self._loaded[name]

    return property(getter, doc=loader.__doc__)


class PatientData:
    """ Per patient artifacts, loaded on demand.

        patient_data = PatientData('49517')
        patient_data.adata            # reads one anndata
        patient_data['adata']         # same thing, for existing call sites
    """

    def __init__(self, patient_id, repo_dir=None, paths=None):
        if repo_dir is None:
            repo_dir = os.path.join(os.path.dirname(__file__), '../..')

        self.patient_id = patient_id
        self.repo_dir = os.path.abspath(repo_dir)
        self.paths = paths if paths is not None else mmdlp.paths.Paths()

        self._loaded = {}
        self._reclustered = {}

    def __repr__(self):
        return f'PatientData({self.patient_id!r}, loaded={sorted(self._loaded)})'

    def loaded(self):
        """ Names of the artifacts materialised so far, reclustered ones included. """
        names = list(self._loaded)
        for (method, cluster_col), reclustered in self._reclustered.items():
            cluster = 'reassigned' if cluster_col == 'reassigned' else 'sbmclone'
            names += [f'{method}_reclustered_{cluster}_{a}' for a in reclustered._loaded]
        return sorted(names)

    # --- dict compatibility -----------------------------------------------------------

    @classmethod
    def artifact_names(cls):
        """ Every artifact name item access accepts, without loading anything. """
        properties = sorted(
            name for name, value in vars(cls).items() if isinstance(value, property))

        legacy = [
            f'{method}_reclustered_{cluster}_{artifact}'
            for method in RECLUSTERING_METHODS
            for cluster in RECLUSTERING_CLUSTERS
            for artifact in RECLUSTERING_ARTIFACTS]

        return properties + sorted(legacy)

    def keys(self):
        """ Artifact names plus this patient's metadata fields.

        What is available, not what has been loaded; see loaded() for that. Retired names
        are excluded, so `name in patient_data.keys()` is False for them.
        """
        return [k for k in self.artifact_names() if k not in RETIRED] + list(self.info.index)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __getitem__(self, key):
        if key in RETIRED:
            raise KeyError(f'{key} is retired. {RETIRED[key]}')

        # Resolve known names through the property so that a failure inside a loader
        # propagates as itself, rather than being flattened into KeyError(key)
        if key in self.artifact_names():
            return getattr(self, key)

        info = self.info
        if key in info:
            return info[key]

        raise KeyError(key)

    def __contains__(self, key):
        return key in self.keys()

    # --- patient metadata -------------------------------------------------------------

    @_cached_property
    def info(self):
        """ This patient's row of metadata/tables/patient_info.csv. """
        return _patient_info(self.repo_dir).loc[self.patient_id]

    @property
    def sex(self):
        return self.info['sex']

    # --- copy number ------------------------------------------------------------------

    @_cached_property
    def adata(self):
        """ Corrected reassigned copy number, with germline states and SNV bin flags. """
        adata = ad.read_h5ad(self.paths.corrected_reassigned_cna(self.patient_id))
        adata = mmdlp.annotation.add_germline_states(adata, self.sex)

        # annotate CN bins that contain SNVs; depends on snv_adata, which loads on demand
        adata.var['include_snv'] = False
        snv_df = self.snv_adata.var[['cn_bin', 'include_snv']].drop_duplicates()
        adata.var.loc[snv_df.cn_bin, 'include_snv'] = snv_df.include_snv.values

        return adata

    @_cached_property
    def cl_adata(self):
        """ adata aggregated to clones. """
        adata = self.adata
        cluster_col = 'reassigned' if 'reassigned' in adata.obs.columns else 'phertilizer_cluster'

        return mmdlp.clones.aggregate_clone_cn(adata, cluster_col)

    # --- SNVs -------------------------------------------------------------------------

    @_cached_property
    def snv_adata(self):
        return ad.read_h5ad(self.paths.corrected_reassigned_snv(self.patient_id))

    @_cached_property
    def orig_snv_adata(self):
        """ Pre correction SNVs, the counts the original mmsig run actually used. """
        return ad.read_h5ad(self.paths.reassigned_snv(self.patient_id))

    # --- trees ------------------------------------------------------------------------

    @_cached_property
    def phertilizer_tree(self):
        return Bio.Phylo.read(self.paths.phertilizer_tree(self.patient_id), 'newick')

    @_cached_property
    def nj_tree(self):
        """ Cell level neighbour joining tree, terminals named by cell id.

        The replacement for the retired medicc2_tree. compute_nj_tree writes the diploid
        ancestor into adata_ar rather than the newick, so there is no outgroup to prune.
        """
        return Bio.Phylo.read(self.paths.nj_tree(self.patient_id), 'newick')

    @_cached_property
    def sbmclone_tree(self):
        """ Curated SBMClone tree from annotation/dlp/sbmclone_trees.yaml. """
        trees = _yaml_annotation(self.repo_dir, 'sbmclone_trees.yaml')['trees']
        if self.patient_id not in trees:
            raise Unavailable(f'no curated sbmclone tree for {self.patient_id}')
        return Bio.Phylo.read(io.StringIO(trees[self.patient_id]), 'newick')

    @_cached_property
    def sbmclone_labels(self):
        """ Clade labels that go with sbmclone_tree, keyed by clone name. """
        labels = _yaml_annotation(self.repo_dir, 'sbmclone_trees.yaml')['labels']
        if self.patient_id not in labels:
            raise Unavailable(f'no curated sbmclone labels for {self.patient_id}')
        return labels[self.patient_id]

    @_cached_property
    def tree_assign_fixups(self):
        """ Manual block assignment corrections, from annotation/dlp. """
        fixups = _yaml_annotation(self.repo_dir, 'tree_assign_fixups.yaml') or {}
        return fixups.get(self.patient_id, {})

    # --- mmsig ------------------------------------------------------------------------

    def _mmsig_estimate(self, method):
        return mmdlp.dataload.read_mmsig(
            self.paths.mmsig_estimate(self.patient_id, method), method, self.orig_snv_adata)

    def _mmsig_bootstrap(self, method):
        return pd.read_csv(self.paths.mmsig_bootstrap(self.patient_id, method))

    @_cached_property
    def phertilizer_mmsig(self):
        return self._mmsig_estimate('phertilizer')

    @_cached_property
    def sbmclone_mmsig(self):
        return self._mmsig_estimate('sbmclone')

    @_cached_property
    def phertilizer_mmsig_bootstrap(self):
        return self._mmsig_bootstrap('phertilizer')

    @_cached_property
    def sbmclone_mmsig_bootstrap(self):
        return self._mmsig_bootstrap('sbmclone')

    # --- structural variants ----------------------------------------------------------

    @_cached_property
    def sv_df(self):
        filename = self.paths.filtered_svs(self.patient_id)
        if not os.path.exists(filename):
            return None
        return pd.read_csv(filename)

    # --- reclustered SNVs -------------------------------------------------------------

    def reclustered(self, method='pyro', cluster_col='reassigned'):
        """ Reclustered pseudobulk, tree and mmsig for one method and clustering.

        Replaces the nested loop that eagerly loaded all sixteen combinations, of which
        only pyro/reassigned was ever read. Cached per combination, so two accesses to the
        same one share a single read.
        """
        key = (method, cluster_col)
        if key not in self._reclustered:
            self._reclustered[key] = Reclustered(self, method, cluster_col)
        return self._reclustered[key]

    # --- derived ----------------------------------------------------------------------

    @_cached_property
    def apobec_counts(self):
        """ APOBEC weighted SNV counts per pyro block.

        Computed on a copy. The eager loader added block, snv_count and weighted_snv_count
        onto the cached pyro mmsig frame as a side effect of computing this; no live caller
        reads those columns, so they are not written back.
        """
        reclustered = self.reclustered('pyro', 'reassigned')

        mmsig = reclustered.mmsig.copy()
        mmsig['block'] = mmsig['sample'].str.split('__', expand=True)[1]

        snv_counts = reclustered.pseudobulk.var.groupby('pyro_archetype', observed=True).size()
        snv_counts.index = snv_counts.index.astype(str)

        mmsig['snv_count'] = snv_counts.loc[mmsig['block'].values].values
        mmsig['weighted_snv_count'] = mmsig['snv_count'] * mmsig['estimate']

        return (
            mmsig[mmsig['signature'].isin(['SBS2', 'SBS13'])]
                .groupby('block', observed=True)['weighted_snv_count'].sum())

    def __getattr__(self, name):
        """ Legacy `{method}_reclustered_{cluster}_{artifact}` keys, and retired names. """
        # Guard against recursion before __init__ has set the instance dict
        if name.startswith('_'):
            raise AttributeError(name)

        if name in RETIRED:
            raise AttributeError(f'{name} is retired. {RETIRED[name]}')

        parts = name.split('_reclustered_')
        if len(parts) == 2:
            method, rest = parts
            cluster, _, artifact = rest.partition('_')
            # Membership rather than hasattr: hasattr would load the artifact to test it
            if (method in RECLUSTERING_METHODS and cluster in RECLUSTERING_CLUSTERS
                    and artifact in RECLUSTERING_ARTIFACTS):
                cluster_col = 'reassigned' if cluster == 'reassigned' else 'sbmclone_cluster_id'
                return getattr(self.reclustered(method, cluster_col), artifact)

        raise AttributeError(name)


class Reclustered:
    """ Reclustered SNV artifacts for one method and clustering. """

    def __init__(self, patient_data, method, cluster_col):
        self.patient_data = patient_data
        self.method = method
        self.cluster_col = cluster_col
        self._loaded = {}

    @_cached_property
    def pseudobulk(self):
        return ad.read_h5ad(self.patient_data.paths.recluster_pseudobulk(
            self.patient_data.patient_id, self.method, self.cluster_col))

    @_cached_property
    def tree(self):
        return Bio.Phylo.read(self.patient_data.paths.recluster_tree(
            self.patient_data.patient_id, self.method, self.cluster_col), 'newick')

    @_cached_property
    def mmsig(self):
        return mmdlp.dataload.read_mmsig(
            self.patient_data.paths.recluster_mmsig_estimate(
                self.patient_data.patient_id, self.method, self.cluster_col),
            self.method, self.pseudobulk)

    @_cached_property
    def mmsig_bootstrap(self):
        return pd.read_csv(self.patient_data.paths.recluster_mmsig_bootstrap(
            self.patient_data.patient_id, self.method, self.cluster_col))
