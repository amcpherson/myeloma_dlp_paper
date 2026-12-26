# Multiple myeloma single-cell WGS: analysis code

The Snakemake pipelines that turn the DLP+ and 10x scCNV outputs into the processed data, and the scripts that make the figure panels and recompute the numbers quoted in the manuscript from that data.

## Contents

| Path | What it is |
|---|---|
| `pipelines/dlp/` | Snakemake pipeline for the DLP+ cohort: cell QC, clones, SNV trees, copy number events, SVs, signatures |
| `pipelines/tenx_cnv/` | Snakemake pipeline for the public 10x scCNV cohorts: cell QC, MEDICC2 and NJ trees, WGD candidates |
| `scripts/figures/<topic>/*.py` | One script per figure topic; each writes its SVGs under `figures/` |
| `scripts/figures/cn_profiles/*.yaml`, `scripts/figures/clonetrees/patient_trees.yaml` | Which heatmaps, cell profiles and trees to draw |
| `scripts/values/` | Recomputes the manuscript's numbers; `manuscript_values.py` runs every section |
| `pysrc/mmdlp/` | Shared analysis and plotting functions, installed as the `mmdlp` package |
| `metadata/tables/` | Patient, sample, library and outcome tables |
| `annotation/` | Cell QC thresholds, hand-curated problem cells and ploidy outliers, curated SBMClone trees, and the labelled cells used to train the 10x cell quality classifier |
| `reference/` | COSMIC v3.4 SBS signatures and GRCh37 centromere positions |
| `environments/medicc2/Dockerfile` | The MEDICC2 container used by the pipelines |
| `tables/experiments.csv` | Per-library cell counts and coverage, written by `scripts/figures/cohort/dlp_stats.py` |

## Installation

Use Python 3.11.

```
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e pysrc
```

## Pipelines

The pipelines need [Snakemake](https://snakemake.readthedocs.io) (8.30 was used) and an environment with this repo installed as above. Some rules call other tools, each set by a path in the config:

| Tool | Used by | Version used |
|---|---|---|
| [SBMClone](https://github.com/raphael-group/sbmclone) with graph-tool | `rules/sbmclone.smk` (conda env `sbmclone`) | graph-tool 2.55, Python 3.11 |
| [Phertilizer](https://github.com/elkebir-group/phertilizer) | `rules/phertilizer.smk` | commit bd54cb67, Python 3.9 |
| [MEDICC2](https://bitbucket.org/schwarzlab/medicc2) | `rules/medicc_clusters.smk`, `tenx_cnv/rules/medicc2.smk` | commit 3f1b8a69, container `amcpherson/medicc2` built from `environments/medicc2/Dockerfile` |
| [JaBbA](https://github.com/mskilab-org/JaBbA) | `rules/jabba.smk` | container `mskilab/jabba` |
| [IgCaller](https://github.com/ferrannadeu/IgCaller) | `rules/igcaller.smk` | |
| [SVTyper](https://github.com/hall-lab/svtyper) | `rules/svs.smk` (conda env `svtyper3`) | |
| hmmcopy_utils from [mondrian_utils](https://github.com/mondrian-scwgs/mondrian_utils) | `rules/highres.smk` | |
| [mmsig](https://github.com/evenrus/mmsig) and the tidyverse in R | `rules/mmsig.smk`, `rules/recluster_snvs.smk` | container `amcpherson/rocker-custom` |

Docker or Singularity must be available for the containers.

### DLP pipeline

Fill in `pipelines/dlp/inputs/*.csv` with the paths to the Mondrian, SIGNALS and SBMClone input files for each library (see `pipelines/dlp/inputs/README.md`), copy `pipelines/dlp/config/config_template.yaml` and fill in its paths, then:

```
export MMDLP_PROJECT_DIR=/path/to/mmdlp_data
export REFERENCE_DIR=/path/to/reference
cd pipelines/dlp
mkdir -p logs
snakemake --configfile config/config.yaml --cores 8 <target>
```

There is no default target; each rule file ends in a `create_all_*` or `run_all_*` rule that makes its outputs for every patient, for example `create_raw_anndatas`, `create_all_signals`, `run_all_sbmclone`, `create_all_phertilizer`, `run_reassignment`, `run_all_cluster_snvs`, `create_all_medicc2_clusters`, `run_all_mmsig`, `run_sv_filtering` and `run_all_igcaller`. Outputs are written under `$MMDLP_PROJECT_DIR/data/dlp/`.

### 10x scCNV pipeline

Download the 10x CNV `cnv_data.h5` files of the Bahlis and Avet-Loiseau cohorts to `$MMDLP_PROJECT_DIR/data/tenx_cnv/<study>/raw_data/<dataset_id>_cnv_data.h5`, using the dataset ids in `metadata/tables/bahlis_sample_metadata.csv` and `avet_loiseau_sample_metadata.csv`. Then copy `pipelines/tenx_cnv/config/config_template.yaml` to `pipelines/tenx_cnv/config.yaml`, fill in its paths, and run from `pipelines/tenx_cnv` with a target such as `create_all_anndatas`, `create_all_medicc2`, `create_all_nj` or `create_all_wgd_candidates`.

## Data

The scripts read the processed data from the directory named by `MMDLP_PROJECT_DIR`:

```
export MMDLP_PROJECT_DIR=/path/to/mmdlp_data
```

File locations within it are given in `pysrc/mmdlp/paths.py` and in each script.

## Figures

Run any script from any directory:

```
python scripts/figures/cnevents/count_1q.py
```

Outputs go to the same paths under `figures/` in this repo. `--outdir DIR` writes them under `DIR` instead. `cn_heatmaps.py`, `cell_profiles.py` and `patient_trees.py` take `--patient ID` to draw one patient.

| Script | Outputs |
|---|---|
| `cohort/dlp_stats.py` | Cell counts and coverage per patient; `tables/experiments.csv` |
| `cohort/cn_heterogeneity.py` | Fraction of genome altered and hyperdiploid fraction per patient |
| `cn_profiles/cn_heatmaps.py` | Cell, clone and SNV heatmaps listed in `cn_heatmaps.yaml` |
| `cn_profiles/cell_profiles.py` | Single-cell profiles listed in `cell_profiles.yaml` |
| `clonetrees/signature_trees.py` | Clone trees with branches split by SNV signature; ancestral fraction of age-associated SNVs |
| `clonetrees/patient_trees.py` | Single-patient trees listed in `patient_trees.yaml` |
| `cnevents/clonal_subclonal.py` | Patients with each ancestral or clone-specific gain and loss |
| `cnevents/count_1q.py` | 1q gain and amplification per DLP patient |
| `cnevents/count_1q_AL.py` | 1q gain and amplification per patient in the 10x scCNV cohort |
| `cnevents/outlier_cells.py` | Outlier cell counts, every outlier cell, and an example |
| `cnevents/clone_cell_events.py` | Cell-specific event rates and profiles, and their association with outcome |
| `cnevents/overlapping_clone_events.py` | Ancestral and clone-specific events by region and lineage overlap |
| `hyperdiploid/rare_hyperdiploid.py` | Rare hyperdiploid cells and hyperdiploid clone heatmaps, DLP cohort |
| `hyperdiploid/hyperdiploid_10x.py` | Hyperdiploidy in the 10x scCNV cohort and compared with DLP |
| `mayo_003/mayo_003.py` | MAYO_003 1q and 13q allele combinations over three timepoints |
| `multiallele/cohort_multi_allele.py` | Patients with events on both alleles |
| `multiallele/count_alleles.py` | Allele-specific 1q (52914) and 1q/16q (80291) configurations |
| `multiallele/cn_timing.py` | Timing of 52914's gains relative to SNVs |
| `svs/ig_svs.py` | Reads supporting each canonical IG translocation per clone |
| `svs/complex_sv_apobec.py` | Complex SV stability and SV–APOBEC SNV association |
| `svs/complex_sv_vignettes.py` | Complex SV vignettes for 96548 and 93808 |
| `svs/subclonal_dels_96548.py` | Subclonal deletions in 96548 on chromosomes X and 22 |
| `svs/vignette_93808.py` | 93808 high-resolution subclusters on chromosomes 16 and 17 |

## Manuscript values

```
python scripts/values/manuscript_values.py
```

This writes `tables/manuscript_values.csv` and `docs/manuscript_values.md`: each number quoted in the manuscript, the value recomputed from the data, and where it appears. `--section` runs some sections only, and `--jobs` sets how many run at a time.
