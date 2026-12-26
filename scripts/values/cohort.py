"""Cohort, sequencing and clinical numbers: Summary, Results 'Multiple myeloma single cell
WGS profile', the outcome paragraph of 'Genomic instability', and Methods.
"""

import anndata as ad
import numpy as np
import pandas as pd

import _values as V

SECTION = 'cohort'

# Bulk WGS concordance numbers (Supp Fig 3) were computed outside this repo
BULK_CONCORDANCE = [
    ('bulk.fraction_recovered', 'DLP+ recovered approximately 60% of all bulk mutations', '60%'),
    ('bulk.n_driver_genes', 'known driver genes evaluated', 91),
    ('bulk.n_cna_loci', 'recurrent CNA loci evaluated', 88),
    ('bulk.driver_mutations_detected', 'mutations in driver genes detected by DLP+', '49%'),
    ('bulk.recurrent_cna_detected', 'recurrent CNA detected by DLP+', '100%'),
]


def signals_cells(patient_ids):
    """obs of every patient's signals anndata, the cell set the analyses start from."""
    obs = []
    for patient_id in patient_ids:
        adata = ad.read_h5ad(f'{V.project_dir()}/data/dlp/signals/signals_{patient_id}.h5', backed='r')
        obs.append(adata.obs[['coverage_depth', 'quality', 'aliquot_id']].assign(patient_id=patient_id))
    return pd.concat(obs).rename_axis('cell_id').reset_index()


def compute(report):
    info = V.patient_info()
    patient_ids = info['patient_id'].tolist()

    # Patients and stages
    stage_counts = info['stage'].value_counts()
    report.add('cohort.n_patients', 'patients sequenced with DLP+', 22, len(info),
               location='Summary; Results, cohort', source='metadata/tables/patient_info.csv')
    for stage, quoted in [('MGUS', 1), ('SMM', 6), ('NDMM', 13), ('RRMM', 2)]:
        report.add(f'cohort.n_{stage.lower()}', f'{stage} patients', quoted, int(stage_counts.get(stage, 0)),
                   location='Results, cohort', source='metadata/tables/patient_info.csv')

    # Cells and coverage
    cells = signals_cells(patient_ids)
    problem = V.problem_cells()
    analysed = cells[~cells['cell_id'].isin(problem['cell_id'])]
    per_patient = analysed.groupby('patient_id').size()
    report.add('cohort.median_cells_per_patient', 'median cells per patient', 370, per_patient.median(),
               location='Results, cohort', source='signals cells, problem cells removed',
               note=f'with problem cells kept: {cells.groupby("patient_id").size().median():g}')
    report.add('cohort.mean_coverage_per_cell', 'average coverage per cell', 0.08, analysed['coverage_depth'].mean(),
               location='Results, cohort', source='signals obs coverage_depth, problem cells removed',
               note=f'median per cell: {analysed["coverage_depth"].median():.3f}; '
                    f'mean of per patient means: {analysed.groupby("patient_id")["coverage_depth"].mean().mean():.3f}')

    report.add('methods.n_problem_cells', 'cells flagged by hand as problem cells', 35, len(problem),
               location='Methods, cell filtering', source='annotation/dlp/problem_cells.csv')
    report.add('methods.n_problem_cell_patients', 'patients with hand flagged problem cells', 11, problem['patient_id'].nunique(),
               location='Methods, cell filtering', source='annotation/dlp/problem_cells.csv')

    # Matched normals and bulk WGS
    normals = pd.read_csv(V.repo_path('metadata/tables/normal_bams.csv'), dtype={'isabl_patient_id': str})
    wgs_normal = normals.loc[normals['source'] == 'wgs_alignment', 'isabl_patient_id']
    pseudobulk_normal = sorted(set(patient_ids) - set(wgs_normal))
    report.add('methods.n_matched_normal', 'patients with a matched normal WGS', 20, len(set(wgs_normal) & set(patient_ids)),
               location='Methods, sample collection', source='metadata/tables/normal_bams.csv')
    report.add('methods.pseudobulk_normal_patients', 'patients with a pseudobulk normal of diploid DLP cells',
               ['49517', '110354'], pseudobulk_normal,
               location='Methods, sample collection', source='metadata/tables/normal_bams.csv')

    for key, claim, quoted in BULK_CONCORDANCE:
        report.add(key, claim, quoted, None, location='Results, cohort; Supp Fig 3', status='external',
                   note='bulk WGS concordance analysis is not in this repo')

    # IG translocations: patients with a canonical translocation by FISH
    translocated = info.loc[info['canonical_translocation'].notnull()]
    mm_translocated = translocated[translocated['stage'].isin(V.MM_STAGES)]
    report.add('cohort.n_igh_translocation_mm', 'NDMM/RRMM patients with an IGH translocation (all recovered by DLP+)', 9,
               len(mm_translocated), location='Results, cohort; Fig 1C', source='metadata/tables/patient_info.csv',
               note=f'all stages: {len(translocated)}. Recovery itself is read off Fig 1C (svs/ig_svs.py)')


    # Outcome cohort, as in cnevents/clone_cell_events.py
    clinical = pd.read_csv(V.repo_path('metadata/tables/clinical_data.csv'), encoding='utf-8-sig', dtype={'DLP_ID': str})
    clinical = clinical.rename(columns={'DLP_ID': 'patient_id'})
    outcome = clinical[
        (clinical['stage'] == 'NDMM') & clinical['outcomes'].isin(['favorable', 'poor']) &
        clinical['PFS_time'].notnull() & clinical['patient_id'].isin(patient_ids) & (clinical['patient_id'] != '110354')]
    progressed = outcome[outcome['outcomes'] == 'poor']
    favorable = outcome[outcome['outcomes'] == 'favorable']
    report.add('outcome.n_ndmm_pfs', 'NDMM patients with PFS data in the outcome analysis', 10, len(outcome),
               location='Results, genomic instability', source='metadata/tables/clinical_data.csv',
               note='110354 is excluded for too few cells; its clinical row is keyed "10354_643007"')
    has_dara = outcome['Induction_quad'].str.upper().str.startswith('D')
    report.add('outcome.therapy', 'treated with daratumumab, lenalidomide, dexamethasone and bortezomib or carfilzomib',
               '10 of 10', f'{int(has_dara.sum())} of {len(outcome)}',
               location='Results, genomic instability', source='clinical_data.csv Induction_quad',
               status='match' if has_dara.all() else 'differs',
               note='; '.join(f'{r.patient_id} {r.Induction_quad}' for r in outcome.itertuples())
                    + '. Induction without daratumumab: ' + (', '.join(outcome.loc[~has_dara, 'patient_id']) or 'none'))
    report.add('outcome.n_progressed', 'NDMM patients who progressed', 3, len(progressed),
               location='Results, genomic instability', source='clinical_data.csv outcomes')
    report.add('outcome.max_pfs_progressed_months', 'progressed within the first 30 months', 30,
               progressed['PFS_time'].max() * 12, tol=0, location='Results, genomic instability',
               source='clinical_data.csv PFS_time', note='; '.join(
                   f'{r.patient_id} {r.PFS_time * 12:.1f} months' for r in progressed.itertuples()),
               status='match' if (progressed['PFS_time'] * 12 <= 30).all() else 'differs')
    report.add('outcome.progressed_mrd', 'progressed patients never achieved MRD negativity', 'never MRD negative',
               '; '.join(f'{r.patient_id} {r.MRD_any_1stL}' for r in progressed.itertuples()),
               location='Results, genomic instability', source='clinical_data.csv MRD_any_1stL',
               status='match' if (progressed['MRD_any_1stL'] == 'pos').all() else 'differs')
    report.add('outcome.n_not_progressed', 'NDMM patients who did not progress', 7, len(favorable),
               location='Results, genomic instability', source='clinical_data.csv outcomes')
    report.add('outcome.followup_median', 'median follow-up of non-progressing patients (years)', 5.5,
               favorable['PFS_time'].median(), location='Results, genomic instability', source='clinical_data.csv PFS_time')
    report.add('outcome.followup_min', 'shortest follow-up of non-progressing patients (years)', 3.4,
               favorable['PFS_time'].min(), location='Results, genomic instability', source='clinical_data.csv PFS_time')
    report.add('outcome.followup_max', 'longest follow-up of non-progressing patients (years)', 7.2,
               favorable['PFS_time'].max(), location='Results, genomic instability', source='clinical_data.csv PFS_time')

    # 10x validation cohort
    samples = pd.read_csv(V.repo_path('metadata/tables/avet_loiseau_sample_metadata.csv'))
    report.add('tenx.n_ndmm', '10x scCNV NDMM patients (diagnosis samples)', 66,
               samples.query('description == "Diagnosis"')['patient_id'].nunique(),
               location='Summary; Results', source='metadata/tables/avet_loiseau_sample_metadata.csv')

    # 10x cell QC training set, hand labelled per dataset
    training_files = sorted(V.repo_path('annotation/tenx_qc/training_data').glob('training_*_*.csv'))
    labels = pd.concat([pd.read_csv(f).assign(dataset=f.stem) for f in training_files])
    labels = labels.dropna(subset=['label'])
    labels = labels[labels['label'] != 'Skip']
    label_counts = labels['label'].value_counts()
    source = 'annotation/tenx_qc/training_data/training_{study}_{dataset}.csv'
    report.add('tenx.training_datasets', 'datasets labelled for the 10x QC classifier', 12, labels['dataset'].nunique(),
               location='Methods, 10x QC', source=source)
    report.add('tenx.training_total', 'labelled cells', 1561, len(labels), location='Methods, 10x QC', source=source,
               note=', '.join(f'{k}: {v}' for k, v in label_counts.items()))
    for label, name, quoted in [('HighQual', 'high_quality', 851), ('LowQual', 'low_quality', 655), ('Doubled', 'doubled', 55)]:
        report.add(f'tenx.training_{name}', f'cells labelled {name.replace("_", " ")}', quoted,
                   int(label_counts.get(label, 0)), location='Methods, 10x QC', source=source)
