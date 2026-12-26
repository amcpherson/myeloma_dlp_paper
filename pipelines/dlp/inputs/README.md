# Pipeline inputs

One row per patient (signals, sbmclone) or per DLP library (bams, hmmcopy, snv). The ids are
filled in; the other columns are left empty and must be filled with paths to the outputs of
the upstream pipelines for each library or patient:

| Table | Columns | Produced by |
|---|---|---|
| `bams_table.csv` | `MONDRIAN_ALIGNMENT_bam`, `MONDRIAN_ALIGNMENT_control_bam`, `normal_bam` | Mondrian alignment (tumour and control cells); matched normal WGS BAM |
| `hmmcopy_table.csv` | `MONDRIAN_HMMCOPY_metrics`, `MONDRIAN_HMMCOPY_reads`, `MONDRIAN_DESTRUCT_destruct_somatic_breakpoints`, `MONDRIAN_DESTRUCT_destruct_counts` | Mondrian HMMcopy and breakpoint calling (destruct) |
| `snv_table.csv` | `MONDRIAN_VARIANTCALLING_mutect`, `MONDRIAN_VARIANTCALLING_museq` | Mondrian variant calling |
| `signals_table.csv` | `SIGNALS_heatmap`, `SIGNALS_hscn` | SIGNALS allele specific copy number |
| `sbmclone_table.csv` | `SBMCLONE_snvs`, `SBMCLONE_cells`, `SBMCLONE_matrix_npz`, `SBMCLONE_alt_counts_npz`, `SBMCLONE_ref_counts_npz` | SNV count matrices for SBMClone |

The sequencing data are available as described in the paper's data availability statement.
