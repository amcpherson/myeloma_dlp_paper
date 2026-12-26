library(mmsig)
library(tidyverse)
library(vroom)
library(stringr)

data(signature_ref)


args <- commandArgs(trailingOnly=TRUE)

if (length(args) < 1) {
  stop("Usage: Rscript run_mmsig.R snvs_csv cosmic_ref sig_robj sig_estimate_csv sig_bootstrap_csv [include_platinum] [include_mm1]")
}

sigs = c(
    "sub", "tri", "SBS1", "SBS2", "SBS5", "SBS8",
    "SBS9", "SBS13", "SBS18")
if (args[6] == "TRUE"){
    sigs = c(sigs, "SBS31")
}
if (args[7] == "TRUE"){
    sigs = c(sigs, "SBS-MM1")
}

cosmic_ref <- vroom(args[2])
cosmic_ref<-cosmic_ref[c("Type","SBS31")]
cosmic_ref$sub<- paste(str_split_fixed(cosmic_ref$Type, "", 10)[,3],
                       str_split_fixed(cosmic_ref$Type, "", 10)[,5],
                       sep=">")
cosmic_ref$tri<-paste(str_split_fixed(cosmic_ref$Type, "", 10)[,1],
                      str_split_fixed(cosmic_ref$Type, "", 10)[,3],
                      str_split_fixed(cosmic_ref$Type, "", 10)[,7],
                      sep="")
cosmic_ref<- cosmic_ref[order(cosmic_ref$sub, cosmic_ref$tri),]

sig_ref <- merge(cosmic_ref, signature_ref)[sigs]

# Uncomment to write out signature information
# write_csv('sig_ref.csv', file = sig_ref_filename)

col_types <- c(
    snv_id = 'c',
    chromosome = 'c',
    ref = 'c',
    alt = 'c')

snvs <- vroom(args[1], col_types = col_types) %>%
    mutate(
        sample = paste('block_', block_assignment, sep = "_"),
        chr = chromosome,
        pos = position) %>%
    select(sample, chr, pos, ref, alt)

snvs <- snvs %>% mutate(chr = paste0("chr", chr))

sig_out <- mm_fit_signatures(
    muts.input = as.data.frame(snvs),
    sig.input = sig_ref,
    input.format = "vcf",
    sample.sigt.profs = NULL,
    strandbias = FALSE,
    bootstrap = TRUE,
    iterations = 1000,
    refcheck = TRUE,
    cos_sim_threshold = 0.01,
    force_include = c("SBS1", "SBS5"),
    dbg = TRUE)

save(sig_out, file = args[3])

sig_out$estimate$sample = row.names(sig_out$estimate)
write_csv(sig_out$estimate, file = args[4])
write_csv(sig_out$bootstrap, file = args[5])