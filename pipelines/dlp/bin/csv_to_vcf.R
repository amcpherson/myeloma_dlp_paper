library(data.table)
library(tidyverse)

args <- commandArgs(trailingOnly=TRUE)
patient_id = args[1]
csv = args[2]
output_vcf = args[3]
output_bedpe = args[4]

swap_cols <- function(df, col1, col2){
  df <- as.data.frame(df)
  c2swap <- c(col1, col2)
  df[c2swap] <- df[rev(c2swap)]
  return(df)
}

df <- fread(csv) %>% 
   dplyr::filter(!str_detect(chromosome_1, "\\.|MT|Y") & !str_detect(chromosome_2, "\\.|MT|Y")) %>%
  .[, target_idx := paste(chromosome_1, position_1, sep = "_")]

print(length(df))

if (!"read_count" %in% names(df)){
  df$read_count <- df$num_reads
}

df$clone <- patient_id

df <- df %>% 
  mutate(sniffles_type = case_when(
    type == "deletion"  ~ "DEL",
    type == "duplication" ~ "DUP",
    type == "inversion" ~ "BND",
    type == "foldback" ~ "BND",
    type == "translocation" ~ "BND"
  )) %>% 
  group_by(clone, target_idx, prediction_id, chromosome_1, 
           position_2, strand_2, chromosome_2, position_1, strand_1,
           type, sniffles_type) %>% 
  summarize(read_count = sum(read_count), sequence = dplyr::first(sequence)) %>% 
  ungroup() %>% as.data.table()

#write bedpe file
df %>% 
  mutate(end_1 = position_1, end_2 = position_2, score = 1) %>% 
  mutate(name = paste(clone, target_idx, sep = "_")) %>% 
  select(chromosome_1, position_1, end_1, chromosome_2, 
         position_2, end_2, name, score, strand_1, strand_2, target_idx, type) %>% 
  as.data.frame() %>% 
  fwrite(., file = output_bedpe, col.names = F, sep = "\t")

dfbnd <- filter(df, sniffles_type == "BND")
dfbnd1 <- copy(dfbnd) %>% 
  .[, prediction_id := paste0(prediction_id, "_A")]
dfbnd2 <- copy(dfbnd) %>% 
  swap_cols(., "chromosome_1", "chromosome_2") %>% 
  swap_cols(., "position_1", "position_2") %>% 
  swap_cols(., "strand_1", "strand_2") %>% 
  as.data.table() %>% 
  .[, prediction_id := paste0(prediction_id, "_B")]
dfother <- filter(df, sniffles_type != "BND")

df <- rbindlist(list(dfother, dfbnd1, dfbnd2), fill = TRUE)

idx <- c()
for (i in 1:nrow(df)){
  idx <- c(idx, ifelse(df$position_1[i] < df$position_2[i], 1, 2))
}

chr <- df$chromosome_1
ID <- paste(df$clone, df$target_idx, df$type, df$prediction_id, sep = ".")

#get positions and STRAND ordering by position
POS <- c()
END <- c()
STRAND <- c()
for (i in 1:length(chr)){
  POS_t <-  c(df$position_1[i], df$position_2[i])[idx[i]]
  END_t <-  max(df$position_1[i], df$position_2[i])
  if (idx[i] == 1){
    STRAND_t <- paste0(df$strand_1[i], df$strand_2[i])
  } else{
    STRAND_t <- paste0(df$strand_2[i], df$strand_1[i])
  }
  
  if (df$sniffles_type[i] == "BND"){
    POS_t <-  df$position_1[i]
    END_t <-  df$position_2[i]
    STRAND_t <- paste0(df$strand_1[i], df$strand_2[i])
  }
  
  POS <- c(POS, POS_t)
  END <- c(END, END_t)
  STRAND <- c(STRAND, STRAND_t)
}

vcf <- data.frame(`#CHROM` = chr, POS = POS, ID = ID)
names(vcf) <- c("#CHROM", "POS", "ID")
vcf$REF <- "N"
ALT <- paste0("<", df$sniffles_type, ">")
for (i in 1:length(ALT)){
  if (ALT[i] == "<BND>"){
    chrpos <- paste0(df$chromosome_2[i], ":", df$position_2[i])
    if (STRAND[i] == "+-"){
      ALT[i] <- paste0("N[", chrpos, "[")
    } else if (STRAND[i] == "-+"){
      ALT[i] <- paste0("]", chrpos, "]N")
    } else if (STRAND[i] == "++"){
      ALT[i] <- paste0("N]", chrpos, "]")
    } else if (STRAND[i] == "--"){
      ALT[i] <- paste0("[", chrpos, "[N")
    }
  }
}
vcf$ALT <- ALT

vcf$QUAL <- 60
vcf$FILTER <- "PASS"

#calculate length
LENGTHS <- c()
for (i in 1:length(vcf$POS)){
  record <- vcf[i,]
  l <- abs(END[i] - POS[i])
  if (record$ALT == "<DUP>"){
    l <- abs(POS[i] - END[i])
  }
  if (record$ALT == "<DEL>"){
    l <- -abs(POS[i] - END[i])
  }
  LENGTHS <- c(LENGTHS, l)
}


INFO <- paste("IMPRECISE", 
              paste0("SVTYPE=", df$sniffles_type), 
              paste0("CIPOS=-100,100;CIEND=-100,100"),
              paste0("SVLEN=", LENGTHS),
              paste0("END=", END),
              paste0("SUPPORT=", df$read_count),
              paste0("DESTRUCT_type=", df$type),
              paste0("DESTRUCT_ID=", df$prediction_id),
              paste0("TARGET_IDX=", df$target_idx),
              paste0("STRAND=", STRAND), sep = ";")

#flip A <-> B to get MATEID
MATEID <- ID
for (i in 1:length(ID)){
  if (str_detect(MATEID[i], "_A")){
    MATEID[i] <- str_replace(MATEID[i], "_A", "_B")
    next
  }
  if (str_detect(MATEID[i], "_B")){
    MATEID[i] <- str_replace(MATEID[i], "_B", "_A")
  }
}

for (i in 1:length(INFO)){
  INFO[i] <- ifelse(str_detect(INFO[i], "BND"), paste0(INFO[i],";CHR2=", df$chromosome_2[i]), INFO[i])
  INFO[i] <- ifelse(str_detect(INFO[i], "BND"), 
                    str_remove(INFO[i], "(?=SVLEN).*(?=END)"), INFO[i])
  INFO[i] <- ifelse(str_detect(INFO[i], "BND"), paste0(INFO[i], ";MATEID=", MATEID[i]), INFO[i])
}

vcf$INFO <- INFO

vcf$FORMAT <- "GT:DV"
vcf$SAMPLE <- paste0("./.:", df$read_count)

#sort VCF - important for using svtyper for genotyping BNDs
vcf$`#CHROM` <- factor(vcf$`#CHROM`, levels = c(1:22, "X", "Y"))
vcf <- dplyr::arrange(vcf, `#CHROM`, POS)
  

write("##fileformat=VCFv4.2
##contig=<ID=1,length=249250621>
##contig=<ID=2,length=243199373>
##contig=<ID=3,length=198022430>
##contig=<ID=4,length=191154276>
##contig=<ID=5,length=180915260>
##contig=<ID=6,length=171115067>
##contig=<ID=7,length=159138663>
##contig=<ID=8,length=146364022>
##contig=<ID=9,length=141213431>
##contig=<ID=10,length=135534747>
##contig=<ID=11,length=135006516>
##contig=<ID=12,length=133851895>
##contig=<ID=13,length=115169878>
##contig=<ID=14,length=107349540>
##contig=<ID=15,length=102531392>
##contig=<ID=16,length=90354753>
##contig=<ID=17,length=81195210>
##contig=<ID=18,length=78077248>
##contig=<ID=19,length=59128983>
##contig=<ID=20,length=63025520>
##contig=<ID=21,length=48129895>
##contig=<ID=22,length=51304566>
##contig=<ID=X,length=155270560>
##contig=<ID=Y,length=59373566>
##contig=<ID=MT,length=16569>
##ALT=<ID=INS,Description=\"Insertion\">
##ALT=<ID=DEL,Description=\"Deletion\">
##ALT=<ID=DUP,Description=\"Duplication\">
##ALT=<ID=INV,Description=\"Inversion\">
##ALT=<ID=BND,Description=\"Breakend; Translocation\">
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
##FORMAT=<ID=DV,Number=1,Type=Integer,Description=\"Number of variant reads\">
##INFO=<ID=PRECISE,Number=0,Type=Flag,Description=\"Structural variation with precise breakpoints\">
##INFO=<ID=IMPRECISE,Number=0,Type=Flag,Description=\"Structural variation with imprecise breakpoints\">
##INFO=<ID=SVLEN,Number=1,Type=Integer,Description=\"Length of structural variation\">
##INFO=<ID=SVTYPE,Number=1,Type=String,Description=\"Type of structural variation\">
##INFO=<ID=CHR2,Number=1,Type=String,Description=\"Mate chromosome for BND SVs\">
##INFO=<ID=STRAND,Number=1,Type=String,Description=\"Strands of supporting reads for structural variant\">", output_vcf, append = T)
fwrite(vcf, output_vcf, sep = "\t", append = T, col.names = T)

