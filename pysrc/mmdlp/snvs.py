from scgenome.tools.ranges import dataframe_to_pyranges


def revcomp(sequence):
    return sequence[::-1].translate(str.maketrans('ACTGactg', 'TGACtgac'))


def add_cn_bin(adata, cn_bins):
    assert "bin" in cn_bins

    # Convert from HMMCopy 1-based end included to 1-based end excluded pyranges
    cn_ranges = dataframe_to_pyranges(cn_bins)
    cn_ranges = cn_ranges.assign("End", lambda df: df["End"] + 1)

    snv_ranges = dataframe_to_pyranges(
        adata.var.reset_index().assign(
            chr=lambda df: df["chromosome"],
            start=lambda df: df["position"],
            end=lambda df: df["position"],
        )
    )
    snv_ranges = snv_ranges.assign(
        "End", lambda df: df["End"] + 1
    )  # TODO: is this necessary, are we 1-based or 0-based?

    i1 = snv_ranges.intersect(cn_ranges).as_df()
    i2 = cn_ranges.intersect(snv_ranges).as_df()
    intersection = i1.merge(i2)

    adata.var["cn_bin"] = intersection.set_index("snv_id")["bin"]

    assert not adata.var["cn_bin"].isnull().any()

    return adata


def is_c_t_tcw(ref, alt, trinuc):
    if (ref == 'C') and (alt == 'T') and (trinuc in ('TCA', 'TCT')):
        return True
    return False


def is_c_g_tcw(ref, alt, trinuc):
    if (ref == 'C') and (alt == 'G') and (trinuc in ('TCA', 'TCT')):
        return True
    return False


def is_c_t_cpg(ref, alt, trinuc):
    if (ref == 'C') and (alt == 'T') and (trinuc[1:] == 'CG'):
        return True
    return False


def is_sbs_2(ref, alt, trinuc):
    """ Check if the single base substitution (SBS) is a C to T mutation in a
    context of TCA or TCT trinucleotide, or its reverse complement G to A mutation
    in the same context reverse complemented.

    Parameters
    ----------
    ref : str
        The reference nucleotide.
    alt : str
        The alternate nucleotide.
    trinuc : str
        The trinucleotide context of the SNV (string of 3 nucleotides).
    Returns
    -------
    bool
        True if the mutation is a C to T mutation in a TCA or TCT context or
        a G to A mutation in the reverse complement of the same context, False otherwise.
    """
    return is_c_t_tcw(ref, alt, trinuc) or is_c_t_tcw(revcomp(ref), revcomp(alt), revcomp(trinuc))


def is_sbs_13(ref, alt, trinuc):
    """ Check if the single base substitution (SBS) is a C to G mutation in a
    context of TCA or TCT trinucleotide, or its reverse complement G to C mutation
    in the same context reverse complemented.

    Parameters
    ----------
    ref : str
        The reference nucleotide.
    alt : str
        The alternate nucleotide.
    trinuc : str
        The trinucleotide context of the SNV (string of 3 nucleotides).
    Returns
    -------
    bool
        True if the mutation is a C to G mutation in a TCA or TCT context or
        a G to C mutation in the reverse complement of the same context, False otherwise.
    """
    return is_c_g_tcw(ref, alt, trinuc) or is_c_g_tcw(revcomp(ref), revcomp(alt), revcomp(trinuc))


def is_apobec_snv(ref, alt, trinuc):
    """ Check if the single base substitution (SBS) is an APOBEC-related mutation.
    This function checks if the mutation is either a C to T mutation in a TCA or TCT context,
    or a G to A mutation in the reverse complement of the same context, or a C to G mutation
    in a TCA or TCT context, or a G to C mutation in the reverse complement of the same context.

    Parameters
    ----------
    ref : str
        The reference nucleotide.
    alt : str
        The alternate nucleotide.
    trinuc : str
        The trinucleotide context of the SNV (string of 3 nucleotides).
    Returns
    -------
    bool
        True if the mutation is an APOBEC-related SNV, False otherwise.
    """
    return is_sbs_2(ref, alt, trinuc) or is_sbs_13(ref, alt, trinuc)


def is_c_to_t_in_cpg_context(ref, alt, trinuc):
    """
    This function checks if a single nucleotide variant (SNV) is a C to T mutation
    in a CpG context or its reverse complement G to A in a CpG context.
    
    Parameters
    ----------
    ref : str
        The reference nucleotide.
    alt : str
        The alternate nucleotide.
    trinuc : str
        The trinucleotide context of the SNV (string of 3 nucleotides).
    Returns
    -------
    bool
        True if the mutation is a C to T mutation in a CpG context, False otherwise.
    """

    return is_c_t_cpg(ref, alt, trinuc) or is_c_t_cpg(revcomp(ref), revcomp(alt), revcomp(trinuc))
