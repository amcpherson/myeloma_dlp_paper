"""Readers for the complex SV tables written by scripts/compute_complex_sv_tables.py.

That script is the only place complex SVs are computed, including which breakpoints pass
filtering. Notebooks read its tables through these functions rather than re-filtering or
re-clustering breakpoints themselves.
"""

import pandas as pd

import mmdlp.paths


def _paths(paths):
    return paths if paths is not None else mmdlp.paths.Paths()


def load_complex_sv_tables(patient_id, paths=None):
    """Load the four complex SV tables for a patient.

    Returns complex_svs, complex_sv_breakpoints, read_counts, breakend_cn.
    complex_sv_breakpoints covers every breakpoint that passed filtering, simple or complex;
    read_counts and breakend_cn cover breakpoints in complex SVs only.
    """
    paths = _paths(paths)
    complex_svs = pd.read_csv(paths.complex_svs(patient_id), dtype={'chromosomes': str})
    complex_sv_breakpoints = pd.read_csv(paths.complex_sv_breakpoints(patient_id))
    read_counts = pd.read_csv(paths.complex_sv_read_counts(patient_id))
    breakend_cn = pd.read_csv(paths.complex_sv_breakend_cn(patient_id))
    return complex_svs, complex_sv_breakpoints, read_counts, breakend_cn


def load_breakpoints(patient_id, paths=None):
    """Breakpoints that passed complex SV filtering, with coordinates and complex SV membership.

    Adds component_id, n_breakpoints and is_complex_sv_breakpoint to the annotated breakpoint
    columns.
    """
    paths = _paths(paths)
    complex_svs = pd.read_csv(paths.complex_svs(patient_id), dtype={'chromosomes': str})
    complex_sv_breakpoints = pd.read_csv(paths.complex_sv_breakpoints(patient_id))
    annotated = pd.read_csv(
        paths.annotated_breakpoints(patient_id),
        dtype={'chromosome_1': str, 'chromosome_2': str}, low_memory=False)

    breakpoints = annotated.merge(complex_sv_breakpoints, on='prediction_id')
    breakpoints['is_complex_sv_breakpoint'] = breakpoints['component_id'].isin(complex_svs['component_id'])
    return breakpoints


def load_cohort_complex_svs(patient_ids, paths=None):
    """Complex SV table for several patients, with a patient_id column."""
    paths = _paths(paths)
    return pd.concat(
        [
            pd.read_csv(paths.complex_svs(patient_id), dtype={'chromosomes': str}).assign(patient_id=patient_id)
            for patient_id in patient_ids
        ],
        ignore_index=True)


def find_component(complex_sv_breakpoints, prediction_id):
    """Component id of the complex SV containing a breakpoint.

    Component ids are renumbered whenever filtering changes, so figures should select a
    complex SV by one of its breakpoints rather than by component id.
    """
    component_id = complex_sv_breakpoints.loc[complex_sv_breakpoints['prediction_id'] == prediction_id, 'component_id']
    if component_id.empty:
        raise ValueError(f'prediction_id {prediction_id} not in complex SV breakpoints')
    return component_id.iloc[0]
