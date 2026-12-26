"""Shared helpers for the manuscript value scripts in scripts/values/.

Each section module defines ``compute(report)``, which recomputes the numbers a
section of the manuscript quotes and records each one with ``report.add``. The
driver, ``manuscript_values.py``, runs the sections and writes the report.

Figure scripts are imported, not copied, wherever a value comes from the same
computation as a figure, so a number in the text and the panel it describes
cannot drift apart: ``figure_module('cnevents.count_1q')`` imports
scripts/figures/cnevents/count_1q.py.
"""

import importlib
import importlib.util
import math
import multiprocessing
import numbers
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

FIGURES_DIR = Path(__file__).resolve().parents[1] / 'figures'
if str(FIGURES_DIR) not in sys.path:
    sys.path.insert(0, str(FIGURES_DIR))

import _common  # noqa: E402

REPO_DIR = _common.REPO_DIR

# Stages, as in metadata/tables/patient_info.csv
MM_STAGES = ['NDMM', 'RRMM']
PRECURSOR_STAGES = ['SMM', 'MGUS']


def project_dir():
    return _common.project_dir()


def repo_path(relpath):
    return _common.repo_path(relpath)


def figure_module(name):
    """Import a figure script by its dotted path under scripts/figures, e.g. 'cnevents.count_1q'.

    Loaded from its file under a private module name, so the figure folders (hyperdiploid/,
    svs/, ...) never clash with the section modules here.
    """
    module_name = 'figures_' + name.replace('.', '_')
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, FIGURES_DIR / (name.replace('.', '/') + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def patient_info():
    """metadata/tables/patient_info.csv with patient_id as a string column."""
    info = pd.read_csv(repo_path('metadata/tables/patient_info.csv'), dtype={'isabl_patient_id': str})
    return info.rename(columns={'isabl_patient_id': 'patient_id'})


def problem_cells():
    return pd.read_csv(repo_path('annotation/dlp/problem_cells.csv'), dtype={'patient_id': str})


def cn_events_table(name, **kwargs):
    """A cohort table from data/dlp/cn_events, patient_id read as a string."""
    return pd.read_csv(f'{project_dir()}/data/dlp/cn_events/{name}', dtype={'patient_id': str}, **kwargs)


def tenx_diagnosis_patients():
    """The NDMM patients of the 10x cohort: those with a diagnosis sample."""
    samples = pd.read_csv(repo_path('metadata/tables/avet_loiseau_sample_metadata.csv'))
    return list(samples.query('description == "Diagnosis"')['patient_id'].unique())


def _run_tenx_chunk(module, function, patient_ids):
    import scgenome
    scgenome.refgenome.set_genome_version('grch38')
    return getattr(figure_module(module), function)(project_dir(), patient_ids)


def map_tenx_patients(module, function, workers=6):
    """Results of a figure script's per patient 10x function, run on groups of patients in
    parallel. These functions classify cells one at a time, several minutes over the cohort."""
    # Largest files first, dealt out in turn, so the groups take about as long as each other
    patient_ids = sorted(tenx_diagnosis_patients(), key=lambda p: -Path(
        f'{project_dir()}/data/tenx_cnv/avet_loiseau/cnv/{p}.h5ad').stat().st_size)
    chunks = [patient_ids[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(_run_tenx_chunk, module, function, c) for c in chunks]
        return [f.result() for f in futures]


def fmt(value):
    """Short text for a value: integers plainly, floats to 3 significant figures, lists joined."""
    if value is None:
        return ''
    if isinstance(value, (list, tuple, set, frozenset, pd.Index, np.ndarray)):
        items = sorted(value, key=str) if isinstance(value, (set, frozenset)) else list(value)
        return ', '.join(fmt(v) for v in items)
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        if math.isnan(value):
            return 'nan'
        if float(value).is_integer() and abs(value) < 1e6:
            return str(int(value))
        if 100 <= abs(value) < 1e6:
            return f'{value:.0f}'
        return f'{value:.3g}'
    return str(value)


def _as_number(value):
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, numbers.Real):
        return float(value)
    return None


def _decimals(value):
    """Decimal places the manuscript quotes a number to, e.g. 0.08 -> 2, 370 -> 0."""
    text = repr(float(value)) if not isinstance(value, numbers.Integral) else str(value)
    if 'e' in text:
        return None
    return len(text.split('.')[1].rstrip('0')) if '.' in text else 0


def compare(manuscript, computed, tol=None):
    """'match', 'differs' or 'check' (not comparable automatically).

    Numbers match if they agree to the precision the manuscript quotes, or within ``tol``
    if given. Lists and sets match as sets. Anything else needs a person to check.
    """
    if manuscript is None or computed is None:
        return 'check'

    if isinstance(manuscript, (bool, np.bool_)) and isinstance(computed, (bool, np.bool_)):
        return 'match' if bool(manuscript) == bool(computed) else 'differs'

    m, c = _as_number(manuscript), _as_number(computed)
    if m is not None and c is not None:
        if math.isnan(c):
            return 'differs'
        if tol is not None:
            return 'match' if abs(m - c) <= tol else 'differs'
        decimals = _decimals(manuscript)
        if decimals is None:
            # Scientific notation, e.g. p = 2.6e-11: compare to 2 significant figures
            return 'match' if f'{m:.1e}' == f'{c:.1e}' else 'differs'
        return 'match' if round(c, decimals) == round(m, decimals) else 'differs'

    collection = (list, tuple, set, frozenset, pd.Index, np.ndarray)
    if isinstance(manuscript, collection) and isinstance(computed, collection):
        return 'match' if set(map(str, manuscript)) == set(map(str, computed)) else 'differs'

    if isinstance(manuscript, str) and isinstance(computed, str):
        return 'match' if manuscript.strip() == computed.strip() else 'check'

    return 'check'


@dataclass
class Report:
    """Values recomputed for the manuscript, one row per quoted number."""

    rows: list = field(default_factory=list)
    section: str = ''

    def add(self, key, claim, manuscript, computed, *, location='', source='', note='', tol=None, status=None):
        """Record one value.

        key         short unique id, e.g. 'cohort.n_patients'
        claim       what the manuscript says, in brief
        manuscript  the value as quoted (number, list, or text); None if not quoted
        computed    the value recomputed from the data
        location    where in the manuscript (section, figure)
        source      the script, function or data file it comes from
        note        anything a reader needs to interpret the comparison
        status      override the automatic comparison: 'match', 'differs', 'check',
                    'info' (no quoted value), 'external' (computed outside this repo)
        """
        if status is None:
            status = 'info' if manuscript is None else compare(manuscript, computed, tol)
        row = dict(
            section=self.section,
            key=key,
            location=location,
            claim=claim,
            manuscript=fmt(manuscript),
            computed=fmt(computed),
            status=status,
            source=source,
            note=note,
        )
        self.rows.append(row)
        print(f'  [{status:>8}] {key}: manuscript {row["manuscript"] or "-"} | computed {row["computed"]}'
              + (f'  ({note})' if note else ''))

    def table(self):
        return pd.DataFrame(self.rows, columns=[
            'section', 'key', 'location', 'claim', 'manuscript', 'computed', 'status', 'source', 'note'])
