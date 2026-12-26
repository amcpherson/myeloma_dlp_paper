#!/usr/bin/env python
"""Recompute the numbers quoted in the manuscript from the current data.

Each section of the manuscript has a module in this folder whose ``compute(report)``
recomputes the values that section quotes. Every value is recorded with the number
as quoted in the manuscript, the number recomputed now, and whether they agree:

    match     agrees to the precision quoted
    differs   does not agree: the text needs updating, or the data changed
    check     not comparable automatically (a list, a definition); read the row
    info      a value the manuscript leaves blank or does not quote
    external  computed outside this repo, recorded for completeness

Usage:
    python scripts/values/manuscript_values.py                 # every section
    python scripts/values/manuscript_values.py --section cohort mirrored
    python scripts/values/manuscript_values.py --jobs 1        # one part at a time

A section whose module defines PARTS is split into those functions. Parts are independent
and run in separate processes, --jobs at a time; the output keeps the manuscript's order.

Writes (paths relative to the repo, or to --outdir):
    tables/manuscript_values.csv    one row per value
    docs/manuscript_values.md       the same, grouped by section, for reading

Data comes from MMDLP_PROJECT_DIR. Run with the repo's venv, as for the figure scripts.
"""

import argparse
import contextlib
import importlib
import io
import multiprocessing
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _values as V  # noqa: E402

import pandas as pd  # noqa: E402

# Section modules, in manuscript order, with the heading each covers
SECTIONS = {
    'cohort': 'Cohort, sequencing and clinical data',
    'hyperdiploid': 'Hyperdiploidy and WGD (Results: single cell WGS profile; Fig 1)',
    'divergence': 'Early divergence and mutational signatures (Fig 2)',
    'cn_events': 'Copy number drivers (Fig 3)',
    'precursors': 'Precursor conditions, MAYO_003 and MAYO_004 (Fig 4)',
    'mirrored': 'Mirrored allelic imbalance (Fig 5)',
    'complex_svs': 'Complex SVs and clustered APOBEC (Fig 6, Supp Fig 8)',
    'instability': 'Hallmarks of genomic instability and outcome (Fig 7)',
}


def section_parts(section):
    return getattr(importlib.import_module(section), 'PARTS', ['compute'])


def run_part(task):
    """Run one part of a section; returns its rows and printed output."""
    section, part = task
    warnings.simplefilter('ignore')
    import matplotlib
    matplotlib.use('Agg')

    report = V.Report(section=section)
    log = io.StringIO()
    start = time.time()
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            getattr(importlib.import_module(section), part)(report)
        except Exception:
            traceback.print_exc()
            report.add(f'{section}.{part}.error', 'failed to run', None,
                       traceback.format_exc(limit=1).strip().splitlines()[-1], status='error')
    return report.rows, log.getvalue(), time.time() - start


STATUS_ORDER = ['differs', 'check', 'info', 'external', 'match', 'error']


def write_markdown(table, path):
    lines = [
        '# Manuscript values',
        '',
        'Written by `scripts/values/manuscript_values.py`; do not edit by hand.',
        '',
        'Each row is a number quoted in the manuscript, recomputed from the current data. '
        '`differs` rows need the text (or the data) updating; `check` rows need reading.',
        '',
        '| status | count |',
        '|---|---|',
    ]
    counts = table['status'].value_counts()
    for status in STATUS_ORDER:
        if status in counts:
            lines.append(f'| {status} | {counts[status]} |')
    lines.append('')

    def cell(text):
        return str(text).replace('|', '\\|').replace('\n', ' ')

    out_of_sync = table[table['status'] == 'differs']
    lines += ['## Out of sync', '', 'Every `differs` row, with details in the section tables below.', '',
              '| key | where | claim | manuscript | computed |', '|---|---|---|---|---|']
    lines += ['| ' + ' | '.join(cell(v) for v in [f'`{r.key}`', r.location, r.claim, r.manuscript, r.computed]) + ' |'
              for r in out_of_sync.itertuples()] + ['']

    for section, title in SECTIONS.items():
        rows = table[table['section'] == section]
        if rows.empty:
            continue
        lines += [f'## {title}', '', '| status | key | where | claim | manuscript | computed | note |', '|---|---|---|---|---|---|---|']
        for r in rows.itertuples():
            lines.append('| ' + ' | '.join(cell(v) for v in [
                f'**{r.status}**' if r.status in ('differs', 'error') else r.status,
                f'`{r.key}`', r.location, r.claim, r.manuscript, r.computed, r.note]) + ' |')
        lines.append('')

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--section', nargs='+', choices=list(SECTIONS), help='sections to run (default all)')
    parser.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1), help='parts to run at a time (default %(default)s)')
    parser.add_argument('--outdir', type=Path, default=None, help='write outputs under this directory instead of the repo')
    args = parser.parse_args()

    outdir = args.outdir.resolve() if args.outdir is not None else V.REPO_DIR
    sections = args.section or list(SECTIONS)

    tasks = [(section, part) for section in sections for part in section_parts(section)]
    # The parts are the parallelism; keep each one's numerical libraries to a few threads
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
        os.environ.setdefault(name, '2')
    report = V.Report()
    with ProcessPoolExecutor(max(1, args.jobs), mp_context=multiprocessing.get_context('spawn')) as pool:
        for (section, part), (rows, log, seconds) in zip(tasks, pool.map(run_part, tasks)):
            print(f'== {section}.{part}: {SECTIONS[section]} ({seconds:.0f} s)')
            print(log, end='', flush=True)
            report.rows += rows

    table = report.table()

    csv_path = outdir / 'tables/manuscript_values.csv'
    if args.section and csv_path.exists():
        # Replace only the sections that were run
        previous = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        table = pd.concat([previous[~previous['section'].isin(sections)], table.astype(str)])
        table['_order'] = table['section'].map({s: i for i, s in enumerate(SECTIONS)})
        table = table.sort_values('_order', kind='stable').drop(columns='_order')

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False)
    write_markdown(table, outdir / 'docs/manuscript_values.md')
    print(f'wrote {csv_path}')
    print(f'wrote {outdir / "docs/manuscript_values.md"}')
    print(table['status'].value_counts().to_string())


if __name__ == '__main__':
    main()
