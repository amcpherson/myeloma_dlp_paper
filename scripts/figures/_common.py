"""Shared setup for the figure scripts in scripts/figures/<concept>/.

Each script puts scripts/figures on sys.path, imports this module, and calls
``setup()`` before plotting, then writes outputs with ``savefig()`` or
``output_path()`` using repo-relative paths such as
``figures/cnevents/count_1q.svg``.

By default outputs go to the repo itself, located from this file, so a script
can be run from any directory. ``--outdir DIR`` redirects every output to the
same relative path under DIR, for baseline and comparison runs.
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

REPO_DIR = Path(__file__).resolve().parents[2]

# SVG settings that used to come from ~/.matplotlib/matplotlibrc on the
# author's machine. Text stays as <text> elements so it remains editable in
# Illustrator, and the fixed salt keeps generated ids stable between runs.
# matplotlibrc keeps quotes, so the salt there (`svg.hashsalt: '42'`) is the
# four characters '42' including the quotes; using the same value keeps ids
# identical to the SVGs the notebooks made.
RC_PARAMS = {
    'svg.fonttype': 'none',
    'svg.hashsalt': "'42'",
}

_output_root = REPO_DIR

# Make `import mmdlp` resolve to this checkout, even if the installed package
# points at another one.
_pysrc = str(REPO_DIR / 'pysrc')
if _pysrc not in sys.path:
    sys.path.insert(0, _pysrc)


def setup(description=None, parser=None):
    """Parse the standard arguments, configure matplotlib, return the args.

    Pass ``parser`` to add script-specific arguments; ``--outdir`` is added to it.
    """
    global _output_root

    matplotlib.use('Agg')
    matplotlib.rcParams.update(RC_PARAMS)

    # Installs Helvetica into matplotlib and makes it the sans-serif font, as
    # every figure notebook did with `import vetica.mpl`.
    import vetica.mpl  # noqa: F401

    if parser is None:
        parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        '--outdir',
        type=Path,
        default=None,
        help='write outputs under this directory instead of the repo',
    )
    args = parser.parse_args()

    _output_root = args.outdir.resolve() if args.outdir is not None else REPO_DIR

    return args


def project_dir():
    """The data directory, from MMDLP_PROJECT_DIR."""
    return os.environ['MMDLP_PROJECT_DIR']


def repo_path(relpath):
    """Path of an input file in the repo, e.g. 'metadata/tables/patient_info.csv'."""
    return REPO_DIR / relpath


def output_path(relpath):
    """Path to write a repo-relative output to, creating its directory."""
    path = _output_root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def savefig(fig, relpath, **kwargs):
    """Save ``fig`` to a repo-relative path and close it.

    Keyword arguments pass straight to ``fig.savefig`` so each call can match
    the notebook it replaces exactly. The date is always dropped from the SVG
    metadata so reruns on unchanged data give identical files.
    """
    kwargs.setdefault('metadata', {})
    kwargs['metadata'] = {'Date': None, **kwargs['metadata']}
    import matplotlib.pyplot as plt

    path = output_path(relpath)
    fig.savefig(path, **kwargs)
    plt.close(fig)
    print(f'wrote {path}')
    return path


def clone_tree(patient_id):
    """The patient's reassigned clone tree, the one the clone tree figures draw."""
    import Bio.Phylo
    return Bio.Phylo.read(
        f'{project_dir()}/data/dlp/recluster_snvs/pyro/trees/tree_{patient_id}-reassigned.newick', 'newick')


def clone_colors(patient_id, clones=(), prefix=''):
    """Colour per clone, fixed by the clone tree's left to right leaf order.

    Every leaf gets a colour, so a clone has the same colour in every figure
    of the patient, whichever clones a plot shows. ``prefix`` is what the
    labels carry in front of the clone number ('' or 'clone_'). Labels in
    ``clones`` that are not leaves come last, by number. Returns a dict in
    legend order.
    """
    import seaborn as sns
    order = [prefix + c.name.removeprefix('clone_') for c in clone_tree(patient_id).get_terminals()]
    extra = set(str(c) for c in clones) - set(order)
    order += sorted(extra, key=lambda c: int(c.removeprefix(prefix)))
    palette = sns.color_palette('tab10' if len(order) <= 10 else 'tab20', len(order)).as_hex()
    return dict(zip(order, palette))
