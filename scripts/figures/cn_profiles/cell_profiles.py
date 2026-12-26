#!/usr/bin/env python
"""Single-cell CN profiles for the figure panels, one SVG per entry in cell_profiles.yaml.

Replaces the cell profile loop in notebooks/mayo_data.md (Supp Fig 5).

    python scripts/figures/cn_profiles/cell_profiles.py [--patient ID ...] [--outdir DIR]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

import mmdlp.dataload  # noqa: E402
from mmdlp.cnplots import (  # noqa: E402
    plot_ascn_profile,
    plot_chromosome_facets,
    plot_tcn_profile,
    setup_chromosome_facets,
)

MANIFEST = Path(__file__).with_name('cell_profiles.yaml')


def load_cells(patient_id):
    patient_data = mmdlp.dataload.load_patient_data(_common.project_dir(), str(_common.REPO_DIR), patient_id)
    return patient_data['adata']


def plot_cell_profile(adata, cell_id, chromosomes, title, output):
    """Total CN over allele-specific CN for one cell, faceted by chromosome."""
    fig, axes = setup_chromosome_facets(chromosomes, nrows=2, height_ratios=(3, 2), figsize=(3, 1), dpi=150, sharey='row')

    plot_chromosome_facets(axes, 0, chromosomes, plot_tcn_profile, adata, cell_id, s=5, rasterized=True)
    axes[0, 0].set_yticks([0, 2, 4])
    axes[0, 0].set_ylim((0, 5))
    plot_chromosome_facets(axes, 1, chromosomes, plot_ascn_profile, adata, cell_id, s=5, tick_args=dict(major_spacing=100e6, minor_spacing=10e6), rasterized=True)
    axes[0, 1].get_legend().remove()
    axes[1, 1].get_legend().remove()

    plt.subplots_adjust(hspace=0.4)
    plt.suptitle(title, y=1.05)

    _common.savefig(fig, output, bbox_inches='tight')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--patient', action='append', default=None,
                        help='only plot entries for this patient (repeatable)')
    args = _common.setup(parser=parser)

    entries = yaml.safe_load(MANIFEST.read_text())['cell_profiles']
    if args.patient:
        entries = [e for e in entries if e['patient_id'] in args.patient]
        if not entries:
            sys.exit(f'no manifest entries for {args.patient}')

    # Load each patient once, in manifest order.
    adatas = {}
    for entry in entries:
        patient_id = entry['patient_id']
        if patient_id not in adatas:
            adatas[patient_id] = load_cells(patient_id)
        plot_cell_profile(adatas[patient_id], entry['cell_id'], entry['chromosomes'], entry['title'], entry['output'])


if __name__ == '__main__':
    main()
