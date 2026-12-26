#!/usr/bin/env python

import logging
import sys
import pandas as pd
import click

@click.command()
@click.argument('output_filename')
@click.option('--input_filename', required=True, multiple=True)
def concatenate_anndata(
        output_filename,
        input_filename,
    ):

    # Read as text and keep blanks as blanks: a concatenation should preserve every field
    # exactly. Inferring dtypes per file corrupts columns whose values happen to look
    # numeric in one file and not another, for instance a chromosome list of '3' becoming
    # '3.0' once concatenated with '1,5,7' from another patient.
    tables = []
    for filename in input_filename:
        table = pd.read_csv(filename, dtype=str, keep_default_na=False)
        if len(table) > 0:
            tables.append(table)

    table = pd.concat(tables)
    if input_filename[0].endswith('.gz'):
        table.to_csv(output_filename, index=False, compression={'method':'gzip', 'mtime':0, 'compresslevel':9})
    else:
        table.to_csv(output_filename, index=False)

if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    concatenate_anndata()

