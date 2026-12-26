import click
import os
import pandas as pd
import anndata as ad
import scgenome
import mmdlp.hmm


def process_hmmcopy_data(anndata_path, bin_bias_path, output_path):
    """
    Process AnnData with HMM copy number correction using bin bias information.

    Args:
        anndata_path (str): Path to input AnnData file
        bin_bias_path (str): Path to bin bias CSV file
        output_path (str): Path to save output AnnData file
    """
    # Load AnnData
    adata = ad.read_h5ad(anndata_path)

    # Load bin bias statistics
    bin_stats = pd.read_csv(bin_bias_path)
    bin_stats.set_index('bin', inplace=True)

    # Add bin bias information to AnnData variables
    adata.var['bin_bias'] = bin_stats['bin_bias']
    adata.var['bin_sigma2'] = bin_stats['bin_sigma2']

    # Filter out bins without bias information
    adata = adata[:, adata.var['bin_bias'].notnull()].copy()

    # Process each cell with HMM
    new_states = {}

    for cell_idx, cell_id in enumerate(adata.obs.index):
        data = scgenome.tl.get_obs_data(adata, cell_id).dropna(subset=['copy'])

        model = mmdlp.hmm.HMM(data['bin_bias'].values, data['bin_sigma2'].values)
        model.fit(data['copy'].values)
        data['new_state'] = model.predict(data['copy'].values)

        new_states[cell_id] = data['new_state']

    # Create DataFrame of new states
    new_states_df = pd.DataFrame(new_states).T

    # Create output AnnData with new states
    adata2 = adata[new_states_df.index, new_states_df.columns].copy()
    adata2.layers['new_state'] = new_states_df.values

    # Save output AnnData
    adata2.write_h5ad(output_path)

    print(f"Processed {len(adata.obs)} cells and saved results to {output_path}")


@click.command()
@click.argument('anndata')
@click.argument('bin_bias')
@click.argument('output')
def main(anndata, bin_bias, output):
    """
    Fix HMM copy number states using bin bias correction.

    This script processes AnnData files containing copy number data and applies
    HMM-based correction using bin bias information to improve copy number state calls.
    """
    # Validate input files exist
    if not os.path.exists(anndata):
        raise click.ClickException(f"Input AnnData file not found: {anndata}")

    if not os.path.exists(bin_bias):
        raise click.ClickException(f"Bin bias file not found: {bin_bias}")

    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Process the data
    process_hmmcopy_data(anndata, bin_bias, output)


if __name__ == '__main__':
    main()