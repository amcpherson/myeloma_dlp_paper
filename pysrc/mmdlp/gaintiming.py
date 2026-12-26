"""
Timing gains using a simple Pyro Beta–Binomial model.

1. For each supported copy‑number state (e.g. 2/0, 2/1, 3/1),
   construct a small state model (expected VAFs and timepoint priors).
2. For each chromosome with enough SNVs in that state, run a Pyro SVI
   fit of the simple Beta–Binomial mixture model.
3. Draw posterior samples of the per‑timepoint mixture weights
   (``timepoint_probs``) using ``pyro.infer.Predictive`` and return
   them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
import numpy as np
import torch

import pyro
import pyro.distributions as dist
from pyro.infer import SVI, TraceEnum_ELBO, Predictive
from pyro.infer.autoguide import AutoNormal
from pyro.ops.indexing import Vindex  # noqa: F401  # kept for parity with notebook
from pyro.optim import Adam
from pyro import poutine


@pyro.infer.config_enumerate
def _model(
    vafs: torch.Tensor,
    priors: torch.Tensor,
    total_counts: torch.Tensor,
    alt_counts: Optional[torch.Tensor] = None,
) -> None:
    """
    Simple mixture model over timing states for SNVs in a fixed CN state.

    Parameters
    ----------
    vafs
        1D tensor (n_states,) of expected VAFs for each latent state.
    priors
        2D tensor (n_states, n_timepoints) giving, for each state, its
        prior over timing categories.
    total_counts
        1D tensor (n_snvs,) of total read counts.
    alt_counts
        Optional 1D tensor (n_snvs,) of alternate read counts. If
        omitted, counts are simulated from the model.
    """
    n_snvs = total_counts.shape[0]
    n_states = priors.shape[0]
    n_timepoints = priors.shape[1]

    assert vafs.shape[0] == n_states

    # Hyperparameters for prior over timepoints
    alpha = torch.ones([n_timepoints])

    # Sample the probability over timepoints
    timepoint_probs = pyro.sample("timepoint_probs", dist.Dirichlet(alpha))

    # Calculate the prior over states
    state_probs = pyro.deterministic("state_probs", torch.matmul(priors, timepoint_probs))

    with pyro.plate("data", n_snvs, dim=-1):
        # Sample state (combination of time and allele)
        state_idx = pyro.sample("state_idx", dist.Categorical(state_probs))

        # Expected VAF
        variant_frequency = vafs[state_idx]

        # Model for SNV counts (Beta–Binomial around the expected VAF)
        p_1 = variant_frequency
        phi_1 = 100.0
        alpha_1 = p_1 * phi_1
        beta_1 = (1 - p_1) * phi_1

        if alt_counts is not None:
            pyro.sample(
                "alt_counts",
                dist.BetaBinomial(
                    concentration1=alpha_1,
                    concentration0=beta_1,
                    total_count=total_counts,
                ),
                obs=alt_counts,
            )
        else:
            pyro.sample(
                "alt_counts",
                dist.BetaBinomial(
                    concentration1=alpha_1,
                    concentration0=beta_1,
                    total_count=total_counts,
                ),
            )


def create_state_info(
    major_cn: int,
    minor_cn: int,
    vaf_absent: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct the expected VAFs and timing priors for a given CN state.

    This is a direct translation of the `create_state_info` function in
    the notebook. Currently, only a subset of gain states is supported:

    - (2, 0)
    - (2, 1)
    - (3, 1)

    Returns
    -------
    vafs : np.ndarray, shape (n_states,)
    priors : np.ndarray, shape (n_states, n_timepoints)
    """

    if (major_cn == 2) and (minor_cn == 0):
        vafs = np.array(
            [
                2 / 2 - 1e-4,
                1 / 2,
                1 / 2,
                vaf_absent,
            ]
        )

        priors = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )

    elif (major_cn == 2) and (minor_cn == 1):
        vafs = np.array(
            [
                2 / 3,
                1 / 3,
                1 / 3,
                1 / 3,
                1 / 3,
                vaf_absent,
            ]
        )

        priors = np.array(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )

    elif (major_cn == 3) and (minor_cn == 0):
        vafs = np.array(
            [
                3 / 3 - 1e-4,
                1 / 3,
                2 / 3,
                1 / 3,
                1 / 3,
                1 / 3,
                vaf_absent,
            ]
        )

        priors = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    elif (major_cn == 3) and (minor_cn == 1):
        vafs = np.array(
            [
                3 / 4,
                1 / 4,
                2 / 4,
                1 / 4,
                1 / 4,
                1 / 4,
                1 / 4,
                1 / 4,
                1 / 4,
                vaf_absent,
            ]
        )

        priors = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    else:
        raise ValueError(f"Unsupported CN state (major={major_cn}, minor={minor_cn})")

    return vafs, priors


@dataclass
class TimeGainResult:
    """Posterior samples and metadata for a single copy-number state.

    Attributes
    ----------
    major_cn
        Major copy number of the segment being timed.
    minor_cn
        Minor copy number of the segment being timed.
    timepoint_probs_samples
        Array of shape ``(n_samples, n_timepoints_present)`` containing
        posterior draws of the timing probabilities **conditional on the
        mutation being present** (i.e. the Dirichlet mass excluding the
        'no-mutation' / error component, renormalised to sum to 1).
    error_probs_samples
        Array of shape ``(n_samples,)`` containing the posterior
        probability that a mutation is a false positive / absent (the
        remaining Dirichlet mass).
    losses
        Sequence of SVI loss values across optimisation steps.
    n_snvs
        Number of SNVs used to fit this state.
    """

    major_cn: int
    minor_cn: int
    timepoint_probs_samples: np.ndarray
    error_probs_samples: np.ndarray
    losses: List[float]
    n_snvs: int


def fit_single_timing(
    total_counts: np.ndarray,
    alt_counts: np.ndarray,
    major_cn: int,
    minor_cn: int,
    num_svi_steps: int = 200,
    num_posterior_samples: int = 100,
    random_seed: int = 1,
) -> TimeGainResult:
    """
    Fit the timing model for a single subset of SNVs.

    Returns
    -------
    timepoint_probs_samples : np.ndarray
        Samples from the posterior over timing mixture weights,
        shape (num_samples, n_timepoints).
    losses : list of float
        Per‑iteration SVI losses.
    """

    vafs_np, priors_np = create_state_info(major_cn, minor_cn)

    vafs = torch.tensor(vafs_np, dtype=torch.float32)
    priors = torch.tensor(priors_np, dtype=torch.float32)
    total_counts_t = torch.tensor(total_counts.astype("float32"), dtype=torch.float32)
    alt_counts_t = torch.tensor(alt_counts.astype("float32"), dtype=torch.float32)

    optim = Adam({"lr": 0.1, "betas": [0.8, 0.99]})
    elbo = TraceEnum_ELBO(max_plate_nesting=1)

    pyro.set_rng_seed(random_seed)
    pyro.clear_param_store()

    guide = AutoNormal(poutine.block(_model, expose=["timepoint_probs"]))
    svi = SVI(_model, guide, optim, loss=elbo)

    losses: List[float] = []
    for i in range(num_svi_steps):
        loss = float(svi.step(vafs, priors, total_counts_t, alt_counts=alt_counts_t))
        losses.append(loss)

    predictive = Predictive(
        _model,
        guide=guide,
        num_samples=num_posterior_samples,
        return_sites=["timepoint_probs"],
    )
    samples = predictive(vafs, priors, total_counts_t, alt_counts=alt_counts_t)

    # samples["timepoint_probs"]: shape [n_samples, n_timepoints]
    raw_tp = samples["timepoint_probs"].detach().cpu().numpy()[:, 0, :]  # [S, T]
    present = raw_tp[:, :-1]  # all but last component = 'present' timepoints
    present_sum = present.sum(axis=1, keepdims=True)  # [S, 1]

    # Condition on mutation being present: renormalise non-error components
    timepoint_probs_samples = present / present_sum  # [S, T-1]
    # Error probability is remaining mass in the Dirichlet component
    error_probs_samples = 1.0 - present_sum.squeeze(axis=1)  # [S]

    return TimeGainResult(
        major_cn=int(major_cn),
        minor_cn=int(minor_cn),
        timepoint_probs_samples=timepoint_probs_samples,
        error_probs_samples=error_probs_samples,
        losses=losses,
        n_snvs=int(total_counts.shape[0]),
    )


def time_gains(
    data: pd.DataFrame,
    *,
    chromosomes: Optional[Sequence[str]] = None,
    cn_states: Sequence[Tuple[int, int]] = ((2, 0), (2, 1), (3, 0), (3, 1)),
    min_total_depth: int = 10,
    min_snvs_per_fit: int = 20,
    num_svi_steps: int = 200,
    num_posterior_samples: int = 100,
    random_seed: int = 1,
) -> Dict[Tuple[str, int, int], TimeGainResult]:
    """
    Time gains across chromosomes and copy‑number states.

    Parameters
    ----------
    data
        SNV‐level DataFrame (e.g. from sbmclone’s ``adata.var``) with at
        least the following columns:

        - ``'chromosome'``
        - ``'total'``
        - ``'alt'``
        - ``'major_cn'``
        - ``'minor_cn'``
    chromosomes
        Optional explicit list of chromosomes to consider. If omitted,
        all unique values in ``data['chromosome']`` are used.
    cn_states
        Iterable of (major_cn, minor_cn) CN states to attempt.
    min_total_depth
        Minimum total read depth per SNV.
    min_snvs_per_fit
        Minimum number of SNVs required to attempt a fit for a given
        (chromosome, CN state). Subsets with fewer SNVs are skipped.
    num_svi_steps
        Number of SVI iterations per fit (per chromosome/CN state).
    num_posterior_samples
        Number of posterior draws per fit.
    random_seed
        Pyro random seed (used per fit).

    Returns
    -------
    results
        Mapping from ``(chromosome, major_cn, minor_cn)`` to
        ``TimeGainResult`` containing posterior samples and diagnostics.
    """

    results: Dict[Tuple[str, int, int], TimeGainResult] = {}

    # Optionally restrict to a subset of chromosomes up front.
    if chromosomes is None:
        chromosomes = data['chromosome'].unique()
    
    for chrom in chromosomes:
        for major_cn, minor_cn in cn_states:
            df_state = data[
                (data["chromosome"] == chrom) &
                (data["major_cn"] == major_cn) &
                (data["minor_cn"] == minor_cn) &
                (data["total"] >= min_total_depth)
            ]

            if df_state.shape[0] < min_snvs_per_fit:
                continue

            total_counts = df_state["total"].to_numpy()
            alt_counts = df_state["alt"].to_numpy()

            result = fit_single_timing(
                total_counts=total_counts,
                alt_counts=alt_counts,
                major_cn=major_cn,
                minor_cn=minor_cn,
                num_svi_steps=num_svi_steps,
                num_posterior_samples=num_posterior_samples,
                random_seed=random_seed,
            )

            key = (str(chrom), int(major_cn), int(minor_cn))
            results[key] = result

    return results


__all__ = [
    "TimeGainResult",
    "create_state_info",
    "fit_single_timing",
    "time_gains",
]

