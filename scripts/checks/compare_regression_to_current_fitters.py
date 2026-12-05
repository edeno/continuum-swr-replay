#!/usr/bin/env python
"""Compare the shared fitter without a penalty with the content fitter on real sessions.

For one session each of chimi, j16 and wilbur (the first in session order),
read-only from the canonical tables: the content model ``M0a`` (arm fixed
effects) on the at-well event cohort's arm fractions, fit by the current content
fitter (``fit_conditional_poisson``) and by the shared fitter's grouped softmax on
the same events, with no penalty. The script prints, for each session, the
number of coefficients and the largest relative difference
``|ours - current| / |current|``.

The shared fitter's Poisson likelihood is checked against statsmodels' Poisson
GLM on a synthetic design in
``tests/analysis/regression/test_no_penalty_equals_current.py``.

Usage:
    python scripts/checks/compare_regression_to_current_fitters.py
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_event_cohort,
)
from continuum_swr_replay.analysis.regression.likelihoods import GroupedSoftmax
from continuum_swr_replay.analysis.regression.newton import penalized_newton
from continuum_swr_replay.analysis.replay_models.fitting import fit_conditional_poisson
from continuum_swr_replay.analysis.replay_models.model_specs import (
    MODEL_HIERARCHY,
    add_arm_fixed_effects,
)
from continuum_swr_replay.paths import replay_content_dir, table_path
from continuum_swr_replay.runs.device import default_jax_platforms
from continuum_swr_replay.tables.io import read_table
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

ANIMALS = ("chimi", "j16", "wilbur")
CONTENT_MODEL = "M0a"


def content_coefficients(
    long_df: pd.DataFrame,
    predictors: Sequence[str],
    response_col: str = "arm_fraction",
    event_col: str = "event_id",
) -> tuple[pd.Series, pd.Series]:
    """A content rung's coefficients by the current fitter and the shared one.

    The shared fit uses the events the current fitter's likelihood uses: those
    with a positive total response that is not the same on every row.

    Parameters
    ----------
    long_df : pd.DataFrame, shape (n_events * n_arms, n_columns)
        One row per (event, arm), complete in the response and the predictors.
    predictors : sequence of str

    Returns
    -------
    ours, current : pd.Series
        Indexed by ``predictors``.

    Raises
    ------
    ValueError
        If the current fitter does not fit, leaves a term unidentified or does
        not converge, or the shared fit does not converge.
    """
    predictors = list(predictors)
    fit = fit_conditional_poisson(
        long_df, predictors, response_col=response_col, event_col=event_col
    )
    if fit is None or not fit["converged"] or fit["unidentified_terms"]:
        raise ValueError(f"the current content fitter did not fit {predictors}")
    frame = long_df.sort_values(event_col, kind="stable")
    by_event = frame.groupby(event_col)[response_col]
    used = (by_event.transform("sum") > 0) & (by_event.transform("std") > 0)
    frame = frame[used]
    ours = penalized_newton(
        GroupedSoftmax(),
        frame[predictors].to_numpy(dtype=float),
        frame[response_col].to_numpy(dtype=float),
        frame[event_col].to_numpy(),
        np.zeros((len(predictors), len(predictors))),
        np.zeros(len(predictors)),
    )
    if not ours.converged:
        raise ValueError(f"the shared grouped softmax did not converge ({ours.status})")
    current = pd.Series({name: fit[f"coef_{name}"] for name in predictors})
    return pd.Series(ours.beta, index=predictors), current


def largest_relative_difference(ours: pd.Series, current: pd.Series) -> float:
    """``max |ours - current| / |current|`` over the coefficients."""
    return float(np.max(np.abs(ours - current) / np.abs(current)))


def _first_session(table: pd.DataFrame, animal: str) -> tuple:
    keys = table.loc[table["animal"] == animal, list(SESSION_COLUMNS)]
    return tuple(keys.drop_duplicates().sort_values(list(SESSION_COLUMNS)).iloc[0])


def _rows_of(table: pd.DataFrame, keys: tuple) -> pd.DataFrame:
    mask = np.logical_and.reduce(
        [table[c] == k for c, k in zip(SESSION_COLUMNS, keys, strict=True)]
    )
    return table[mask]


def main() -> int:
    default_jax_platforms("cpu")
    rc = replay_content_dir()
    event_arm, _ = select_event_cohort(read_table(table_path("event_arm_table", rc)))
    event_arm = add_arm_fixed_effects(event_arm.copy())
    predictors = list(MODEL_HIERARCHY[CONTENT_MODEL].predictors)

    worst = 0.0
    for animal in ANIMALS:
        content_keys = _first_session(event_arm, animal)
        rows = _rows_of(event_arm, content_keys)
        ours, current = content_coefficients(rows, predictors)
        content = largest_relative_difference(ours, current)
        print(
            f"{'_'.join(map(str, content_keys))} {CONTENT_MODEL}: "
            f"{rows['event_id'].nunique()} events, {len(ours)} coefficients, "
            f"largest relative difference {content:.1e}"
        )
        worst = max(worst, content)
    print(f"largest relative difference over all fits: {worst:.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
