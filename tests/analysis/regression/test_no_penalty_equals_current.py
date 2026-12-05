"""Without a penalty the shared fitter gives statsmodels' fits.

On a small synthetic Poisson design (a factor, a spline term, a slope and an
offset) the shared fitter's Poisson likelihood gives statsmodels' Poisson GLM:
the same coefficients, standard errors and log likelihood. On a small synthetic
content design (the eight arm indicators of the retired content ladder's arm
rung) the grouped softmax gives statsmodels' ``ConditionalPoisson``, the
likelihood the retired content fitter maximized (until 2026-12-05 the test
compared with that fitter).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.special import gammaln
from statsmodels.discrete.conditional_models import ConditionalPoisson

from continuum_swr_replay.analysis.regression.likelihoods import (
    GroupedSoftmax,
    Poisson,
)
from continuum_swr_replay.analysis.regression.newton import penalized_newton

#: Largest relative difference allowed between the two fits.
TOLERANCE = 1e-6

#: The arm indicators of the content design (every arm but the last).
ARM_PREDICTORS = tuple(f"is_candidate_arm_{a}" for a in range(8))


def largest_relative_difference(ours: pd.Series, current: pd.Series) -> float:
    """``max |ours - current| / |current|`` over the coefficients."""
    return float(np.max(np.abs(ours - current) / np.abs(current)))


def _poisson_design(n_rows: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """Counts with a known log rate: a factor of three levels, a smooth of ``x``,
    a slope in ``z`` and an exposure that varies by row (the offset)."""
    rng = np.random.default_rng(seed)
    level = rng.integers(0, 3, size=n_rows)
    x = rng.uniform(0.0, 4.0, size=n_rows)
    z = rng.normal(size=n_rows)
    exposure = rng.uniform(0.005, 0.015, size=n_rows)
    log_rate = (
        np.log(3.0) + np.array([0.0, 0.5, -0.4])[level] + 0.6 * np.sin(x) + 0.3 * z
    )
    return pd.DataFrame(
        {
            "level": level,
            "x": x,
            "z": z,
            "exposure": exposure,
            "count": rng.poisson(np.exp(log_rate) * exposure),
        }
    )


def _content_design(
    n_events: int = 120, n_arms: int = 9, seed: int = 1
) -> pd.DataFrame:
    """Events with a share on each of nine arms and the arm indicators of ``M0a``.

    The shares are Dirichlet draws around arm probabilities that favor the
    first arms; the rows are out of event order, as a table may hold them.
    """
    rng = np.random.default_rng(seed)
    arm = np.tile(np.arange(n_arms), n_events)
    log_weight = np.linspace(0.8, -0.8, n_arms)
    probability = np.exp(log_weight) / np.exp(log_weight).sum()
    shares = np.vstack([rng.dirichlet(15.0 * probability) for _ in range(n_events)])
    frame = pd.DataFrame(
        {
            "event_id": np.repeat(np.arange(n_events), n_arms),
            "arm_fraction": shares.ravel(),
        }
    )
    for a in range(n_arms - 1):
        frame[f"is_candidate_arm_{a}"] = (arm == a).astype(float)
    return frame.sample(frac=1.0, random_state=0).reset_index(drop=True)


def test_poisson_fit_equals_statsmodels() -> None:
    frame = _poisson_design()
    X = patsy.dmatrix("C(level) + bs(x, df=5) + z", frame, return_type="dataframe")
    y = frame["count"].to_numpy(dtype=float)
    offset = np.log(frame["exposure"].to_numpy(dtype=float))
    current = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit()

    start = np.zeros(X.shape[1])
    start[0] = np.log(y.sum() / frame["exposure"].sum())
    ours = penalized_newton(
        Poisson(),
        X.to_numpy(dtype=float),
        y,
        offset,
        np.zeros((X.shape[1], X.shape[1])),
        start,
    )
    assert ours.converged
    assert X.shape[1] == 9  # intercept, two levels, five spline columns, slope
    beta = pd.Series(ours.beta, index=X.columns)
    # With no penalty A is the Fisher information; its inverse is the covariance.
    se = pd.Series(np.sqrt(np.diag(np.linalg.inv(ours.A))), index=X.columns)
    assert largest_relative_difference(beta, current.params) < TOLERANCE
    assert largest_relative_difference(se, current.bse) < TOLERANCE
    # The shared likelihood leaves out the constant -sum(log y!); statsmodels'
    # has it.
    llf = ours.loglik - gammaln(y + 1).sum()
    assert abs(llf - current.llf) / abs(current.llf) < TOLERANCE


def test_content_rung_equals_conditional_poisson() -> None:
    design = _content_design().sort_values("event_id", kind="stable")
    predictors = list(ARM_PREDICTORS)
    X = design[predictors].to_numpy(dtype=float)
    y = design["arm_fraction"].to_numpy(dtype=float)
    groups = design["event_id"].to_numpy()
    current = ConditionalPoisson(y, X, groups=groups).fit(
        method="newton", maxiter=100, tol=1e-12, disp=False
    )
    fit = penalized_newton(
        GroupedSoftmax(),
        X,
        y,
        groups,
        np.zeros((len(predictors), len(predictors))),
        np.zeros(len(predictors)),
    )
    assert fit.converged
    ours = pd.Series(fit.beta, index=predictors)
    assert len(ours) == 8
    assert (
        largest_relative_difference(ours, pd.Series(current.params, index=predictors))
        < TOLERANCE
    )
