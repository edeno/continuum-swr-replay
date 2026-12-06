#!/usr/bin/env python
"""Compare the mPFC series' fits with mgcv on one synthetic recording day.

The day (:func:`make_day`, simulation only) is built from a fixed seed with
the series' own functions: two epochs of 2 ms rows over well visits
(``tests/analysis/replay_models/mpfc/mpfc_days.day_rows``), SWR and No SWR
events, and five cells of different rates whose spikes are drawn row by row
with planted kernels on both event sets, a planted arrival and reward effect,
and a planted refractory own history (:data:`OWN_PLANTED`). mgcv fits the same
models from the rows and the events alone
(``compare_mpfc_series_to_mgcv.R``, run with the ``csr-mgcv`` environment's
Rscript; that file states how each term is written in mgcv). The models
(:data:`MODELS`): ``Q-kinds on B0`` (the epochs' baselines and the two
kernels), :data:`OWN_MODEL` (the baselines, the own history and the two
kernels: B6's terms without the clocks, the reward and the wells) and
``Q-kinds`` (the full base B6 and the two kernels, at fixed penalties only:
the shared fitter's pooled REML search of it takes more than ten minutes on
this day).

Three checks, each printed as a table:

1. At fixed penalties (our log penalties chosen by REML pooled over the
   cells, ``fit.fit_day``; for Q-kinds :func:`fixed_log_penalties`;
   mgcv's ``sp`` set from them): per cell, the curves and their standard errors on the readings' grids (mgcv's
   ``Vp``, the Bayesian covariance, as ours), the epochs' baselines, the
   linear predictor on every row, the deviance, the edf and the REML score,
   and for Q-kinds ``rew`` and the wells' levels.
2. REML for one cell alone: ``fit_day`` on a day holding only that cell
   against ``gam(method = "REML")``: the log penalties, the edf per term, the
   REML score, the curves and their standard errors.
3. The pooled choice: on a line through our pooled log penalties for each
   block in turn (:data:`LINE`), mgcv's REML score at fixed ``sp`` summed over
   the cells, against ours (``responses.fit_responses``) on the same line:
   the sum must be smallest at the middle, unless the block is at the search's
   boundary, where it must fall toward the boundary.

mgcv scales each penalty matrix, so its ``sp`` multiplies its own matrix: the
log penalty on the shared fitter's matrix is ``log(sp tr(S_mgcv) / tr(S))``.
The weak prior on a curve's null space (the shared fitter's held block on the
null-space coordinate, :data:`models.NULL_SPACE_SUFFIX`) is mgcv's
``select = TRUE`` penalty ``U U'`` with its ``sp`` fixed at the weak sp: both
are the squared length of the B-spline coefficients' projection on the null
space (the constraints of both are orthonormal and remove the same
direction), which :func:`null_checks` checks on test vectors.
The shared fitter's REML score leaves out ``sum(log y!)``, which mgcv's
``gcv.ubre`` keeps. The script writes mgcv's outputs (the linear predictor on
every :data:`FIXTURE_ROW_STEP`-th row only) to
``tests/analysis/replay_models/mpfc/data/mgcv/mgcv_fits.json``, the fixture
``tests/analysis/replay_models/mpfc/test_mpfc_mgcv.py`` compares with.

Usage (from the repository root, with ``src`` and the root on ``PYTHONPATH``)::

    python scripts/checks/compare_mpfc_series_to_mgcv.py
    python scripts/checks/compare_mpfc_series_to_mgcv.py --out-dir /tmp/mgcv
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from continuum_swr_replay.analysis.regression.constants import LOG_PENALTY_BOUNDS
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.pspline import (
    PSplineBasis,
    sum_to_zero_constraint,
)
from continuum_swr_replay.analysis.regression.responses import fit_responses
from continuum_swr_replay.analysis.regression.validation.mgcv_data_sets import (
    find_rscript,
)
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.mpfc import (
    checks as mc,
)
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import readings as mpfc_readings
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)
from continuum_swr_replay.runs.device import default_jax_platforms
from continuum_swr_replay.runs.io import write_json
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

REPO = Path(__file__).resolve().parents[2]
R_SCRIPT = Path(__file__).with_suffix(".R")
FIXTURE_DIR = REPO / "tests" / "analysis" / "replay_models" / "mpfc" / "data" / "mgcv"
FIXTURE = FIXTURE_DIR / "mgcv_fits.json"

SEED = 7
N_VISITS = 24
VISIT_S = 1.2
EVENTS_PER_VISIT = 3
#: The cells' baseline rates (Hz).
RATES_HZ = (8.0, 15.0, 25.0, 40.0, 60.0)
#: The planted kernels: a Gaussian bump (center s, width s, height) on each set.
KERNELS_PLANTED = {"E_swr": (0.03, 0.04, 0.9), "E_noswr": (0.10, 0.05, -0.6)}
#: The planted own history at the lags of the rows ``k * 2 ms`` (k = 1 to 75):
#: a refractory dip and a small rebound at 30 ms.
OWN_PLANTED_LAGS_S = np.arange(1, 76) * md.STEP
OWN_PLANTED = -3.0 * np.exp(-OWN_PLANTED_LAGS_S / 0.006) + 0.4 * np.exp(
    -(((OWN_PLANTED_LAGS_S - 0.03) / 0.01) ** 2)
)

#: The model with the own history: B6's own history and the two kernels on
#: the epochs' baselines.
OWN_MODEL = mpfc_models.MpfcModel(
    "Q-kinds on B0 with the own history",
    "question",
    "the two kernels and the own history on the epochs' baselines",
    (
        mpfc_models.SESSION_KEY,
        mpfc_models.OWN_KEY,
        mpfc_models.kernel_key("E_swr"),
        mpfc_models.kernel_key("E_noswr"),
    ),
    None,
)
#: The models compared -> the parts of the R script's formula and the checks
#: made on it. Q-kinds (the full base B6 and the two kernels) is compared at
#: fixed penalties only: its pooled REML search takes the shared fitter more
#: than ten minutes on this day.
MODELS: dict[str, tuple[mpfc_models.MpfcModel, tuple[str, ...], tuple[str, ...]]] = {
    "Q-kinds on B0": (
        mpfc_models.model_of("Q-kinds on B0"),
        ("kernels",),
        ("fixed", "reml", "score"),
    ),
    OWN_MODEL.name: (OWN_MODEL, ("own", "kernels"), ("fixed", "reml", "score")),
    "Q-kinds": (
        mpfc_models.model_of("Q-kinds"),
        ("clocks", "own", "kernels"),
        ("fixed",),
    ),
}
#: The log penalty of each clock curve in Q-kinds' fit at fixed penalties
#: (its kernels and own history at :data:`OWN_MODEL`'s pooled choice).
CLOCK_LOG_PENALTY = 4.0
#: mgcv's label of each smooth -> its term key in the series.
MGCV_TERMS = {
    "s(Ls):Ws": mpfc_models.kernel_key("E_swr"),
    "s(Ln):Wn": mpfc_models.kernel_key("E_noswr"),
    "s(Lo):Wo": mpfc_models.OWN_KEY,
    "s(la)": mpfc_models.ARRIVAL_KEY,
    "s(la):rew": mpfc_models.REWARD_EFFECT_KEY,
    "s(ll)": mpfc_models.LEAVING_KEY,
}
#: mgcv's name of each simple coefficient -> the shared fitter's.
MGCV_COEFFICIENTS = {
    "rew": sf.REWARD,
    **{f"Wlw{i}": mpfc_models.WELL_COLUMNS[w] for i, w in enumerate(mpfc_models.WELLS)},
}
#: The steps of the line through the pooled log penalties (check 3).
LINE = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
#: Every how many rows the fixture keeps mgcv's linear predictor.
FIXTURE_ROW_STEP = 50


# --- The synthetic day --------------------------------------------------------------


def pieces(rows: pd.DataFrame) -> np.ndarray:
    """Each row's piece (codes from 0): a new piece where the epoch, the visit
    or the bins' succession breaks, shape ``(n_rows,)``."""
    epoch = rows[list(SESSION_COLUMNS)].astype(str).agg("/".join, axis=1).to_numpy()
    visit = rows[sf.UNIT].to_numpy()
    bins = rows["bin"].to_numpy()
    new = np.ones(len(rows), dtype=bool)
    new[1:] = (epoch[1:] != epoch[:-1]) | (visit[1:] != visit[:-1])
    new[1:] |= bins[1:] != bins[:-1] + 1
    return np.cumsum(new) - 1


def make_day(seed: int = SEED) -> mr.DayRows:
    """The synthetic day: :data:`RATES_HZ` cells over ``2 x N_VISITS`` visits,
    each spike count drawn row by row (Poisson) given the cell's own earlier
    counts in the row's piece. The visits are 3 s apart and the lead-in bins
    (``mpfc_days.lead_in``) hold no spike, so the earlier rows of the piece
    are every bin with a spike that the model's own history
    (``design.OwnHistory``, which builds the columns here) reads, and
    mgcv's own-history columns, counted within the piece
    (``compare_mpfc_series_to_mgcv.R``), are the model's.

    The log mean of row ``j`` of cell ``b`` is ``log(rate_b 2 ms)``, the
    planted kernels summed over the events within 250 ms
    (:data:`KERNELS_PLANTED`), ``0.4 exp(-t_arr / 0.3 s)``, ``0.2 rew`` and
    ``sum_k OWN_PLANTED[k] y_b[j - k]`` over the earlier rows of the piece.

    Returns
    -------
    rows.DayRows
    """
    day = md.day_rows(
        seed,
        n_visits=N_VISITS,
        visit_s=VISIT_S,
        events_per_visit=EVENTS_PER_VISIT,
        n_cells=len(RATES_HZ),
    )
    rows = day.rows
    shared = sum(
        md.summed_kernel(day, name, md.bump(*bump))
        for name, bump in KERNELS_PLANTED.items()
    )
    shared = shared + 0.4 * np.exp(-rows[sf.ARRIVAL].to_numpy() / 0.3)
    shared = shared + 0.2 * rows[sf.REWARD].to_numpy()
    eta = np.log(np.asarray(RATES_HZ) * md.STEP)[None, :] + shared[:, None]
    piece = pieces(rows)
    start = np.r_[0, np.flatnonzero(np.diff(piece)) + 1][piece]
    position = np.arange(len(rows)) - start
    rng = np.random.default_rng(seed + 1)
    n_lags = OWN_PLANTED.size
    y = np.zeros(eta.shape, dtype=np.int64)
    for j in range(len(rows)):
        m = min(n_lags, int(position[j]))
        history = OWN_PLANTED[:m] @ y[j - m : j][::-1] if m else 0.0
        y[j] = rng.poisson(np.exp(eta[j] + history))
    cells = day.cells.assign(n_spikes_day=y.sum(axis=0))
    return mr.DayRows(
        cells=cells,
        rows=rows,
        counts=y,
        events=day.events,
        lead_in=day.lead_in,
        lead_in_counts=np.zeros((len(day.lead_in), y.shape[1]), dtype=np.int64),
    )


# --- The shared fitter's fits -------------------------------------------------------------


def block_names(design: mpfc_design.DayDesign) -> dict[str, str]:
    """Each penalized curve's term key -> its block name in ``design``."""
    return {
        key: name
        for name, key, held in zip(
            design.block_names, design.block_terms, design.held, strict=True
        )
        if not held
    }


def readings(fit: mpfc_fit.DayFit) -> dict[str, dict[str, np.ndarray]]:
    """Each curve of the fit by its block name: ``estimate`` and ``se``, shape
    ``(n_cells, n_points)``; the reward effect (``rew`` plus its curve) under
    the reward-effect curve's block name."""
    tables = [mpfc_readings.kernel_curves(fit)]
    if mpfc_models.OWN_KEY in fit.model.terms:
        tables.append(mpfc_readings.own_history_curves(fit))
    if mpfc_models.ARRIVAL_KEY in fit.model.terms:
        tables.append(mpfc_readings.clock_curves(fit))
    names = block_names(fit.design)
    n = fit.cell_ids.size
    out = {}
    for table in tables:
        for term, rows in table.groupby("term", sort=False):
            name = (
                names[mpfc_models.REWARD_EFFECT_KEY]
                if term == "reward_effect"
                else term
            )
            out[name] = {
                c: rows[c].to_numpy(dtype=float).reshape(n, -1)
                for c in ("estimate", "se")
            }
    return out


def linear_predictor(
    fit: mpfc_fit.DayFit, prepared: mpfc_design.PreparedDay
) -> np.ndarray:
    """``X beta + Z_b beta_own + offset`` of each cell on the rows of its fit,
    shape ``(n_cells, n_rows)``: NaN on the rows of an epoch in which the cell
    is silent (out of its fit with that epoch's baseline, as the model treats
    them; ``DayFit.silent_epochs``), and on every row of a cell whose fit is
    not kept. A coefficient out of a kept fit (a silent epoch's baseline, a
    term out of the cell's fit) is zero on the cell's rows and is read as
    zero."""
    d = fit.design
    beta = np.where(np.isfinite(fit.beta), fit.beta, 0.0)
    out = d.X @ beta[:, : d.n_shared].T
    if d.n_own:
        own = prepared.own_history()
        for b in range(fit.cell_ids.size):
            out[:, b] += own.columns(b) @ beta[b, d.n_shared :]
    out = (out + prepared.offset[:, None]).T
    for b in range(fit.cell_ids.size):
        if not fit.kept[b]:
            out[b] = np.nan
        out[b, ~mc.cell_rows(fit, prepared, b)] = np.nan
    return out


def deviance(y: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """The Poisson deviance of each cell over the rows of its fit (those with
    a finite ``eta``; NaN for a cell with none), ``y`` and ``eta`` of shape
    ``(n_cells, n_rows)``."""
    mu = np.exp(eta)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0) - (y - mu)
    rows = np.isfinite(eta)
    total = 2.0 * np.sum(np.where(rows, term, 0.0), axis=1)
    return np.where(rows.any(axis=1), total, np.nan)


def worse(current: float, value: float) -> float:
    """The larger of two differences, NaN when either is NaN: a difference
    that cannot be computed is never read as agreement."""
    if np.isnan(current) or np.isnan(value):
        return np.nan
    return max(current, value)


def scores_at(
    model: mpfc_models.MpfcModel, prepared: mpfc_design.PreparedDay, rho: np.ndarray
) -> np.ndarray:
    """Each cell's REML score of the shared fitter at the log penalties
    ``rho`` (one per block of the design) plus ``sum(log y!)``: mgcv's
    ``gcv.ubre``, shape ``(n_cells,)``."""
    design = mpfc_design.build_day_design(model, prepared)
    fits = fit_responses(
        Poisson(),
        design.X,
        prepared.counts.T,
        prepared.offset,
        design.blocks,
        rho,
        own_block=prepared.own_history() if design.n_own else None,
        n_own=design.n_own,
    )
    return fits.score + gammaln(prepared.counts.T + 1.0).sum(axis=1)


def one_cell(prepared: mpfc_design.PreparedDay, b: int) -> mpfc_design.PreparedDay:
    """The day holding only cell position ``b``."""
    return dataclasses.replace(
        prepared,
        counts=prepared.counts[:, [b]],
        lead_in_counts=prepared.lead_in_counts[:, [b]],
        cells=prepared.cells.iloc[[b]].reset_index(drop=True),
        own=None,
    )


def fixed_log_penalties(
    pooled: dict[str, mpfc_fit.DayFit], name: str
) -> dict[str, float]:
    """The log penalties of model ``name``'s fit at fixed penalties, by block
    name: the pooled choice of the model, or for Q-kinds the pooled choice
    of :data:`OWN_MODEL` and :data:`CLOCK_LOG_PENALTY` on the clocks."""
    if name in pooled:
        fit = pooled[name]
        return dict(zip(fit.design.block_names, fit.rho[0].tolist(), strict=True))
    own = pooled[OWN_MODEL.name]
    rho = dict(zip(own.design.block_names, own.rho[0].tolist(), strict=True))
    for key in (
        mpfc_models.ARRIVAL_KEY,
        mpfc_models.REWARD_EFFECT_KEY,
        mpfc_models.LEAVING_KEY,
    ):
        rho[key] = CLOCK_LOG_PENALTY
    return rho


def _by_block_name(prepared: mpfc_design.PreparedDay, name: str, rho: dict) -> dict:
    """``rho`` keyed by term key or block name -> by the design's block names
    (the free blocks only)."""
    names = block_names(mpfc_design.build_day_design(MODELS[name][0], prepared))
    return {
        block: float(rho.get(block, rho.get(key, np.nan)))
        for key, block in names.items()
    }


def fit_ours(prepared: mpfc_design.PreparedDay) -> dict:
    """The shared fitter's fits: ``pooled`` (model -> the REML choice pooled
    over the cells, by the nested search: the fixture's), ``fixed`` (model ->
    the fit at :func:`fixed_log_penalties`) and ``alone`` (model -> the day's
    fit with each cell's own REML choice, ``fit_day``'s default)."""
    pooled, fixed, alone = {}, {}, {}
    for name, (model, _, checks) in MODELS.items():
        if "score" in checks or "reml" in checks:
            pooled[name] = mpfc_fit.fit_day(
                model, prepared, choice=mpfc_fit.POOLED, search="nested"
            )
        if "reml" in checks:
            alone[name] = mpfc_fit.fit_day(model, prepared)
    for name, (model, _, _) in MODELS.items():
        rho = _by_block_name(prepared, name, fixed_log_penalties(pooled, name))
        fixed[name] = mpfc_fit.fit_day(model, prepared, log_penalties=rho)
    return {"pooled": pooled, "fixed": fixed, "alone": alone}


# --- mgcv ---------------------------------------------------------------------------------


def _session_index(
    prepared: mpfc_design.PreparedDay, frame: pd.DataFrame
) -> np.ndarray:
    keys = [tuple(k) for k in prepared.sessions]
    return np.array(
        [
            keys.index(tuple(k))
            for k in frame[list(SESSION_COLUMNS)].astype(str).itertuples(index=False)
        ]
    )


def export(prepared: mpfc_design.PreparedDay, work: Path) -> None:
    """The rows and the events as the R script reads them: the clocks on
    their log axes, the 0/1 columns, the rows' centers and lengths, each
    row's piece and the cells' counts; each event's epoch and start."""
    rows = prepared.rows
    frame = pd.DataFrame(
        {
            "session": prepared.session_index,
            "piece": pieces(rows),
            "center": (rows["bin_start_s"] + rows["bin_end_s"]) / 2,
            "la": rows[sf.LOG_CLOCK[sf.ARRIVAL]],
            "ll": rows[sf.LOG_CLOCK[sf.LEAVING]],
            "rew": rows[sf.REWARD],
            **{
                f"w{i}": rows[mpfc_models.WELL_COLUMNS[w]]
                for i, w in enumerate(mpfc_models.WELLS)
            },
            "len": rows["bin_end_s"] - rows["bin_start_s"],
        }
    )
    for b in range(prepared.counts.shape[1]):
        frame[f"y{b}"] = prepared.counts[:, b]
    frame.to_csv(work / "rows.csv", index=False, float_format="%.17g")
    for name, file in (("E_swr", "events_swr.csv"), ("E_noswr", "events_noswr.csv")):
        events = prepared.events[name]
        pd.DataFrame(
            {
                "session": _session_index(prepared, events),
                "start": events["event_start_s"],
            }
        ).to_csv(work / file, index=False, float_format="%.17g")


#: The seed of the null-space checks' test vectors.
NULL_CHECK_SEED = 3


def null_checks(prepared: mpfc_design.PreparedDay) -> list[dict]:
    """For each curve of Q-kinds with a null-space block, a test vector ``b``
    of B-spline coefficients in the curve's constrained space and our weak
    prior's quadratic form there at unit strength, ``ours``.

    ``b`` is the curve with random coordinates ``gamma`` (seed
    :data:`NULL_CHECK_SEED`) in the design's eigenbasis, ``b = U gamma``,
    with ``U`` the curve's columns in B-spline coefficients (the own history:
    ``own_basis``'s ``Z``; a clock curve: its sum-to-zero constraint over
    its rows, ``pspline.sum_to_zero_constraint``, times the design's
    rotation, checked to give the design's columns). Our quadratic form
    is ``gamma' P gamma`` with ``P`` the null-space block's matrix embedded
    in the curve's coordinates (the null coordinate's ``gamma_0^2``).
    """
    design = mpfc_design.build_day_design("Q-kinds", prepared)
    settings = prepared.settings
    rng = np.random.default_rng(NULL_CHECK_SEED)
    out = []
    clocks = {
        mpfc_models.ARRIVAL_KEY: (sf.ARRIVAL, None),
        mpfc_models.REWARD_EFFECT_KEY: (sf.ARRIVAL, sf.REWARD),
        mpfc_models.LEAVING_KEY: (sf.LEAVING, None),
    }
    for j, name in enumerate(design.block_names):
        if not name.endswith(mpfc_models.NULL_SPACE_SUFFIX):
            continue
        label = name[: -len(mpfc_models.NULL_SPACE_SUFFIX)]
        key = design.block_terms[j]
        cols = design.term_columns[key]
        if key == mpfc_models.OWN_KEY:
            _, U, _ = mpfc_models.own_basis()
        else:
            clock, by = clocks[key]
            lo, hi, k = sf.CLOCK_BASES[clock]
            lo_axis, hi_axis = settings.axis(np.array([lo, hi]))
            basis = PSplineBasis(float(lo_axis), float(hi_axis), k)
            rows = np.ones(len(prepared.rows), dtype=bool)
            if by is not None:
                rows = prepared.rows[by].to_numpy() == 1
            B = basis.design(prepared.rows[sf.LOG_CLOCK[clock]].to_numpy()[rows])
            U = sum_to_zero_constraint(B) @ design.rotations[label][1]
            if np.max(np.abs(B @ U - design.X[rows][:, cols])) > 1e-9:
                raise ValueError(f"{label}: the columns are not B Z V")
        gamma = rng.normal(size=cols.size)
        P = np.zeros((cols.size, cols.size))
        null = np.isin(cols, design.blocks[j].columns)
        P[np.ix_(null, null)] = design.blocks[j].S
        out.append(
            {
                "label": label,
                "b": (U @ gamma).tolist(),
                "ours": float(gamma @ P @ gamma),
            }
        )
    return out


def setup(prepared: mpfc_design.PreparedDay, jobs: list[dict]) -> dict:
    """The R script's ``setup.json``: the bases, the weak penalty, each
    smooth's block name and penalty trace, the readings' grids, the
    null-space checks' test vectors (:func:`null_checks`), the jobs."""
    kernel, _, _ = mpfc_models.kernel_basis()
    own, _, _ = mpfc_models.own_basis()
    full = mpfc_design.build_day_design("Q-kinds", prepared)
    names = block_names(full)
    settings = prepared.settings
    clocks = {}
    for name, clock in (("arrival", sf.ARRIVAL), ("leaving", sf.LEAVING)):
        lo, hi, k = sf.CLOCK_BASES[clock]
        lo_axis, hi_axis = settings.axis(np.array([lo, hi]))
        clocks[name] = {"lo": float(lo_axis), "hi": float(hi_axis), "k": k}
    return {
        "bases": {
            "kernel": {"lo": kernel.lo, "hi": kernel.hi, "k": kernel.n_basis},
            "own": {
                "lo": own.lo,
                "hi": own.hi,
                "k": own.n_basis,
                "c": mpfc_models.OWN_AXIS_CONSTANT_S,
                "step": md.STEP,
                "n_lags": int(np.floor(mpfc_models.OWN_MAX_LAG_S / md.STEP + 1e-9)),
            },
            **clocks,
        },
        "weak_sp": float(np.exp(settings.weak_log_penalty)),
        "labels": {label: names[key] for label, key in MGCV_TERMS.items()},
        "trace_S": {
            names[key]: float(
                np.trace(full.blocks[full.block_names.index(names[key])].S)
            )
            for key in MGCV_TERMS.values()
        },
        "grids": {
            "kernel": mpfc_models.KERNEL_GRID_S.tolist(),
            "own_axis": np.log(
                mpfc_models.OWN_GRID_S + mpfc_models.OWN_AXIS_CONSTANT_S
            ).tolist(),
            "arrival_axis": settings.axis(sf.clock_grid(sf.ARRIVAL, settings)).tolist(),
            "leaving_axis": settings.axis(sf.clock_grid(sf.LEAVING, settings)).tolist(),
        },
        "null_checks": null_checks(prepared),
        "jobs": jobs,
    }


def line_points(rho: float) -> list[float]:
    """The steps of :data:`LINE` that keep ``rho + step`` inside the log
    penalties' bounds."""
    lo, hi = LOG_PENALTY_BOUNDS
    return [step for step in LINE if lo <= rho + step <= hi]


def jobs_of(prepared: mpfc_design.PreparedDay, ours: dict) -> list[dict]:
    """The R script's jobs: per model and cell, the fit at fixed penalties
    (``fixed``), mgcv's REML (``reml``) and the REML scores on the line
    through the pooled log penalties for each free block (``score``)."""
    jobs = []
    n_cells = prepared.counts.shape[1]
    for name, (_, parts, checks) in MODELS.items():
        if "score" in checks:
            jobs.append(
                {
                    "id": job_id(name, -1, "pooled"),
                    "model": name,
                    "parts": list(parts),
                    "method": "pooled",
                    "cells": list(range(n_cells)),
                }
            )
        fit = ours["fixed"][name]
        rho = {
            block: float(r)
            for block, r, held in zip(
                fit.design.block_names, fit.rho[0], fit.design.held, strict=True
            )
            if not held
        }
        for b in range(n_cells):
            base = {"cell": b, "model": name, "parts": list(parts)}
            jobs.append(
                base
                | {
                    "id": job_id(name, b, "fixed"),
                    "method": "fixed",
                    "log_penalty": rho,
                }
            )
            if "reml" in checks:
                jobs.append(
                    base
                    | {
                        "id": job_id(name, b, "reml"),
                        "method": "reml",
                        "log_penalty": {},
                    }
                )
            if "score" not in checks:
                continue
            for block, value in rho.items():
                for step in line_points(value):
                    if step == 0.0:
                        continue
                    jobs.append(
                        base
                        | {
                            "id": job_id(name, b, "score", block, step),
                            "method": "score",
                            "log_penalty": rho | {block: value + step},
                        }
                    )
    return jobs


def job_id(
    model: str, cell: int, method: str, block: str = "", step: float = 0.0
) -> str:
    """A job's id: model, cell and method, and for a score its block and step."""
    out = f"{model}|{cell}|{method}"
    return out + (f"|{block}|{step:+.1f}" if method == "score" else "")


def run_mgcv(
    prepared: mpfc_design.PreparedDay, jobs: list[dict], rscript: Path, work: Path
) -> dict:
    """mgcv's fits of the jobs, read from the R script's JSON; ``jobs`` by id."""
    export(prepared, work)
    (work / "setup.json").write_text(json.dumps(setup(prepared, jobs)))
    subprocess.run([str(rscript), str(R_SCRIPT), str(work)], check=True)
    out = json.loads((work / "mgcv.json").read_text())
    out["jobs"] = {job["id"]: job for job in out["jobs"]}
    return out


# --- The agreement ------------------------------------------------------------------------


def _relative(ours: np.ndarray, theirs: np.ndarray) -> float:
    """The largest ``|ours - theirs|`` over the largest ``|theirs|``."""
    theirs = np.asarray(theirs, dtype=float)
    return float(np.max(np.abs(ours - theirs)) / np.max(np.abs(theirs)))


def mgcv_log_penalties(job: dict, design: mpfc_design.DayDesign) -> dict[str, float]:
    """mgcv's ``sp`` of a job as log penalties on the shared fitter's
    matrices, by block name: ``log(sp tr(S_mgcv) / tr(S))``."""
    out = {}
    for label, sp, trace in zip(job["labels"], job["sp"], job["trace_S"], strict=True):
        S = design.blocks[design.block_names.index(label)].S
        out[label] = float(np.log(sp * trace / np.trace(S)))
    return out


def fixed_agreement(
    name: str, fit: mpfc_fit.DayFit, prepared: mpfc_design.PreparedDay, mgcv: dict
) -> dict[str, float]:
    """The differences between our fit at fixed penalties and mgcv's, the
    largest over the cells.

    Returns
    -------
    dict[str, float]
        ``curve`` (relative to the curve's largest absolute value) and ``se``
        (relative) over every curve and grid point; ``baseline`` (the epochs'
        baselines, absolute) and for Q-kinds ``simple`` (``rew`` and the
        wells' levels, absolute) and ``se_coef`` (relative); ``eta`` (the
        linear predictor on the rows mgcv's job holds, absolute);
        ``deviance`` (relative); ``edf`` (absolute, per curve); ``reml``
        (absolute, ``score + sum(log y!)`` against ``gcv.ubre``).
    """
    curves = readings(fit)
    eta = linear_predictor(fit, prepared)
    dev = deviance(prepared.counts.T.astype(float), eta)
    d = fit.design
    rho = np.asarray(fit.rho[0])  # held: one vector for every cell
    scores = scores_at(fit.model, prepared, rho)
    out: dict[str, float] = {}

    def worst(key: str, value: float) -> None:
        out[key] = worse(out.get(key, 0.0), value)

    for b in range(fit.cell_ids.size):
        job = mgcv[job_id(name, b, "fixed")]
        for label, curve in job["curves"].items():
            worst("curve", _relative(curves[label]["estimate"][b], curve["estimate"]))
            se = np.asarray(curve["se"])
            worst("se", float(np.max(np.abs(curves[label]["se"][b] / se - 1.0))))
        names = job["coef_names"]
        coef = dict(zip(names, job["coef"], strict=True))
        se_coef = dict(zip(names, job["se_coef"], strict=True))
        sessions = d.term_columns[mpfc_models.SESSION_KEY]
        for i, j in enumerate(sessions):
            worst("baseline", abs(fit.beta[b, j] - coef[f"session{i}"]))
        for theirs, mine in MGCV_COEFFICIENTS.items():
            if theirs in coef:
                j = d.coef_names.index(mine)
                worst("simple", abs(fit.beta[b, j] - coef[theirs]))
                se_ours = np.sqrt(fit.covariance[b, j, j])
                worst("se_coef", abs(se_ours / se_coef[theirs] - 1.0))
        rows = np.asarray(job["linear_predictor_rows"], dtype=int)
        worst("eta", float(np.max(np.abs(eta[b, rows] - job["linear_predictor"]))))
        worst("deviance", abs(dev[b] / job["deviance"] - 1.0))
        keys = {v: k for k, v in block_names(d).items()}
        for label, edf in zip(job["labels"], job["edf"], strict=True):
            worst("edf", abs(fit.edf[keys[label]][b] - edf))
        worst("reml", abs(scores[b] - job["reml"]))
    return out


def reml_agreement(
    name: str, fit: mpfc_fit.DayFit, prepared: mpfc_design.PreparedDay, mgcv: dict
) -> dict[str, float]:
    """The differences between the day's fit with each cell's own REML
    choice (``fit_day``'s per-cell choice) and mgcv's ``method = "REML"`` fit
    of each cell alone, the largest over the cells: ``log_penalty`` and
    ``edf`` (absolute, per curve), ``reml`` (absolute), ``curve`` and ``se``
    (relative, as :func:`fixed_agreement`)."""
    out: dict[str, float] = {}

    def worst(key: str, value: float) -> None:
        out[key] = worse(out.get(key, 0.0), value)

    d = fit.design
    keys = {v: k for k, v in block_names(d).items()}
    curves = readings(fit)
    for b in range(fit.cell_ids.size):
        job = mgcv[job_id(name, b, "reml")]
        theirs = mgcv_log_penalties(job, d)
        mine = dict(zip(d.block_names, fit.rho[b], strict=True))
        for label, edf in zip(job["labels"], job["edf"], strict=True):
            worst("log_penalty", abs(mine[label] - theirs[label]))
            worst("edf", abs(fit.edf[keys[label]][b] - edf))
        cell = one_cell(prepared, b)
        worst(
            "reml",
            abs(scores_at(fit.model, cell, np.asarray(fit.rho[b]))[0] - job["reml"]),
        )
        for label, curve in job["curves"].items():
            worst("curve", _relative(curves[label]["estimate"][b], curve["estimate"]))
            se = np.asarray(curve["se"])
            worst("se", float(np.max(np.abs(curves[label]["se"][b] / se - 1.0))))
    return out


def curvature(steps: Sequence[float], values: np.ndarray) -> float:
    """The second difference of ``values`` over the steps -0.5, 0 and 0.5,
    per unit log penalty squared; NaN when a step is not on the line."""
    if not {-0.5, 0.0, 0.5} <= set(steps):
        return float("nan")
    a, b, c = (values[list(steps).index(x)] for x in (-0.5, 0.0, 0.5))
    return float((a + c - 2 * b) / 0.25)


def pooled_lines(
    name: str, fit: mpfc_fit.DayFit, prepared: mpfc_design.PreparedDay, mgcv: dict
) -> list[dict]:
    """For each free block of the pooled fit, mgcv's REML scores summed over
    the cells on the line through the pooled log penalties, and ours.

    Returns
    -------
    list of dict
        One per block: ``block``, ``at_boundary``, ``steps``, ``mgcv`` and
        ``ours`` (the summed scores, shape ``(n_steps,)``), ``argmin`` (the
        step where mgcv's sum is smallest), ``curvature_mgcv`` and
        ``curvature_ours`` (the second difference over the steps -0.5, 0 and
        0.5, per unit log penalty squared) and ``difference`` (the largest
        ``|ours - mgcv|``).
    """
    d = fit.design
    rho = np.asarray(fit.rho[0])  # the pooled choice: one vector
    n_cells = fit.cell_ids.size
    out = []
    for j, block in enumerate(d.block_names):
        if d.held[j]:
            continue
        steps = line_points(rho[j])
        theirs, mine = [], []
        for step in steps:
            method = "fixed" if step == 0.0 else "score"
            ids = [job_id(name, b, method, block, step) for b in range(n_cells)]
            theirs.append(sum(mgcv[i]["reml"] for i in ids))
            shifted = rho.copy()
            shifted[j] += step
            mine.append(float(scores_at(fit.model, prepared, shifted).sum()))
        theirs_a, mine_a = np.asarray(theirs), np.asarray(mine)

        out.append(
            {
                "block": block,
                "rho": float(rho[j]),
                "at_boundary": bool(fit.at_boundary[0, j]),
                "steps": steps,
                "mgcv": theirs_a,
                "ours": mine_a,
                "argmin": steps[int(np.argmin(theirs_a))],
                "curvature_mgcv": curvature(steps, theirs_a),
                "curvature_ours": curvature(steps, mine_a),
                "difference": float(np.max(np.abs(mine_a - theirs_a))),
            }
        )
    return out


def stacked_agreement(
    name: str, fit: mpfc_fit.DayFit, prepared: mpfc_design.PreparedDay, mgcv: dict
) -> dict[str, float]:
    """Our pooled choice against mgcv's fit of the cells stacked, each cell
    with its own copy of every term and the copies' smoothing parameters tied
    by ``id`` (one REML search over the sum of the cells' criteria).

    Returns
    -------
    dict[str, float]
        ``log_penalty`` and ``edf`` (absolute, per curve and cell), ``reml``
        (absolute: our pooled score plus ``sum(log y!)`` against mgcv's),
        ``curve`` and ``se`` (relative, per curve and cell, as
        :func:`fixed_agreement`), and ``S_scale_spread`` (the relative spread
        of mgcv's penalty scaling over the copies of one term; zero when the
        copies share one scaling, so that one ``sp`` is one log penalty).
    """
    job = mgcv[job_id(name, -1, "pooled")]
    d = fit.design
    mine = dict(zip(d.block_names, fit.rho[0], strict=True))
    keys = {v: k for k, v in block_names(d).items()}
    curves = readings(fit)
    out = {"log_penalty": 0.0, "edf": 0.0, "curve": 0.0, "se": 0.0}
    for label, sp, trace in zip(job["labels"], job["sp"], job["trace_S"], strict=True):
        S = d.blocks[d.block_names.index(label)].S
        theirs = float(np.log(sp * trace / np.trace(S)))
        out["log_penalty"] = worse(out["log_penalty"], abs(mine[label] - theirs))
        edf = np.asarray(job["edf"][label])
        out["edf"] = worse(
            out["edf"], float(np.max(np.abs(fit.edf[keys[label]] - edf)))
        )
        for b, curve in enumerate(job["curves"][label]):
            estimate = curves[label]["estimate"][b]
            out["curve"] = worse(out["curve"], _relative(estimate, curve["estimate"]))
            se = np.asarray(curve["se"])
            ratio = float(np.max(np.abs(curves[label]["se"][b] / se - 1.0)))
            out["se"] = worse(out["se"], ratio)
    pooled = float(scores_at(fit.model, prepared, np.asarray(fit.rho[0])).sum())
    out["reml"] = abs(pooled - job["reml"])
    scale = np.asarray(job["S_scale"]).reshape(len(job["labels"]), -1)
    out["S_scale_spread"] = float(np.max(np.ptp(scale, axis=1) / scale.mean(axis=1)))
    return out


def fixture(mgcv: dict, prepared: mpfc_design.PreparedDay) -> dict:
    """mgcv's outputs as the fixture keeps them: the linear predictor on
    every :data:`FIXTURE_ROW_STEP`-th row only."""
    rows = np.arange(0, len(prepared.rows), FIXTURE_ROW_STEP)
    jobs = []
    for job in mgcv["jobs"].values():
        job = dict(job)
        if "linear_predictor" in job:
            job["linear_predictor"] = np.asarray(job["linear_predictor"])[rows].tolist()
            job["linear_predictor_rows"] = rows.tolist()
        jobs.append(job)
    return {
        "made_by": "python scripts/checks/compare_mpfc_series_to_mgcv.py",
        "seed": SEED,
        "r_version": mgcv["r_version"],
        "mgcv_version": mgcv["mgcv_version"],
        "kernel_pairs": mgcv["kernel_pairs"],
        "weak_prior_sd": prepared.settings.weak_prior_sd,
        "null_checks": [
            check | {"mgcv": theirs["value"], "residual": theirs["residual"]}
            for check, theirs in zip(
                null_checks(prepared), mgcv["null_penalty"]["checks"], strict=True
            )
        ],
        "with_null_penalty": mgcv["null_penalty"]["with_null_penalty"],
        "n_rows": len(prepared.rows),
        "y_sums": prepared.counts.sum(axis=0).tolist(),
        "jobs": jobs,
    }


def _table(title: str, rows: dict[str, dict[str, float]]) -> None:
    print(title)
    for name, diff in rows.items():
        print(f"  {name}: " + ", ".join(f"{k} {v:.1e}" for k, v in diff.items()))


def main(argv: Sequence[str] | None = None) -> int:
    default_jax_platforms("cpu")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=FIXTURE_DIR,
        help="Where mgcv's outputs are written (default: the test fixtures).",
    )
    parser.add_argument("--rscript", type=Path, default=None)
    args = parser.parse_args(argv)
    args.rscript = args.rscript or find_rscript()
    prepared = mpfc_design.prepare_day(make_day())
    print(
        f"simulated day: {len(prepared.rows)} rows, spikes per cell "
        f"{prepared.counts.sum(axis=0).tolist()}"
    )
    started = time.time()
    ours = fit_ours(prepared)
    print(f"the shared fitter: {time.time() - started:.0f} s")
    jobs = jobs_of(prepared, ours)
    started = time.time()
    with tempfile.TemporaryDirectory() as work:
        mgcv = run_mgcv(prepared, jobs, args.rscript, Path(work))
    print(f"mgcv: {len(jobs)} fits in {time.time() - started:.0f} s")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = fixture(mgcv, prepared)
    write_json(args.out_dir / FIXTURE.name, out, indent=1, final_newline=True)
    for job in mgcv["jobs"].values():
        if job["method"] != "score":
            job["linear_predictor_rows"] = list(range(len(prepared.rows)))
    by_id = mgcv["jobs"]
    seconds = {
        method: np.median(
            [j["seconds"] for j in by_id.values() if j["method"] == method]
        )
        for method in ("fixed", "reml", "score", "pooled")
    }
    print(
        "mgcv's median seconds per fit: "
        + ", ".join(f"{k} {v:.1f}" for k, v in seconds.items())
    )
    print("0. the null-space penalty's quadratic form at test vectors (ours, mgcv's)")
    for check in out["null_checks"]:
        print(
            f"  {check['label']}: {check['ours']:.12g}, {check['mgcv']:.12g} "
            f"(relative {abs(check['mgcv'] / check['ours'] - 1):.1e}; b's part on "
            f"the constraint {check['residual']:.1e})"
        )
    _table(
        "1. at fixed penalties (largest over the cells)",
        {
            name: fixed_agreement(name, ours["fixed"][name], prepared, by_id)
            for name in MODELS
        },
    )
    _table(
        "2. each cell's own REML choice in the day's fit (largest over the cells)",
        {
            name: reml_agreement(name, ours["alone"][name], prepared, by_id)
            for name in ours["alone"]
        },
    )
    _table(
        "3a. the pooled choice against mgcv's stacked fit (sp tied by id)",
        {
            name: stacked_agreement(name, fit, prepared, by_id)
            for name, fit in ours["pooled"].items()
        },
    )
    for name, fit in ours["pooled"].items():
        job = by_id[job_id(name, -1, "pooled")]
        print(
            f"  {name}: at the boundary, ours "
            f"{dict(zip(fit.design.block_names, fit.at_boundary[0].tolist(), strict=True))}; "
            f"mgcv's stacked fit {job['n_rows']} rows in {job['seconds']:.0f} s"
        )
    print("3b. the pooled choice: summed REML scores on a line through it")
    for name, fit in ours["pooled"].items():
        for line in pooled_lines(name, fit, prepared, by_id):
            print(
                f"  {name}, {line['block']} (log penalty {line['rho']:.3f}, at "
                f"boundary {line['at_boundary']}): mgcv's smallest at step "
                f"{line['argmin']:+.1f}; curvature mgcv {line['curvature_mgcv']:.4f}, "
                f"ours {line['curvature_ours']:.4f}; largest |ours - mgcv| "
                f"{line['difference']:.1e}"
            )
            rise = line["mgcv"] - line["mgcv"].min()
            print(
                "    mgcv's sum less its smallest: "
                + " ".join(f"{v:.4f}" for v in rise)
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
