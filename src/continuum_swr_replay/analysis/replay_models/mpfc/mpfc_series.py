"""The mPFC series: one Poisson model per cell and recording day, one model for each question.

The series is built in the rate and content series' form
(``docs/rate_series.md``, ``docs/content_series.md``): a base in steps
(``B0`` to ``B6``), one model for each question, and one model with every
term (:data:`MODELS`, the one table of its models). The outcome is a cell's
spike count in each 2 ms row of a recording day (``mpfc_rows.day_rows``), with
the offset ``log`` of the row's length, so a baseline is a log rate per
second. Hundreds of cells share one design: the shared columns (the epochs'
baselines, the visit's curves and levels, the event kernels) are built once
for a day and model; each cell has a block of its own, its own spike history,
made for a chunk of cells at a time. The fit is
``regression.response_search.select_response_penalties`` (:func:`fit_day`): each
cell chooses its own log penalty for every curve by its own REML and has its
own coefficients (the project lead's decision of 2026-12-02: a kernel is held
at zero at both ends, so its penalty pulls the whole kernel to zero, and a
choice pooled over the day's cells is set by the cells with no response). The
choice pooled over the day's cells is kept as an option (``choice="pooled"``).

**The two bases.** Every question model and the joint model are in
:data:`MODELS` on the full base ``B6``; :func:`on_base` gives the same model
on another base (``"<model> on B0"``, the session baselines only; and
``"Q-kinds on B5"``, the visit terms without the own history), as the
content series derives its length-adjusted variant from a model of the table.
:data:`VARIANTS` holds the variants that are fitted.

**The terms** (:data:`TERMS`):

- ``session``: one baseline per epoch of the day (the intercept, copied for
  each epoch; not penalized).
- ``s(t_arr)``, ``rew``, ``s(t_arr, by = rew)``, ``s(t_leave)``, ``well``: the
  rate series' terms, from the shared definitions (``series_form``: the
  clocks' log axis and bases, ``CLOCK_BASES``; the weak prior on ``rew``
  and on each well's level; one 0/1 column per well with no reference well).
  Each curve sums to zero over the day's rows (the reward-effect curve over
  those with ``rew`` 1), as the rate series' curves over their unit's rows.
- ``s(lag, by = E_x)``: a kernel on an event set of ``mpfc_rows.EVENT_SETS``.
  A row's term is the sum of the curve ``f`` over the set's events whose
  start lies within :data:`KERNEL_HALF_WIDTH_S` of the row, at the lag from
  the event's start to the row's center (:func:`kernel_columns`). ``f`` is a
  cubic P-spline over ``[-0.25, 0.25]`` s with knots every
  :data:`KERNEL_KNOT_SPACING_S`, held at zero at both ends (two point
  constraints absorbed into the basis), with a second-difference penalty,
  one penalty block per kernel. With both ends held, the penalty has no null
  space: every shape of the kernel is penalized. ``f`` at a lag is the log
  rate ratio of a row with one event of the set at that lag against a row
  with none within the half-width, the other terms equal; two events add.
  ``E_swr@lfp`` is ``E_swr`` placed at each event's matched ripple start
  (``lfp_start_s``).
- ``s(lag, by = E_x:m)``: the same with each event weighted by its ``m``
  (``cur``, ``len`` or ``rew``) less the mean of ``m`` over the events the
  kernel is built from (the day's events of the set with a start and a value
  of ``m`` that reach at least one kept row; in a fold, one kept training
  row: :func:`centered_weights`), so that the unweighted kernel of the same set is
  the response at the mean ``m`` and the weighted one is the change per unit
  of ``m`` (not scaled by an SD). An event with no value of ``m`` is left out
  of the weighted kernel only, and counted.
- ``s(lag, by = own_spikes)``: the cell's own spike history, the last step
  of the base (``B6``). A row's term is the sum of a curve ``g`` over the
  cell's spikes in the bins of the epoch's time axis within
  :data:`OWN_MAX_LAG_S` before the row, whatever those bins are: rows of the
  same piece or of another, or bins that are not rows (the lead-in the day
  stores, ``mpfc_rows.lead_in_bins``: the animal moving between two stops,
  the time before a visit); never a bin before the epoch's first, nor of
  another epoch (the project lead's decision M22, 2026-12-03). It is on the
  log axis ``log(lag + OWN_AXIS_CONSTANT_S)``, held at zero at
  :data:`OWN_MAX_LAG_S` with a second-difference penalty: the form of the
  rate series' event history (``rate.event_history``). Its columns are each
  cell's own (:class:`OwnHistory`), made for a chunk of cells when the fitter
  asks; a row's columns do not depend on which rows a fit holds.

**The weak prior** (the project lead's decision, plan row M27: "a weak prior
on every direction that no smoothness penalty touches, plus reward and wells,
with one SD"): a Normal prior of mean 0 and SD ``settings.weak_prior_sd``
(:data:`MPFC_WEAK_PRIOR_SD` by default, :func:`default_settings`), held at
``settings.weak_log_penalty``, on ``rew``, each well's level and each curve's
penalty null space: the straight line of each clock curve (summing to zero
over its rows) and of the own history (through zero at 150 ms). Such a curve
has its coefficients in the eigenbasis of its penalty
(:func:`penalty_eigenbasis`, :attr:`DayDesign.rotations`, :func:`own_basis`),
so its null coordinate has a held block of its own beside the REML block of
its penalized directions. A kernel's penalty has no null space and gets
nothing; the epochs' baselines have no prior. The prior keeps the fit of a
cell that never fires within 150 ms of its own spike finite (without it the
likelihood rises without bound along the own history's line).

**The support rule** reads the design only, with the visits as the units
(``regression.support``, ``MIN_UNITS``): an epoch whose baseline copy fails
loses its rows in every model of the day (:func:`prepare_day`); a simple term
or curve that fails is left out of the day's design; a kernel passes when
``MIN_UNITS`` visits have a row in reach of one of its events and as many a
row out of reach (a weighted kernel: a row where the summed centered weights
are below zero and one where they are above). A term left out is recorded
with its reason and has no reading. No spike count is read by the rule, and
no cell is left out for few spikes. A kernel whose columns are zero on every
row of one cell's fit (its events reach only epochs in which the cell is
silent) is out of that cell's fit only (:attr:`DayFit.cell_terms_left_out`).

**Choices of the author that change what a model is** (not settled by the
lead; each is a setting a later decision can change):

- the lag of a kernel is measured from the event's start to the row's
  center (the clocks of a row are at its center too), not to its left edge;
- an event's kernel reaches every row of its epoch within the half-width,
  rows of another visit among them, not only the rows of its own visit;
- a weighted kernel's centering is over the day's events of the set that
  reach a kept row (not per epoch), and its weight is not divided by an SD;
- an event of ``E_swr@lfp`` with no matched ripple start is left out of that
  kernel (counted), not placed at its own start;
- a cell with no spike on the rows is not fitted, and is kept with the
  status ``"no finite maximum"`` and the reason :data:`NO_SPIKE`; a cell
  whose own-history columns are zero on every row (no spike in a bin within
  150 ms before a row) is not fitted in a model with the own history, and is
  kept with the status ``"design not identified"``.

A cell silent in one epoch of the day (the project lead's decision): its
epoch's baseline would run to minus infinity, and in that limit the epoch's
rows add nothing to its other coefficients, so the cell's fit is the fit
without that epoch's rows and baseline (``responses.Inactive``), for that
cell only; its rate there is recorded as zero with the epoch's rows
(:attr:`DayFit.silent_epochs`), and the baseline is NaN
(:data:`SILENT_EPOCH`). The design is shared: no row is dropped for the
other cells.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.stats import norm

from continuum_swr_replay.analysis.regression import newton
from continuum_swr_replay.analysis.regression.bands import (
    BAND_LEVEL,
    simultaneous_band,
)
from continuum_swr_replay.analysis.regression.collinearity import concurvity, vif
from continuum_swr_replay.analysis.regression.constants import REML_GRID_CENTER
from continuum_swr_replay.analysis.regression.design import (
    Design,
    DesignCache,
    build_design,
)
from continuum_swr_replay.analysis.regression.interleaved import InterleavedControl
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.per_response import fit_each_response
from continuum_swr_replay.analysis.regression.pspline import (
    PSplineBasis,
    difference_penalty,
    point_constraint,
)
from continuum_swr_replay.analysis.regression.record import FitRecord, PenaltySet
from continuum_swr_replay.analysis.regression.reml import PenaltyBlock
from continuum_swr_replay.analysis.regression.response_search import (
    select_response_penalties,
)
from continuum_swr_replay.analysis.regression.responses import (
    INITIAL_START,
    INTERLEAVED_SEARCH,
    NESTED_SEARCH,
    PER_RESPONSE_CHOICE,
    POOLED_CHOICE,
    Inactive,
    KeptChunks,
    fit_responses,
)
from continuum_swr_replay.analysis.regression.runtime import float64_kernel, in_float64
from continuum_swr_replay.analysis.regression.support import (
    MIN_UNITS,
    Removed,
    Support,
    binary_support,
    design_support,
)
from continuum_swr_replay.analysis.regression.terms import (
    INTERCEPT,
    Category,
    Slope,
    Smooth,
    term_name,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import WELL_ARMS
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import series_form as sf
from ..series_readings import settings_id
from . import mpfc_rows as mr

__all__ = [
    "ALL_MODELS",
    "BASE",
    "COLLINEARITY_RULE",
    "DayDesign",
    "DayFit",
    "GRID_SUBSET",
    "KERNEL_GRID_S",
    "KERNEL_HALF_WIDTH_S",
    "KERNEL_KNOT_SPACING_S",
    "KIND",
    "KernelColumns",
    "KernelTerm",
    "MODELS",
    "MPFC_WEAK_PRIOR_SD",
    "NULL_SPACE_SUFFIX",
    "MpfcModel",
    "OWN_AXIS_CONSTANT_S",
    "NO_SPIKE",
    "OWN_GRID_S",
    "OWN_KEY",
    "OWN_MAX_LAG_S",
    "OWN_N_BASIS",
    "OwnHistory",
    "OwnHistoryTerm",
    "PreparedDay",
    "RowsAt",
    "SILENT_EPOCH",
    "TERMS",
    "VARIANTS",
    "WELL_COLUMNS",
    "baseline_columns",
    "build_day_design",
    "centered_weights",
    "design_at",
    "design_collinearity",
    "clock_curves",
    "default_settings",
    "fit_day",
    "fit_key",
    "kernel_basis",
    "kernel_columns",
    "kernel_curves",
    "kernel_difference_curves",
    "kernel_key",
    "kernel_pairs",
    "lag_cells",
    "model_of",
    "model_terms",
    "on_base",
    "own_basis",
    "own_history_curves",
    "penalty_eigenbasis",
    "prepare_day",
    "simple_values",
    "start_column_of",
]

#: The family's label in the records and tables (the rate and content
#: series' ``kind``): the outcome is one cell's spikes.
KIND = "mPFC cell"

# --- The axes and bases --------------------------------------------------------

#: The kernel's half-width (s): its lags run over ``[-0.25, 0.25]``
#: (``mpfc_rows.KERNEL_HALF_WIDTH_S``, the rows' margin from excluded time).
KERNEL_HALF_WIDTH_S = mr.KERNEL_HALF_WIDTH_S
#: The kernel's knot spacing (s): 20 intervals over the lags, 23 cubic basis
#: functions, 21 coefficients after the two ends are held at zero; the
#: penalty, chosen by REML, does the smoothing (the reason for the spacing:
#: ``docs/mpfc_series.md``, "The form").
KERNEL_KNOT_SPACING_S = 0.025
#: The kernel's grid (s): every 10 ms from -240 to 240 ms. The ends, where
#: every kernel is zero by construction (no standard error), are not on it.
KERNEL_GRID_S: np.ndarray = np.round(np.arange(-24, 25) * 0.01, 10)


def lag_cells() -> tuple[np.ndarray, np.ndarray]:
    """The kernel's reading grid as cells (s).

    Returns
    -------
    points : np.ndarray, shape (n_points,)
        :data:`KERNEL_GRID_S`.
    edges : np.ndarray, shape (n_points + 1,)
        The middles between the points, and +/- the kernel's half-width at
        the two ends.
    """
    points = KERNEL_GRID_S
    h = KERNEL_HALF_WIDTH_S
    edges = np.concatenate([[-h], (points[:-1] + points[1:]) / 2, [h]])
    return points, edges


#: The own history's longest lag (s): a spike more than 150 ms before a row
#: has no effect in the model (``mpfc_rows.OWN_HISTORY_REACH_S``, the reach
#: of the lead-in the day stores).
OWN_MAX_LAG_S = mr.OWN_HISTORY_REACH_S
#: The constant ``c`` of the own history's log axis ``log(lag + c)`` (s): one
#: row (the rate history's form, whose constant is one of its bins).
OWN_AXIS_CONSTANT_S = 0.002
#: The own history's basis functions over ``[log(2 ms + c), log(150 ms + c)]``
#: before the zero at :data:`OWN_MAX_LAG_S` (9 coefficients after it; the
#: author's number).
OWN_N_BASIS = 10
#: The own history's grid (s): the lags of the rows, 2 to 148 ms (the curve
#: is zero at 150 ms by construction).
OWN_GRID_S: np.ndarray = np.round(np.arange(1, 75) * 0.002, 10)
#: How far the row steps of a day may differ from their median (relative):
#: the own history's lags are counted in rows of one length.
_STEP_TOLERANCE = 0.01

#: The start column of each event set (``mpfc_rows``): ``E_swr@lfp`` is
#: placed at each event's matched ripple start.
_START_COLUMN = {"E_swr@lfp": "lfp_start_s"}
#: The weights of a weighted kernel (``mpfc_rows.nonlocal_event_sets``).
WEIGHTS: tuple[str, ...] = ("cur", "len", "rew")


def start_column_of(event_set: str) -> str:
    """The column of an event set's events that a kernel's lags are measured
    from: ``lfp_start_s`` for ``E_swr@lfp``, ``event_start_s`` otherwise."""
    return _START_COLUMN.get(event_set, "event_start_s")


def kernel_basis() -> tuple[PSplineBasis, np.ndarray, np.ndarray]:
    """The kernel's basis, its constraint and its penalty.

    Returns
    -------
    basis : PSplineBasis
        Cubic, knots every :data:`KERNEL_KNOT_SPACING_S` over
        ``[-KERNEL_HALF_WIDTH_S, KERNEL_HALF_WIDTH_S]``.
    Z : np.ndarray, shape (n_basis, n_basis - 2)
        Orthonormal; ``B Z`` is zero at both ends.
    S : np.ndarray, shape (n_basis - 2, n_basis - 2)
        ``Z' D2' D2 Z``, full rank.
    """
    h = KERNEL_HALF_WIDTH_S
    basis = PSplineBasis.from_spacing(-h, h, KERNEL_KNOT_SPACING_S)
    ends = basis.design(np.array([-h, h]))
    Q, _ = np.linalg.qr(ends.T, mode="complete")
    Z = Q[:, 2:]
    return basis, Z, Z.T @ difference_penalty(basis.n_basis, 2) @ Z


def penalty_eigenbasis(S: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """A curve's penalty in its eigenbasis: the coordinates in which the
    penalty is diagonal, its null space first.

    Parameters
    ----------
    S : np.ndarray, shape (q, q)
        Symmetric positive semi-definite.

    Returns
    -------
    V : np.ndarray, shape (q, q)
        Orthonormal eigenvectors of ``S`` in increasing eigenvalue, the null
        space's first (``regression.reml.PenaltyBlock``); each column's entry
        of largest magnitude is positive, so the signs do not depend on the
        eigensolver.
    eigenvalues : np.ndarray, shape (q,)
        ``V' S V``'s diagonal, the null space's exactly zero.
    n_null : int
        The null space's dimension.
    """
    block = PenaltyBlock(np.arange(S.shape[0]), S)
    V = block.eigenvectors.copy()
    flip = V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])] < 0
    V[:, flip] *= -1.0
    return V, block.eigenvalues.copy(), S.shape[0] - block.rank


def own_basis() -> tuple[PSplineBasis, np.ndarray, np.ndarray]:
    """The own history's basis on ``log(lag + c)``, its constraint (zero at
    :data:`OWN_MAX_LAG_S`) in the eigenbasis of its penalty, and that penalty.

    With ``Z0`` the constraint (orthonormal, :func:`point_constraint`) and
    ``V`` the eigenvectors of ``Z0' D2' D2 Z0`` (:func:`penalty_eigenbasis`),
    the constraint is ``Z = Z0 V`` (orthonormal) and the penalty
    ``Z' D2' D2 Z`` is diagonal: the first coefficient is the null space's,
    the straight line on the log axis through zero at
    :data:`OWN_MAX_LAG_S` (eigenvalue 0), the others the penalized
    directions. The line's coefficient has the weak prior
    (:func:`build_day_design`).

    Returns
    -------
    basis : PSplineBasis
    Z : np.ndarray, shape (OWN_N_BASIS, OWN_N_BASIS - 1)
    S : np.ndarray, shape (OWN_N_BASIS - 1, OWN_N_BASIS - 1)
        Diagonal, ``S[0, 0]`` zero.
    """
    c = OWN_AXIS_CONSTANT_S
    lo, hi = np.log(0.002 + c), np.log(OWN_MAX_LAG_S + c)
    basis = PSplineBasis(float(lo), float(hi), OWN_N_BASIS)
    Z0 = point_constraint(basis, float(hi))
    V, eigenvalues, _ = penalty_eigenbasis(
        Z0.T @ difference_penalty(OWN_N_BASIS, 2) @ Z0
    )
    return basis, Z0 @ V, np.diag(eigenvalues)


# --- The terms ---------------------------------------------------------------------


@dataclass(frozen=True)
class KernelTerm:
    """A kernel on an event set, optionally weighted.

    Attributes
    ----------
    event_set : str
        One of ``mpfc_rows.EVENT_SETS``.
    weight : str or None
        One of :data:`WEIGHTS`; None for the unweighted kernel.
    """

    event_set: str
    weight: str | None = None

    def __post_init__(self) -> None:
        if self.event_set not in mr.EVENT_SETS:
            raise ValueError(f"event set must be one of {mr.EVENT_SETS}")
        if self.weight is not None and self.weight not in WEIGHTS:
            raise ValueError(f"weight must be one of {WEIGHTS}")

    @property
    def name(self) -> str:
        """The design name: ``k(<set>)`` or ``k(<set>:<weight>)``."""
        inner = (
            self.event_set if self.weight is None else f"{self.event_set}:{self.weight}"
        )
        return f"k({inner})"

    @property
    def start_column(self) -> str:
        """The events' column the lags are measured from
        (:func:`start_column_of`)."""
        return start_column_of(self.event_set)


@dataclass(frozen=True)
class OwnHistoryTerm:
    """The cell's own spike history (each cell's own columns)."""

    @property
    def name(self) -> str:
        """The design name."""
        return "h(own_spikes)"


#: The term keys (mgcv notation), one constant each.
SESSION_KEY = "session"
ARRIVAL_KEY = "s(t_arr)"
REWARD_KEY = "rew"
REWARD_EFFECT_KEY = "s(t_arr, by = rew)"
LEAVING_KEY = "s(t_leave)"
WELL_KEY = "well"
OWN_KEY = "s(lag, by = own_spikes)"


def kernel_key(event_set: str, weight: str | None = None) -> str:
    """A kernel's term key: ``s(lag, by = <set>)`` or ``s(lag, by = <set>:<m>)``."""
    return f"s(lag, by = {event_set}{'' if weight is None else ':' + weight})"


# A copy of the rate series' well coding: it is to come from the shared
# definitions, ``series_form.well_columns`` and ``series_form.well_terms``.
#: Each well's 0/1 column (1 on the rows of a visit at that well); each is a
#: level of the well term: the rate series' coding (``rate.models``'s
#: ``WELL_COLUMNS``) of the shared covariate ``series_form.WELL``.
WELLS: tuple[int, ...] = tuple(WELL_ARMS)
WELL_COLUMNS: dict[int, str] = {w: f"at_well_{w}" for w in WELLS}

#: The mPFC series' prior SD of every coefficient with the weak prior: ``rew``,
#: each well's level and each curve's direction that no smoothness penalty
#: touches (the straight line of the own history and of each clock curve). The
#: project lead's decision (plan row M27, option 1 of 2026-12-03 03:41: "a weak
#: prior on every direction that no smoothness penalty touches, plus reward and
#: wells, with one SD"); 3 is the working value, pending the comparison of 2, 3
#: and 4 on the simulated day with the real cells' rates. The rate and content
#: series keep ``series_form.WEAK_PRIOR_SD`` (2) for their simple coefficients
#: and have no prior on their curves' null spaces.
MPFC_WEAK_PRIOR_SD = 3.0


def default_settings() -> sf.VisitRateSettings:
    """The mPFC series' default settings: ``series_form.VisitRateSettings``
    with ``weak_prior_sd`` at :data:`MPFC_WEAK_PRIOR_SD`, the one knob of the
    weak prior (``settings.weak_log_penalty``)."""
    return sf.VisitRateSettings(weak_prior_sd=MPFC_WEAK_PRIOR_SD)


#: The suffix of the name of a curve's block on its penalty's null space.
NULL_SPACE_SUFFIX = " null space"

#: ``rew`` as the ``by`` of the reward-effect curve (not a term).
_REW = Category(sf.REWARD, (0, 1), 0, "none")
#: The log penalty a curve starts at, before REML chooses its own.
_START_LOG_PENALTY = REML_GRID_CENTER


# A copy of the rate series' clock curve: it is to come from the shared
# definition, ``series_form.clock_smooth``.
def _clock_smooth(clock: str, settings: sf.VisitRateSettings, **by) -> Smooth:
    """A clock's curve on the log axis over the clock's shared basis
    (``series_form.CLOCK_BASES``), at the REML start penalty."""
    lo, hi, n_basis = sf.CLOCK_BASES[clock]
    lo_axis, hi_axis = settings.axis(np.array([lo, hi]))
    return Smooth(
        sf.LOG_CLOCK[clock],
        float(lo_axis),
        float(hi_axis),
        n_basis,
        _START_LOG_PENALTY,
        **by,
    )


def _kernel_definition(event_set: str, weight: str | None = None) -> sf.TermDefinition:
    what = (
        f"a kernel on {event_set}: the sum of a curve over -250 to 250 ms from "
        "each event's start over the events near the row, zero at both ends"
    )
    if weight is not None:
        what += f", each event weighted by its {weight} less the day's mean"
    term = KernelTerm(event_set, weight)
    return sf.TermDefinition(
        kernel_key(event_set, weight),
        what,
        reads=("bin_start_s", "bin_end_s"),
        build=lambda settings: [term],
    )


#: Every term of the series, by its key. A base term builds the shared
#: regression terms (``regression.terms``); a kernel builds a
#: :class:`KernelTerm`, the own history an :class:`OwnHistoryTerm`.
TERMS: dict[str, sf.TermDefinition] = {
    t.key: t
    for t in (
        sf.TermDefinition(
            SESSION_KEY,
            "one baseline for each epoch of the day (the intercept, copied per epoch)",
            build=lambda settings: [],
        ),
        sf.TermDefinition(
            ARRIVAL_KEY,
            "a curve over time since the first poke-in",
            reads=(sf.ARRIVAL,),
            build=lambda settings: [_clock_smooth(sf.ARRIVAL, settings)],
        ),
        sf.TermDefinition(
            REWARD_KEY,
            "this visit's outcome from the pump onset on (one coefficient, the "
            "weak prior)",
            reads=(sf.REWARD,),
            build=lambda settings: [Slope(sf.REWARD, settings.weak_log_penalty)],
        ),
        sf.TermDefinition(
            REWARD_EFFECT_KEY,
            "the reward-effect curve: zero where rew is 0, summing to zero over "
            "the day's rows where rew is 1",
            reads=(sf.ARRIVAL, sf.REWARD),
            build=lambda settings: [
                _clock_smooth(sf.ARRIVAL, settings, by=_REW, levels=(1,))
            ],
        ),
        sf.TermDefinition(
            LEAVING_KEY,
            "a curve over time until the final poke-out",
            reads=(sf.LEAVING,),
            build=lambda settings: [_clock_smooth(sf.LEAVING, settings)],
            descriptive=True,
        ),
        sf.TermDefinition(
            WELL_KEY,
            "one level for each well (the visit's well): a 0/1 column per well, "
            "each with the weak prior and no reference well",
            reads=(sf.WELL,),
            build=lambda settings: [
                Slope(WELL_COLUMNS[w], settings.weak_log_penalty) for w in WELLS
            ],
        ),
        sf.TermDefinition(
            OWN_KEY,
            "the cell's own spikes in the 75 bins before the row on its epoch's time axis, 2 to 150 ms "
            "back: a curve over log(lag + 2 ms), zero at 150 ms (each cell's own "
            "columns)",
            reads=("bin", "bin_start_s", "bin_end_s", sf.UNIT),
            build=lambda settings: [OwnHistoryTerm()],
        ),
        _kernel_definition("E_nonlocal"),
        _kernel_definition("E_swr"),
        _kernel_definition("E_noswr"),
        _kernel_definition("E_lfp"),
        _kernel_definition("E_lfp_only"),
        _kernel_definition("E_swr@lfp"),
        *(
            _kernel_definition(event_set, weight)
            for weight in WEIGHTS
            for event_set in ("E_swr", "E_noswr")
        ),
    )
}


# --- The table of models ---------------------------------------------------------


@dataclass(frozen=True)
class MpfcModel(sf.BaseSeriesModel):
    """One model of the mPFC series (``series_form.BaseSeriesModel``): its
    terms keys of :data:`TERMS`, ``"session"`` first."""

    def known_terms(self) -> Collection[str]:
        return TERMS

    def first_term(self) -> str:
        return SESSION_KEY


_BASE_STEPS = (
    ("B0", SESSION_KEY, "How much does the cell fire in each epoch?"),
    ("B1", ARRIVAL_KEY, "Does its firing change over a visit?"),
    ("B2", REWARD_KEY, "Is it different after a reward?"),
    ("B3", REWARD_EFFECT_KEY, "Does the reward effect change with time since arrival?"),
    ("B4", LEAVING_KEY, "Does it change before leaving?"),
    ("B5", WELL_KEY, "Does it differ between the wells?"),
    ("B6", OWN_KEY, "Does it depend on the cell's own recent spikes?"),
)

#: The full base: the last step of the base.
BASE = "B6"

_SWR, _NOSWR = kernel_key("E_swr"), kernel_key("E_noswr")


def _weighted(weight: str) -> tuple[str, str]:
    return kernel_key("E_swr", weight), kernel_key("E_noswr", weight)


_QUESTIONS = (
    (
        "Q-event",
        (kernel_key("E_nonlocal"),),
        "Does activity change around a non-local event?",
        BASE,
    ),
    ("Q-kinds", (_SWR, _NOSWR), "Do the two kinds differ?", BASE),
    (
        "Q-lfp",
        (kernel_key("E_lfp"),),
        "The comparison: only the SWRs the LFP detects",
        BASE,
    ),
    (
        "Q-control",
        (_NOSWR,),
        "The control: a No SWR event with every LFP SWR in the model",
        "Q-lfp",
    ),
    (
        "Q-lfp-only",
        (kernel_key("E_lfp_only"),),
        "Does an SWR with no non-local event change activity?",
        "Q-kinds",
    ),
    (
        "Q-lfp-start",
        (kernel_key("E_swr@lfp"), _NOSWR),
        "Is the non-local event's start a better alignment than its ripple's start?",
        BASE,
    ),
    (
        "Q-content",
        _weighted("cur"),
        "Does the response depend on whether the event represents the current arm?",
        "Q-kinds",
    ),
    (
        "Q-length",
        _weighted("len"),
        "Does it depend on the event's length?",
        "Q-kinds",
    ),
    (
        "Q-reward",
        _weighted("rew"),
        "Does it depend on reward on this visit?",
        "Q-kinds",
    ),
)

#: The joint model: Q-kinds and the terms of Q-lfp-only, Q-content, Q-length
#: and Q-reward.
_JOINT_OF = ("Q-lfp-only", "Q-content", "Q-length", "Q-reward")


def _series() -> dict[str, MpfcModel]:
    """The table: the base's steps, the questions' models, the joint model."""
    out: dict[str, MpfcModel] = {}
    terms: tuple[str, ...] = ()
    parent = None
    for name, term, question in _BASE_STEPS:
        terms = (*terms, term)
        out[name] = MpfcModel(name, "base", question, terms, parent)
        parent = name
    for name, added, question, of in _QUESTIONS:
        out[name] = MpfcModel(name, "question", question, (*out[of].terms, *added), of)
    joint = list(out["Q-kinds"].terms)
    for name in _JOINT_OF:
        joint += [t for t in out[name].added(out) if t not in joint]
    out["joint"] = MpfcModel(
        "joint",
        "joint",
        "What is each with every other term in the model?",
        tuple(joint),
        "Q-kinds",
    )
    return out


#: The models of the series, by name, in the order of the layers. Every
#: question model and the joint model is on the full base B6.
MODELS: dict[str, MpfcModel] = _series()


def on_base(model: str | MpfcModel, base: Literal["B0", "B5"]) -> MpfcModel:
    """A question's or the joint model with another base in place of B6.

    Parameters
    ----------
    model : str or MpfcModel
        A model of :data:`MODELS` of layer ``"question"`` or ``"joint"``.
    base : {"B0", "B5"}
        The base: the session baselines only, or the visit terms without the
        own history.

    Returns
    -------
    MpfcModel
        Named ``"<model> on <base>"``: the base's terms and the terms the
        model adds to B6; its parent the base, or its parent on the same base.
    """
    spec = model if isinstance(model, MpfcModel) else MODELS[model]
    if spec.layer == "base":
        raise ValueError(f"{spec.name} is a step of the base")
    if base not in ("B0", "B5"):
        raise ValueError(f"base must be B0 or B5: {base!r}")
    full = set(MODELS[BASE].terms)
    added = tuple(t for t in spec.terms if t not in full)
    parent = base if spec.parent == BASE else f"{spec.parent} on {base}"
    return MpfcModel(
        f"{spec.name} on {base}",
        spec.layer,
        spec.question,
        (*MODELS[base].terms, *added),
        parent,
    )


#: The variants that are fitted: every question model and the joint model on
#: the session base B0, and Q-kinds on B5.
VARIANTS: dict[str, MpfcModel] = {
    m.name: m
    for m in (
        *(on_base(name, "B0") for name, s in MODELS.items() if s.layer != "base"),
        on_base("Q-kinds", "B5"),
    )
}


#: Every model that is fitted, by name: :data:`MODELS`, then :data:`VARIANTS`.
ALL_MODELS: dict[str, MpfcModel] = {**MODELS, **VARIANTS}


def model_of(model: str | MpfcModel) -> MpfcModel:
    """A model of :data:`ALL_MODELS` by name, or given whole.

    Raises
    ------
    ValueError
        If the name is in neither table.
    """
    if isinstance(model, MpfcModel):
        return model
    if model not in ALL_MODELS:
        raise ValueError(f"model must be one of {list(ALL_MODELS)}: {model!r}")
    return ALL_MODELS[model]


def model_terms(model: str | MpfcModel, settings: sf.VisitRateSettings) -> list[object]:
    """A model's pieces, in the order of its terms: the shared regression
    terms of the base, :class:`KernelTerm` and :class:`OwnHistoryTerm`."""
    spec = model_of(model)
    return [piece for key in spec.terms for piece in TERMS[key].build(settings)]


# --- A day made ready ---------------------------------------------------------------


@dataclass(frozen=True)
class KernelColumns:
    """A kernel's columns on a day's rows (:func:`kernel_columns`).

    Attributes
    ----------
    values : np.ndarray, shape (n_rows, n_coef)
        Row ``j``'s columns: the sum over the set's events within the
        half-width of ``w_e B(lag) Z`` (``w_e`` 1, or the centered weight).
    reach : np.ndarray, shape (n_rows,)
        The sum of ``w_e`` over those events (their number, unweighted).
    counts : dict
        ``n_events`` (the set's events of the day), ``n_without_start`` and
        ``n_without_weight`` (left out of this kernel), ``n_used``,
        ``n_reaching_a_row``, ``n_pairs`` (row, event pairs), and for a
        weighted kernel ``weight_mean`` (the centering constant).
    """

    values: np.ndarray
    reach: np.ndarray
    counts: dict


def _epoch_slices(rows: pd.DataFrame) -> dict[tuple, slice]:
    """Each epoch's rows, which lie together in time order.

    Raises
    ------
    ValueError
        If an epoch's rows do not lie together or are not in time order.
    """
    sessions, codes = mr.epoch_codes(rows)
    if not codes.size:
        return {}
    same = codes[1:] == codes[:-1]
    starts = np.r_[0, np.flatnonzero(~same) + 1]
    if starts.size != len(sessions):
        seen: set[int] = set()
        for c in codes[starts].tolist():
            if c in seen:
                key = sessions[c]
                raise ValueError(f"the rows of {'/'.join(key)} do not lie together")
            seen.add(c)
    time = rows["bin_start_s"].to_numpy(dtype=float)
    if np.any((np.diff(time) <= 0) & same):
        raise ValueError("an epoch's rows are not in time order")
    stops = np.r_[starts[1:], codes.size]
    return {
        sessions[c]: slice(int(a), int(b))
        for c, a, b in zip(codes[starts].tolist(), starts, stops, strict=True)
    }


def kernel_pairs(
    rows: pd.DataFrame,
    events: pd.DataFrame,
    starts: np.ndarray,
    *,
    slices: Mapping[tuple, slice] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The (row, event) pairs within a kernel's reach: the rows of the event's
    epoch whose center lies strictly within :data:`KERNEL_HALF_WIDTH_S` of
    the event's start. The one rule of which rows an event reaches, read by
    the model's design (:func:`kernel_columns`), the simulation's planted
    truth, the observed rates and the folds' boundary counts.

    Parameters
    ----------
    rows : pd.DataFrame
        The session columns, ``bin_start_s`` and ``bin_end_s``; each epoch's
        rows together, in time order.
    events : pd.DataFrame
        The session columns (each event's epoch).
    starts : np.ndarray, shape (n_events,)
        Each event's start (s); an event with no finite start reaches no
        row.
    slices : mapping of tuple to slice, optional
        Each epoch's rows (``_epoch_slices`` of ``rows``), when the caller
        has them; made from ``rows`` when None.

    Returns
    -------
    row, event : np.ndarray of int, shape (n_pairs,)
        In the order of the epochs' rows, then of the events, then of the
        rows.
    lag : np.ndarray, shape (n_pairs,)
        The row's center less the event's start (s).

    Raises
    ------
    ValueError
        If an epoch's rows do not lie together or are not in time order.
    """
    slices = _epoch_slices(rows) if slices is None else slices
    center = mr.row_centers(rows)
    starts = np.asarray(starts, dtype=float)
    epoch = mr.event_epochs(events, list(slices))
    h = KERNEL_HALF_WIDTH_S
    row_parts, event_parts = [], []
    for k, s in enumerate(slices.values()):
        es = np.flatnonzero((epoch == k) & np.isfinite(starts))
        t = center[s]
        lo = s.start + np.searchsorted(t, starts[es] - h, side="right")
        hi = s.start + np.searchsorted(t, starts[es] + h, side="left")
        width = hi - lo
        within = np.arange(width.sum()) - np.repeat(np.cumsum(width) - width, width)
        row_parts.append(np.repeat(lo, width) + within)
        event_parts.append(np.repeat(es, width))
    if not row_parts:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0)
    row = np.concatenate(row_parts).astype(np.int64)
    event = np.concatenate(event_parts).astype(np.int64)
    return row, event, center[row] - starts[event]


def centered_weights(
    events: pd.DataFrame,
    term: KernelTerm,
    weight_mean: float | None = None,
    *,
    rows: pd.DataFrame | None = None,
    slices: Mapping[tuple, slice] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Each event's ``w_e`` in a kernel: the one rule of a weighted kernel's
    centering, read by the model (:func:`kernel_columns`), the simulation's
    planted truth and the folds' training fits.

    An event is in the kernel when its start (``term.start_column``) is
    finite and, for a weighted kernel, its weight too. Unweighted, ``w_e`` is
    1. Weighted, ``w_e`` is the weight less the centering constant: the mean
    of the weight over the events in the kernel that reach at least one of
    ``rows`` (:func:`kernel_pairs`: the events the kernel's columns on those
    rows are built from), or ``weight_mean``; every ``w_e`` is 0 when the
    weights in the kernel are all equal, when no event is in it, or when the
    constant is not finite.

    Parameters
    ----------
    events : pd.DataFrame
        The set's events: the session columns, the term's start column and,
        for a weighted kernel, its weight.
    term : KernelTerm
    weight_mean : float, optional
        The centering constant, given.
    rows : pd.DataFrame, optional
        The rows the kernel is built on (``kernel_pairs``' columns); needed
        for a weighted kernel without ``weight_mean``.
    slices : mapping of tuple to slice, optional
        Each epoch's rows of ``rows``, when the caller has them.

    Returns
    -------
    weight : np.ndarray, shape (n_events,)
        ``w_e``; 0 for an event not in the kernel.
    use : np.ndarray of bool, shape (n_events,)
        The events in the kernel.
    mean : float
        The centering constant (NaN unweighted, and with no event to take a
        mean over).

    Raises
    ------
    ValueError
        For a weighted kernel with neither ``weight_mean`` nor ``rows``.
    """
    start = events[term.start_column].to_numpy(dtype=float)
    use = np.isfinite(start)
    if term.weight is None:
        return np.where(use, 1.0, 0.0), use, np.nan
    m = pd.to_numeric(events[term.weight], errors="coerce").to_numpy(dtype=float)
    use &= np.isfinite(m)
    if weight_mean is not None:
        mean = float(weight_mean)
    elif rows is None:
        raise ValueError(
            f"the centering of {term.name} needs the rows it is built on, or its "
            "constant"
        )
    else:
        _, event, _ = kernel_pairs(
            rows, events, np.where(use, start, np.nan), slices=slices
        )
        over = np.zeros(len(events), dtype=bool)
        over[event] = True
        mean = float(np.mean(m[over])) if over.any() else np.nan
    if not use.any() or np.ptp(m[use]) == 0 or not np.isfinite(mean):
        return np.zeros(len(events)), use, mean
    return np.where(use, m - mean, 0.0), use, mean


def kernel_columns(
    rows: pd.DataFrame,
    events: pd.DataFrame,
    term: KernelTerm,
    weight_mean: float | None = None,
    *,
    slices: Mapping[tuple, slice] | None = None,
) -> KernelColumns:
    """A kernel's columns on the rows, built from the (row, event) pairs
    within the half-width: no array of rows by events by basis functions.

    Parameters
    ----------
    rows : pd.DataFrame
        The day's rows (``mpfc_rows.DayRows.rows``): the session columns,
        ``bin_start_s`` and ``bin_end_s``; each epoch's rows together, in time
        order.
    events : pd.DataFrame
        The set's events of the day: the session columns, the term's start
        column and, for a weighted kernel, its weight.
    term : KernelTerm
    weight_mean : float, optional
        A weighted kernel's centering constant, given (the constant of the
        rows a fit was made on, applied unchanged to other rows); None: the
        mean of the weight over the events with a start and a weight that
        reach at least one of ``rows`` (:func:`centered_weights`). Not read
        for an unweighted kernel.
    slices : mapping of tuple to slice, optional
        Each epoch's rows, when the caller has them (:func:`kernel_pairs`).

    Returns
    -------
    KernelColumns
    """
    require_columns(rows, [*SESSION_COLUMNS, "bin_start_s", "bin_end_s"], "the rows")
    needed = [*SESSION_COLUMNS, term.start_column]
    if term.weight is not None:
        needed.append(term.weight)
    require_columns(events, needed, f"the events of {term.event_set}")
    basis, Z, _ = kernel_basis()
    n = len(rows)
    start = events[term.start_column].to_numpy(dtype=float)
    has_start = np.isfinite(start)
    weight, use, mean = centered_weights(
        events, term, weight_mean, rows=rows, slices=slices
    )
    counts: dict = {
        "n_events": int(len(events)),
        "n_without_start": int((~has_start).sum()),
        "n_without_weight": int((has_start & ~use).sum()),
    }
    if term.weight is not None:
        counts["weight_mean"] = mean
    counts["n_used"] = int(use.sum())
    row, event, lag = kernel_pairs(
        rows, events, np.where(use, start, np.nan), slices=slices
    )
    values = np.asarray(basis.sparse_design(lag) @ Z) * weight[event][:, None]
    out = np.column_stack(
        [np.bincount(row, weights=values[:, b], minlength=n) for b in range(Z.shape[1])]
    )
    reach = np.bincount(row, weights=weight[event], minlength=n)
    counts["n_reaching_a_row"] = int(np.unique(event).size)
    counts["n_pairs"] = int(row.size)
    return KernelColumns(out, reach, counts)


class OwnHistory:
    """Each cell's own-history columns on a day's rows, made on the device
    for a chunk of cells at a time (the ``own_block`` of ``responses``).

    The history support of an epoch is its rows and its lead-in bins
    (``mpfc_rows.lead_in_bins``), laid out in time order, the epochs in the
    order of the rows. A run is a stretch of support bins of consecutive bins
    of one epoch. Row ``j`` (at support position ``p``) of cell ``b``'s block
    is ``sum_k y_b[p - k] G[k]`` over the lags ``k`` = 1 to ``K`` bins (``K``
    bins of length ``step`` span :data:`OWN_MAX_LAG_S`) with position ``p -
    k`` in ``p``'s run: the cell's spikes in the ``K`` bins of the epoch's
    time axis before the row, whatever those bins are (rows of the same piece
    or of another, or lead-in bins), and never a bin before the epoch's first
    (where the run starts). ``G[k]`` is the own basis at ``log(k step + c)``
    times its constraint. The support must hold, for every row at bin ``t``,
    the bins ``max(0, t - K)`` to ``t - 1``.

    The columns of a row do not depend on which other rows are rows: a row
    that is not among them is a lead-in bin with its counts
    (``mpfc_rows.keep_rows``), so the rows of a fold read the day's spikes
    (:meth:`columns` at any rows).

    Parameters
    ----------
    rows : pd.DataFrame
        The rows (session columns, ``bin``, ``bin_start_s``, ``bin_end_s``,
        ``well_visit_id``), each epoch's together in time order.
    counts : np.ndarray, shape (n_rows, n_cells)
        The spike counts on the rows.
    lead_in : pd.DataFrame
        The lead-in bins (``mpfc_rows.LEAD_IN_COLUMNS``), any order; none a
        row.
    lead_in_counts : np.ndarray, shape (n_lead_in, n_cells)
        The spike counts on the lead-in bins.

    Attributes
    ----------
    step : float
        The rows' median length (s).
    n_lags : int
        ``K``.
    row_position, lead_in_position : np.ndarray of int, shape (n_rows,), (n_lead_in,)
        Each row's and lead-in bin's position in the support.
    reach : np.ndarray of int32, shape (n_support,)
        Each support position's distance from its run's first position: lag
        ``k`` is read at position ``p`` when ``k <= reach[p]``.
    piece : np.ndarray of int, shape (n_rows,)
        Each row's piece among the rows (a run of rows of consecutive bins of
        one epoch and visit), for the readers of the rows' residuals.

    Raises
    ------
    ValueError
        If the rows' or the lead-in bins' lengths differ from the rows'
        median by more than 1 %, a lead-in bin is a row or listed twice, or a
        row's ``K`` bins before it (from the epoch's first bin) are not all in
        the support.
    """

    def __init__(
        self,
        rows: pd.DataFrame,
        counts: np.ndarray,
        lead_in: pd.DataFrame,
        lead_in_counts: np.ndarray,
    ) -> None:
        require_columns(
            rows,
            [*SESSION_COLUMNS, "bin", "bin_start_s", "bin_end_s", sf.UNIT],
            "the rows",
        )
        require_columns(lead_in, list(mr.LEAD_IN_COLUMNS), "the lead-in")
        counts = np.asarray(counts)
        lead_in_counts = np.asarray(lead_in_counts)
        if counts.ndim != 2 or counts.shape[0] != len(rows):
            raise ValueError(f"counts of shape {counts.shape} for {len(rows)} rows")
        if lead_in_counts.shape != (len(lead_in), counts.shape[1]):
            raise ValueError(
                f"lead-in counts of shape {lead_in_counts.shape} for "
                f"{len(lead_in)} bins and {counts.shape[1]} cells"
            )
        self.counts = counts
        self.lead_in_counts = lead_in_counts
        self.n_rows = len(rows)
        length = (rows["bin_end_s"] - rows["bin_start_s"]).to_numpy(dtype=float)
        step = float(np.median(length)) if length.size else 0.002
        lead_length = (lead_in["bin_end_s"] - lead_in["bin_start_s"]).to_numpy(
            dtype=float
        )
        for what, lengths in (("rows", length), ("lead-in bins", lead_length)):
            if np.any(np.abs(lengths - step) > _STEP_TOLERANCE * step):
                raise ValueError(
                    f"the {what} are not of the rows' length: the lags need one step"
                )
        self.step = step
        self.n_lags = int(np.floor(OWN_MAX_LAG_S / step + 1e-9))
        basis, Z, _ = own_basis()
        lags = np.arange(1, self.n_lags + 1) * step
        self.G = basis.design(np.log(lags + OWN_AXIS_CONSTANT_S)) @ Z
        self.q = Z.shape[1]
        # the support in time order: by epoch (in the order of the rows) and bin
        keys = pd.concat(
            [rows[list(SESSION_COLUMNS)], lead_in[list(SESSION_COLUMNS)]],
            ignore_index=True,
        )
        _, epoch = mr.epoch_codes(keys)
        bins = np.r_[
            rows["bin"].to_numpy(dtype=np.int64),
            lead_in["bin"].to_numpy(dtype=np.int64),
        ]
        order = np.lexsort((bins, epoch))
        epoch_s, bins_s = epoch[order], bins[order]
        same = (epoch_s[1:] == epoch_s[:-1]) & (bins_s[1:] == bins_s[:-1])
        if same.any():
            raise ValueError("a bin of the support is listed twice (a row or lead-in)")
        position = np.empty(order.size, dtype=np.int64)
        position[order] = np.arange(order.size)
        self.row_position = position[: self.n_rows]
        self.lead_in_position = position[self.n_rows :]
        self.n_support = int(order.size)
        new_run = np.ones(order.size, dtype=bool)
        new_run[1:] = (epoch_s[1:] != epoch_s[:-1]) | (bins_s[1:] != bins_s[:-1] + 1)
        index = np.arange(order.size)
        run_start = np.maximum.accumulate(np.where(new_run, index, 0))
        self.reach = (index - run_start).astype(np.int32)
        row_bins = bins[: self.n_rows]
        short = self.reach[self.row_position] < np.minimum(self.n_lags, row_bins)
        if short.any():
            j = int(np.flatnonzero(short)[0])
            raise ValueError(
                f"{int(short.sum())} rows lack some of the {self.n_lags} bins before "
                f"them in the history support (the first: bin {int(row_bins[j])} of "
                f"{'/'.join(map(str, keys.iloc[j]))}): the day's lead-in is missing"
            )
        # the pieces of the rows: a new piece where the epoch, the visit or
        # the bin's succession breaks
        visit = rows[sf.UNIT].to_numpy(dtype=np.int64)
        row_epoch = epoch[: self.n_rows]
        new = np.ones(self.n_rows, dtype=bool)
        new[1:] = (
            (row_epoch[1:] != row_epoch[:-1])
            | (visit[1:] != visit[:-1])
            | (row_bins[1:] != row_bins[:-1] + 1)
        )
        self.piece = np.cumsum(new) - 1
        self._zero: np.ndarray | None = None

    def _read(self) -> np.ndarray:
        """True at a support position that some row's history reads, shape
        ``(n_support,)``: a later row of its run within ``K`` positions."""
        rows = np.sort(self.row_position)
        index = np.arange(self.n_support)
        after = np.searchsorted(rows, index, side="right")
        has = after < rows.size
        nxt = rows[np.minimum(after, rows.size - 1)] if rows.size else index
        gap = nxt - index
        return has & (gap <= self.n_lags) & (gap <= self.reach[nxt])

    def zero_on_every_row(self) -> np.ndarray:
        """True for a cell whose own columns are zero on every row: no spike
        in a support bin some row's history reads, shape ``(n_cells,)``
        (computed once)."""
        if self._zero is None:
            read = self._read()
            fires = (self.counts[read[self.row_position]] > 0).any(axis=0) | (
                self.lead_in_counts[read[self.lead_in_position]] > 0
            ).any(axis=0)
            self._zero = ~fires
            self._zero.flags.writeable = False
        return self._zero

    def support_counts(self, indices: np.ndarray) -> np.ndarray:
        """The cells' counts on the support in time order, shape ``(k,
        n_support)``, in the counts' integer type (cells ``indices``)."""
        indices = np.asarray(indices, dtype=int)
        dtype = np.result_type(self.counts.dtype, self.lead_in_counts.dtype)
        y = np.empty((indices.size, self.n_support), dtype=dtype)
        y[:, self.row_position] = self.counts[:, indices].T
        y[:, self.lead_in_position] = self.lead_in_counts[:, indices].T
        if not np.issubdtype(y.dtype, np.integer):
            y = y.astype(float)
        return y

    def columns(self, cell: int, at: np.ndarray | None = None) -> np.ndarray:
        """One cell's own columns on the host, shape ``(n_at, q)``: the
        device's block of that cell (:meth:`__call__`) at the rows ``at``
        (positions among the rows; every row when None), brought back."""
        return np.asarray(self(np.array([cell]), at)[0])

    @in_float64
    def __call__(self, indices: np.ndarray, at: np.ndarray | None = None) -> jax.Array:
        """The own columns of the cells ``indices`` (int, shape ``(k,)``) at
        the rows ``at`` (positions among the rows, shape ``(n_at,)``; every
        row when None), made on the device, shape ``(k, n_at, q)``, float64
        (:func:`_own_history_block`). Only the cells' counts on the support
        (``(k, n_support)``, in their integer type), the support's reach
        (``(n_support,)``, int32) and the rows' positions (``(n_at,)``, int32)
        are uploaded; the block is computed at those rows only."""
        position = (
            self.row_position
            if at is None
            else self.row_position[np.asarray(at, dtype=np.int64)]
        )
        return _own_history_block(
            self.support_counts(indices),
            self.reach,
            position.astype(np.int32),
            self.G,
        )


@float64_kernel
def _own_history_block(
    counts: jax.Array, reach: jax.Array, rows: jax.Array, G: jax.Array
) -> jax.Array:
    """The own-history columns of ``k`` cells at some positions of the
    history support, a causal filter over the support's runs.

    Row ``j`` (at position ``p = rows[j]``) of cell ``b`` is ``sum_k counts[b,
    p - k] G[k - 1]`` over the lags ``k`` = 1 to ``K`` with ``k <= reach[p]``:
    the runs are stretches of consecutive bins, so position ``p - k`` is the
    bin ``k`` bins before ``p``'s exactly when ``k`` is at most ``reach[p]``.
    A lag beyond that adds an exact zero, so no spike reaches across a gap in
    the support or an epoch's start. The lags are added from ``K`` down to 1,
    the order of the sources' bins.

    The filter is written over the whole support (the ``K`` terms one sum of
    elementwise products of shifted counts) and gathered at ``rows`` in the
    same program; XLA fuses the filter into the gather, so only the rows'
    values are computed and no ``(k, n_support, q)`` array is made. The arrays
    made are the counts preceded by ``K`` zeros in their own type, shape ``(k,
    n_support + K)``, and the output. XLA's CPU compiler, measured (2026-12-03,
    4 cells, 120,000 support bins, 100,000 rows): 0.48 MB of temporaries for a
    28.8 MB output (``test_the_own_blocks_program_holds_no_array_larger_than_its_output``);
    the same filter written as 75 gathers of the rows kept a second
    output-sized buffer (30.4 MB). The GPU compiler's fusion is not measured.

    Parameters
    ----------
    counts : jax.Array, shape (k, n_support)
        The cells' counts on the support in time order (integer or float64).
    reach : jax.Array, shape (n_support,)
        Each position's distance from its run's first position, int.
    rows : jax.Array, shape (n_rows,)
        The positions of the rows wanted, int.
    G : jax.Array, shape (K, q)
        The own basis at lags 1 to ``K`` bins times its constraint.

    Returns
    -------
    jax.Array, shape (k, n_rows, q)
    """
    K = G.shape[0]
    n = counts.shape[1]
    padded = jnp.pad(counts, ((0, 0), (K, 0)))
    out = jnp.zeros((*counts.shape, G.shape[1]))
    for lag in range(K, 0, -1):
        y = padded[:, K - lag : K - lag + n].astype(jnp.float64)
        earlier = jnp.where(reach >= lag, y, 0.0)
        out = out + earlier[:, :, None] * G[lag - 1]
    return jnp.take(out, rows, axis=1)


def _with_columns(rows: pd.DataFrame, settings: sf.VisitRateSettings) -> pd.DataFrame:
    """The rows with the clocks on the log axis, each well's 0/1 column and
    the offset's row length."""
    out = rows.reset_index(drop=True).copy()
    for clock, column in sf.LOG_CLOCK.items():
        out[column] = settings.axis(out[clock].to_numpy(dtype=float))
    well = out[sf.WELL].to_numpy(dtype=float)
    for w, column in WELL_COLUMNS.items():
        out[column] = (well == w).astype(float)
    return out


def _sessions(rows: pd.DataFrame) -> tuple[list[tuple], np.ndarray, dict]:
    """The epochs of the rows in the order of their rows, each row's place
    among them, shape ``(n_rows,)``, and each epoch's rows
    (:func:`_epoch_slices`)."""
    slices = _epoch_slices(rows)
    session = np.repeat(
        np.arange(len(slices)), [s.stop - s.start for s in slices.values()]
    )
    return list(slices), session, slices


def _visit_units(rows: pd.DataFrame) -> np.ndarray:
    """Each row's visit as integer codes from 0 (a visit of one epoch)."""
    frame = rows[[*SESSION_COLUMNS, sf.UNIT]].astype(str)
    return pd.factorize(pd.MultiIndex.from_frame(frame))[0].astype(np.int64)


@dataclass
class PreparedDay:
    """What every model of one recording day shares (:func:`prepare_day`).

    Attributes
    ----------
    day : tuple of str
        ``(animal, session_date)``.
    rows : pd.DataFrame
        The day's rows kept (the epochs whose baseline passes the support
        rule), with the log clocks and the wells' columns.
    counts : np.ndarray, shape (n_rows, n_cells)
    cells : pd.DataFrame
        ``mpfc_rows.day_cells``.
    events : dict of str to pd.DataFrame
    sessions : list of tuple
        The epochs kept, in the order of their rows.
    session_index : np.ndarray of int, shape (n_rows,)
    slices : dict of tuple to slice
        Each epoch's rows.
    unit : np.ndarray of int, shape (n_rows,)
        Each row's visit, codes from 0.
    offset : np.ndarray, shape (n_rows,)
        ``log`` of each row's length (s).
    rows_dropped : dict of str to int
        A baseline copy that failed the support rule -> its epoch's rows.
    settings : VisitRateSettings
    lead_in : pd.DataFrame
        The lead-in bins of the epochs kept (``mpfc_rows.DayRows.lead_in``).
    lead_in_counts : np.ndarray, shape (n_lead_in, n_cells)
    cache : DesignCache
        The shared terms' pieces, reused by every model of the day.
    kernels : dict of KernelTerm to KernelColumns
        Each kernel's columns, built once for the day.
    own : OwnHistory or None
        Made when a model first needs it.
    """

    day: tuple[str, str]
    rows: pd.DataFrame
    counts: np.ndarray
    cells: pd.DataFrame
    events: dict[str, pd.DataFrame]
    sessions: list[tuple]
    session_index: np.ndarray
    slices: dict[tuple, slice]
    unit: np.ndarray
    offset: np.ndarray
    rows_dropped: dict[str, int]
    settings: sf.VisitRateSettings
    lead_in: pd.DataFrame
    lead_in_counts: np.ndarray
    cache: DesignCache = field(default_factory=DesignCache)
    kernels: dict = field(default_factory=dict)
    own: OwnHistory | None = None

    def kernel(self, term: KernelTerm) -> KernelColumns:
        """A kernel's columns on the kept rows, built once (a weighted
        kernel centered over the events that reach a kept row)."""
        if term not in self.kernels:
            self.kernels[term] = kernel_columns(
                self.rows, self.events[term.event_set], term, slices=self.slices
            )
        return self.kernels[term]

    def own_history(self) -> OwnHistory:
        """The cells' own history on the kept rows, read from their counts on
        the rows and the lead-in bins, made once."""
        if self.own is None:
            self.own = OwnHistory(
                self.rows, self.counts, self.lead_in, self.lead_in_counts
            )
        return self.own


def _base_design(
    terms: Sequence[object],
    rows: pd.DataFrame,
    sessions: Sequence[tuple],
    cache: DesignCache,
) -> tuple[Design, Design]:
    """The shared regression terms' design on the rows (each epoch's
    baseline copied) and the design of the pooled rows it copies."""
    pooled = build_design(
        list(terms), rows, intercept=True, baseline=(INTERCEPT,), cache=cache
    )
    return pooled.for_sessions(list(sessions)), pooled


def prepare_day(
    day: mr.DayRows,
    settings: sf.VisitRateSettings | None = None,
) -> PreparedDay:
    """A recording day made ready for its models.

    The epochs' baselines (one intercept copy per epoch) are judged by the
    support rule on the design (``support.design_support``, the visits as the
    units): an epoch whose copy fails has too few visits, and its rows and
    lead-in bins leave every model of the day, counted.

    Parameters
    ----------
    day : mpfc_rows.DayRows
    settings : VisitRateSettings, optional
        :func:`default_settings` when None.

    Returns
    -------
    PreparedDay

    Raises
    ------
    ValueError
        If no row is left.
    """
    settings = default_settings() if settings is None else settings
    rows = _with_columns(day.rows, settings)
    counts = np.asarray(day.counts)
    if counts.shape[0] != len(rows):
        raise ValueError(f"counts of shape {counts.shape} for {len(rows)} rows")
    key = mr.day_of(rows)
    sessions, session, slices = _sessions(rows)
    unit = _visit_units(rows)
    design, _ = _base_design([], rows, sessions, DesignCache())
    built = design.build(rows, session=session)
    support = design_support(design, built.X, built.level_rows, unit)
    drop = np.zeros(len(rows), dtype=bool)
    rows_dropped = {}
    for name, entry in support.items():
        if not entry.passes:
            term = design.by_name[name]
            where = built.level_rows[term.level]
            rows_dropped[name] = int(where.sum())
            drop |= where
    if drop.all():
        raise ValueError(f"no row of {'/'.join(key)} is left after the support rule")
    lead_in = day.lead_in.reset_index(drop=True)
    lead_in_counts = np.asarray(day.lead_in_counts)
    if lead_in_counts.shape != (len(lead_in), counts.shape[1]):
        raise ValueError(
            f"lead-in counts of shape {lead_in_counts.shape} for {len(lead_in)} "
            f"bins and {counts.shape[1]} cells"
        )
    if drop.any():
        rows = rows.loc[~drop].reset_index(drop=True)
        counts = counts[~drop]
        sessions, session, slices = _sessions(rows)
        unit = _visit_units(rows)
        kept = mr.event_epochs(lead_in, sessions) >= 0
        lead_in = lead_in.loc[kept].reset_index(drop=True)
        lead_in_counts = lead_in_counts[kept]
    offset = np.log((rows["bin_end_s"] - rows["bin_start_s"]).to_numpy(dtype=float))
    return PreparedDay(
        day=key,
        rows=rows,
        counts=counts,
        cells=day.cells,
        events=day.events,
        sessions=sessions,
        session_index=session,
        slices=slices,
        unit=unit,
        offset=offset,
        rows_dropped=rows_dropped,
        settings=settings,
        lead_in=lead_in,
        lead_in_counts=lead_in_counts,
    )


# --- The design of a day and model ---------------------------------------------------


@dataclass(frozen=True)
class DayDesign:
    """One model's design on one day (:func:`build_day_design`).

    Attributes
    ----------
    model : MpfcModel
    X : np.ndarray, shape (n_rows, p)
        The shared columns: the epochs' baselines, the base terms, the kernels.
        A curve whose penalty has a null space (a clock curve) has its
        columns in the eigenbasis of its penalty (:attr:`rotations`).
    coef_names : tuple of str, length P
        The shared columns' names, then the own columns' (``h(own_spikes).b``).
        A curve's coefficient ``b`` of a curve in :attr:`rotations`, and of
        the own history (:func:`own_basis`), is its coordinate ``b`` in the
        eigenbasis of its penalty, the null space's first.
    n_own : int
        ``q``, the own columns (0 without the own history).
    term_columns : dict of str to np.ndarray
        Term key -> its columns among the ``P`` (``session`` its baselines).
    blocks : tuple of PenaltyBlock
        Over the ``P`` columns, no two on one column: the base's (each weak
        penalty's), each kernel's; for a curve whose penalty has a null space
        (a clock curve, the own history) two, on its coordinates in the
        eigenbasis of its penalty: its penalized directions (the penalty's
        nonzero eigenvalues on the diagonal, chosen by REML) and its null
        space (the identity, held at ``settings.weak_log_penalty``: the weak
        prior).
    block_names : tuple of str
        Each block's design name (a curve, a simple coefficient, a kernel); a
        curve's null space is the curve's name and
        :data:`NULL_SPACE_SUFFIX`.
    block_terms : tuple of str
        Each block's term key.
    log_penalties : np.ndarray, shape (n_blocks,)
        The design's value: a weak prior's, a curve's start.
    held : np.ndarray of bool, shape (n_blocks,)
        The blocks held at their value (the weak priors).
    left_out : dict of str to str
        A term (or a simple coefficient) left out of the day's design -> why.
    support : dict of str to dict
        The support entries of the simple terms, curves and kernels.
    kernel_counts : dict of str to dict
        Each kernel's counts (:class:`KernelColumns`) and the visits with a
        row in its reach (``n_visits_in_reach``).
    base : Design
        The shared regression terms' design with the epochs' copies.
    pooled : Design
        The design of the pooled rows it copies.
    terms_left_out : dict of str to str
        Each term key of the model with a piece in :attr:`left_out` -> the
        first such piece and its reason (``"<name>: <reason>"``), in the
        model's term order: a term with only a part of its pieces is not in
        the fit.
    rotations : dict of str to tuple of np.ndarray
        Each shared curve with its columns in the eigenbasis of its penalty
        (design name) -> its columns among the ``p`` and ``V``
        (:func:`penalty_eigenbasis`, shape ``(q, q)``): its columns are the
        base design's times ``V``. The own history's rotation is in its
        constraint (:func:`own_basis`).
    """

    model: MpfcModel
    X: np.ndarray
    coef_names: tuple[str, ...]
    n_own: int
    term_columns: dict[str, np.ndarray]
    blocks: tuple[PenaltyBlock, ...]
    block_names: tuple[str, ...]
    block_terms: tuple[str, ...]
    log_penalties: np.ndarray
    held: np.ndarray
    left_out: dict[str, str]
    support: dict[str, dict]
    kernel_counts: dict[str, dict]
    base: Design
    pooled: Design
    terms_left_out: dict[str, str] = field(default_factory=dict)
    rotations: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    @property
    def n_shared(self) -> int:
        """``p``, the shared columns."""
        return self.X.shape[1]

    @property
    def n_columns(self) -> int:
        """``P = p + q``."""
        return self.X.shape[1] + self.n_own


def _kernel_support(reach: np.ndarray, unit: np.ndarray, weighted: bool) -> Support:
    """A kernel's support, by visits: unweighted, the visits with a row in
    reach and those with a row out of it; weighted, those with a row of
    summed centered weights below zero and those above."""
    if not weighted:
        return binary_support((reach != 0).astype(float), unit)
    n_low = int(np.unique(unit[reach < 0]).size)
    n_high = int(np.unique(unit[reach > 0]).size)
    passes = min(n_low, n_high) >= MIN_UNITS
    return Support(n_low, n_high, "" if passes else Removed.SUPPORT)


def build_day_design(model: str | MpfcModel, prepared: PreparedDay) -> DayDesign:
    """A model's design on a day made ready (:func:`prepare_day`).

    The shared regression terms are built on the day's rows with each
    epoch's baseline copied (``design.build_design``, ``Design.for_sessions``,
    with the day's ``DesignCache``); the kernels' columns come from the
    day's cache too (:meth:`PreparedDay.kernel`). The support rule reads the
    design: a simple term, a curve or a kernel that fails is left out of the
    day's design and recorded (:attr:`DayDesign.left_out`).

    Returns
    -------
    DayDesign
    """
    spec = model_of(model)
    settings = prepared.settings
    pieces_by_key = {key: TERMS[key].build(settings) for key in spec.terms}
    regression_terms = [
        p
        for key in spec.terms
        for p in pieces_by_key[key]
        if not isinstance(p, KernelTerm | OwnHistoryTerm)
    ]
    base, pooled = _base_design(
        regression_terms, prepared.rows, prepared.sessions, prepared.cache
    )
    built = base.build(
        prepared.rows, session=prepared.session_index, cache=prepared.cache
    )
    if built.missing.any():
        raise ValueError(
            f"{int(built.missing.sum())} rows with a missing value the base reads"
        )
    support = design_support(base, built.X, built.level_rows, prepared.unit)
    key_of_name: dict[str, str] = {}
    for key, pieces in pieces_by_key.items():
        for p in pieces:
            if isinstance(p, KernelTerm | OwnHistoryTerm):
                key_of_name[p.name] = key
            elif getattr(p, "by", None) is not None:
                for level in p.levels:
                    key_of_name[term_name(p, level)] = key
            else:
                key_of_name[term_name(p)] = key
    left_out: dict[str, str] = {}
    keep: list[int] = []
    support_record: dict[str, dict] = {}
    for term in base.terms:
        entry = support.get(term.name)
        if entry is not None:
            support_record[term.name] = entry.record()
        if entry is not None and not entry.passes:
            left_out[term.name] = f"{entry.reason}"
            continue
        keep += term.columns.tolist()
    keep_array = np.array(keep, dtype=int)
    new_of_old = {old: new for new, old in enumerate(keep)}
    columns = [built.X[:, keep_array]]
    coef_names = [base.coef_names[j] for j in keep]
    term_columns: dict[str, list[int]] = {}
    for term in base.terms:
        if term.name in left_out:
            continue
        key = (
            SESSION_KEY
            if base.is_baseline_copy(term) or term.kind == "intercept"
            else (key_of_name[term.name])
        )
        term_columns.setdefault(key, []).extend(new_of_old[j] for j in term.columns)
    blocks: list[PenaltyBlock] = []
    names: list[str] = []
    block_keys: list[str] = []
    rho: list[float] = []
    held: list[bool] = []
    rotations: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def add(cols: np.ndarray, S: np.ndarray, name: str, key: str, start: float):
        """A curve's blocks: one chosen by REML when its penalty is full
        rank; else its penalized directions (REML) and its null space (the
        weak prior, held), with ``S`` diagonal, the null space first."""
        n_null = int(np.sum(np.diag(S) == 0.0))
        if n_null:
            blocks.append(PenaltyBlock(cols[:n_null], np.eye(n_null)))
            names.append(name + NULL_SPACE_SUFFIX)
            block_keys.append(key)
            rho.append(settings.weak_log_penalty)
            held.append(True)
        blocks.append(PenaltyBlock(cols[n_null:], S[n_null:, n_null:]))
        names.append(name)
        block_keys.append(key)
        rho.append(start)
        held.append(False)

    for term in base.terms:
        if term.block is None or term.name in left_out:
            continue
        block = base.blocks[term.block]
        cols = np.array([new_of_old[j] for j in term.columns])
        if term.kind in ("smooth", "lag"):
            V, eigenvalues, n_null = penalty_eigenbasis(block.S)
            S = block.S
            if n_null:
                rotations[term.name] = (cols, V)
                S = np.diag(eigenvalues)
            add(cols, S, term.name, key_of_name[term.name], _START_LOG_PENALTY)
            continue
        blocks.append(PenaltyBlock(cols, block.S))
        names.append(term.name)
        block_keys.append(key_of_name[term.name])
        rho.append(float(base.log_penalties[term.block]))
        held.append(True)
    start = len(keep)
    kernel_counts: dict[str, dict] = {}
    _, _, S_kernel = kernel_basis()
    own = False
    for key in spec.terms:
        for p in pieces_by_key[key]:
            if isinstance(p, OwnHistoryTerm):
                own = True
            if not isinstance(p, KernelTerm):
                continue
            kc = prepared.kernel(p)
            entry = _kernel_support(kc.reach, prepared.unit, p.weight is not None)
            support_record[p.name] = entry.record()
            kernel_counts[p.name] = {
                **kc.counts,
                "n_visits_in_reach": int(np.unique(prepared.unit[kc.reach != 0]).size),
            }
            if not entry.passes:
                left_out[p.name] = f"{entry.reason}"
                continue
            q = kc.values.shape[1]
            cols = np.arange(start, start + q)
            columns.append(kc.values)
            coef_names += [f"{p.name}.{b}" for b in range(q)]
            term_columns[key] = cols.tolist()
            blocks.append(PenaltyBlock(cols, S_kernel))
            names.append(p.name)
            block_keys.append(key)
            rho.append(_START_LOG_PENALTY)
            held.append(False)
            start += q
    n_own = 0
    if own:
        _, _, S_own = own_basis()
        n_own = S_own.shape[0]
        cols = np.arange(start, start + n_own)
        coef_names += [f"{OwnHistoryTerm().name}.{b}" for b in range(n_own)]
        term_columns[OWN_KEY] = cols.tolist()
        add(cols, S_own, OwnHistoryTerm().name, OWN_KEY, _START_LOG_PENALTY)
    by_key: dict[str, str] = {}
    for name, reason in left_out.items():
        by_key.setdefault(key_of_name.get(name, SESSION_KEY), f"{name}: {reason}")
    X = np.concatenate(columns, axis=1)
    for cols, V in rotations.values():
        X[:, cols] = X[:, cols] @ V
    return DayDesign(
        model=spec,
        X=X,
        coef_names=tuple(coef_names),
        n_own=n_own,
        term_columns={k: np.asarray(v, dtype=int) for k, v in term_columns.items()},
        blocks=tuple(blocks),
        block_names=tuple(names),
        block_terms=tuple(block_keys),
        log_penalties=np.asarray(rho, dtype=float),
        held=np.asarray(held, dtype=bool),
        left_out=left_out,
        support=support_record,
        kernel_counts=kernel_counts,
        base=base,
        pooled=pooled,
        terms_left_out={k: by_key[k] for k in spec.terms if k in by_key},
        rotations=rotations,
    )


#: How :func:`design_collinearity` measures, as each record of a measured fit
#: says (``model_settings["collinearity_rule"]``).
COLLINEARITY_RULE = (
    "the day's shared design at unit weights (mgcv's concurvity), once per day "
    "and model: each epoch's baseline projected out first; the own history, "
    "each cell's own columns, not measured; 'observed', which reads a cell's "
    "coefficients, not computed"
)


#: The rows of a day's design taken at once by :func:`design_collinearity`.
_COLLINEARITY_CHUNK = 65536


def design_collinearity(design: DayDesign) -> dict[str, dict]:
    """How well the other terms of a day's design explain each term, once for
    the day and model (the cells share the design).

    The measures are ``regression.collinearity.concurvity``'s on the shared
    columns at unit weights (mgcv's ``concurvity(fit, full = TRUE)``, which
    reads the unweighted model matrix), each epoch's baseline projected out
    first. They depend on the design only through ``X' X``, so they are
    computed from the ``R`` of a QR of the day's rows taken a chunk of rows at
    a time (``p`` rows, ``R' R = X' X``) rather than from a copy of the rows.
    The record of the rate and content series weights the
    design by each unit's fitted information; here one measure serves every
    cell of the day.

    Parameters
    ----------
    design : DayDesign
        With its shared design matrix (a stored fit's has none).

    Returns
    -------
    dict
        ``"terms"``: term key -> ``{"r2", "vif"}`` for a term of one column,
        else ``{"observed", "worst", "estimate"}`` with ``observed`` NaN (it
        reads a cell's coefficients); a term that does not vary beyond the
        baselines has NaN and ``"not_measured"``
        (``regression.collinearity.term_collinearity``'s form). Every shared
        term but the baselines; not the own history.
        ``"pairs"``: each weighted kernel's key -> the unweighted kernel of
        its set and each other weighted kernel of its set in the design ->
        ``{"worst", "estimate"}``, how much that one term alone explains it
        after the baselines.

    Raises
    ------
    ValueError
        If the design has no row.
    """
    X = design.X
    if X.shape[0] == 0:
        raise ValueError("the design has no row (a stored fit): build it again")
    root = np.zeros((0, X.shape[1]))
    size = np.zeros(X.shape[1])
    for start in range(0, X.shape[0], _COLLINEARITY_CHUNK):
        part = np.asarray(X[start : start + _COLLINEARITY_CHUNK], dtype=np.float64)
        size += np.einsum("ij,ij->j", part, part)
        root = np.linalg.qr(np.vstack([root, part]), mode="r")  # root' root = X' X
    baselines = [int(c) for c in design.term_columns[SESSION_KEY]]
    terms = {
        key: np.asarray(cols, dtype=int)
        for key, cols in design.term_columns.items()
        if key not in (SESSION_KEY, OWN_KEY)
    }

    def measure(names: Sequence[str]) -> dict[str, dict[str, float]]:
        columns = [*baselines, *(int(c) for n in names for c in terms[n])]
        place = {c: k for k, c in enumerate(columns)}
        return concurvity(
            root[:, columns],
            {n: np.array([place[int(c)] for c in terms[n]]) for n in names},
            np.zeros(len(columns)),
            intercept=list(range(len(baselines))),
            size=size[columns],
        )

    out: dict[str, dict] = {}
    for name, m in measure(list(terms)).items():
        if terms[name].size == 1:
            entry = {"r2": m["estimate"], "vif": vif(m["estimate"])}
        else:
            entry = {"observed": np.nan, "worst": m["worst"], "estimate": m["estimate"]}
        if "not_measured" in m:
            entry["not_measured"] = m["not_measured"]
        out[name] = entry
    pairs: dict[str, dict] = {}
    for weight in WEIGHTS:
        for event_set in mr.EVENT_SETS:
            key = kernel_key(event_set, weight)
            if key not in terms:
                continue
            others = [kernel_key(event_set)] + [
                kernel_key(event_set, w) for w in WEIGHTS if w != weight
            ]
            pairs[key] = {}
            for other in others:
                if other in terms:
                    m = measure([key, other])[key]
                    pairs[key][other] = {k: m[k] for k in ("worst", "estimate")}
    return {"terms": out, "pairs": pairs}


class RowsAt:
    """What the designs of every model at the same rows of a day share
    (:func:`design_at`): the rows with the log clocks and the wells' columns,
    each row's epoch among the day's, each epoch's rows, the base terms'
    pieces (a ``DesignCache``) and each kernel's columns. Made once for the
    held-out rows of a fold and read by every model's design there.

    Parameters
    ----------
    prepared : PreparedDay
        The day the designs are built on.
    rows : pd.DataFrame
        Rows of the day (``mpfc_rows.DayRows.rows``' columns) of epochs of
        ``prepared.sessions``, each epoch's rows together in time order and
        the epochs in that order.

    Raises
    ------
    ValueError
        If a row's epoch is not one of ``prepared.sessions``.
    """

    def __init__(self, prepared: PreparedDay, rows: pd.DataFrame) -> None:
        self.rows = _with_columns(rows, prepared.settings)
        sessions, codes = mr.epoch_codes(self.rows)
        place = mr.event_epochs(
            pd.DataFrame(sessions, columns=list(SESSION_COLUMNS)), prepared.sessions
        )
        self.session = place[codes] if codes.size else codes
        if (self.session < 0).any():
            raise ValueError("a row's epoch is not one of the design's")
        self.cache = DesignCache()
        self.kernels: dict[tuple, np.ndarray] = {}
        self._slices: dict[tuple, slice] | None = None

    def kernel(
        self, prepared: PreparedDay, term: KernelTerm, weight_mean: float | None
    ) -> np.ndarray:
        """A kernel's columns at the rows on ``prepared.events``, at the
        centering constant ``weight_mean`` (:func:`kernel_columns`), built
        once."""
        key = (term, weight_mean)
        if key not in self.kernels:
            if self._slices is None:
                self._slices = _epoch_slices(self.rows)
            self.kernels[key] = kernel_columns(
                self.rows,
                prepared.events[term.event_set],
                term,
                weight_mean,
                slices=self._slices,
            ).values
        return self.kernels[key]


def design_at(
    design: DayDesign, prepared: PreparedDay, rows: pd.DataFrame | RowsAt
) -> np.ndarray:
    """A day design's shared columns at other rows of the day, with the
    constants of the rows the design was built on.

    The base terms are built by the design's own ``Design`` (its curves'
    centering and constraints, a slope's scale: those of
    ``prepared.rows``; a curve in the eigenbasis of its penalty rotated as
    the design's, :attr:`DayDesign.rotations`), each row's baseline the copy
    of its epoch; a kernel
    is built on ``prepared.events`` at its centering constant of the design
    (``kernel_counts[...]["weight_mean"]``, :func:`kernel_columns`). The own
    history is each cell's and is not among them (:class:`OwnHistory` on
    the rows).

    Parameters
    ----------
    design : DayDesign
        Built on ``prepared`` (:func:`build_day_design`).
    prepared : PreparedDay
    rows : pd.DataFrame or RowsAt
        Rows of the day (as :class:`RowsAt` reads them), or what
        :class:`RowsAt` made of them for the designs of several models.

    Returns
    -------
    np.ndarray, shape (n_rows, design.n_shared)
        On the order of ``design.coef_names``' shared columns.

    Raises
    ------
    ValueError
        If a row's epoch is not one of ``prepared.sessions``, or a row lacks
        a value the base reads.
    """
    at = rows if isinstance(rows, RowsAt) else RowsAt(prepared, rows)
    built = design.base.build(at.rows, session=at.session, cache=at.cache)
    if built.missing.any():
        raise ValueError(
            f"{int(built.missing.sum())} rows with a missing value the base reads"
        )
    index = {name: j for j, name in enumerate(design.base.coef_names)}
    columns = [None] * design.n_shared
    for j, name in enumerate(design.coef_names[: design.n_shared]):
        if name in index:
            columns[j] = built.X[:, index[name]]
    settings = prepared.settings
    for key in design.model.terms:
        for piece in TERMS[key].build(settings):
            if not isinstance(piece, KernelTerm) or key not in design.term_columns:
                continue
            mean = design.kernel_counts[piece.name].get("weight_mean")
            values = at.kernel(prepared, piece, None if piece.weight is None else mean)
            for k, j in enumerate(design.term_columns[key].tolist()):
                columns[j] = values[:, k]
    if any(c is None for c in columns):
        raise ValueError("a shared column of the design is not built at the rows")
    if not columns:
        return np.zeros((len(at.rows), 0))
    out = np.column_stack(columns)
    for cols, V in design.rotations.values():
        out[:, cols] = out[:, cols] @ V
    return out


# --- The fit of a day and model --------------------------------------------------------


#: The cells a day's grid of log penalties is evaluated on, spread over their
#: spike counts, before the search over every cell (``fit_day`` with the pooled
#: choice and the grid).
GRID_SUBSET = 16

#: ``fit_day(choice=PER_CELL)``, the default: each cell chooses its own log
#: penalties by its own REML (``responses.PER_RESPONSE_CHOICE``).
PER_CELL = PER_RESPONSE_CHOICE
#: ``fit_day(choice=POOLED)``: one log penalty per block for the day, by REML
#: pooled over its cells (``responses.POOLED_CHOICE``).
POOLED = POOLED_CHOICE

#: The status of a cell not given to the fitter: its own columns are zero on
#: every row (``newton.NOT_IDENTIFIED``).
OWN_ZERO = "own-history columns zero on every row"
#: Why a cell with no spike on any row of the day is not given to the fitter
#: (status ``newton.NO_FINITE_MAXIMUM``: every baseline would run away).
NO_SPIKE = "no spike on the rows"
#: The status of a cell whose own smoothness search did not converge
#: (``per_response.PerResponseFit.converged`` False with a converged Newton
#: fit at the log penalties the search stopped at): its fit is not kept, and
#: its coefficients, covariance and edf are NaN (its log penalties are where
#: the search stopped, for the record). A Newton failure keeps the Newton
#: status.
SEARCH_NOT_CONVERGED = "smoothness search not converged"
#: Why a cell's baseline of an epoch is NaN: the cell has no spike on the
#: epoch's rows, which are left out of its fit with that baseline (the exact
#: limit of its fit as that baseline runs to minus infinity).
SILENT_EPOCH = "no spike in the epoch: its rows and baseline left out of the fit"
#: Why a kernel of the day's design is out of one cell's fit: its columns are
#: zero on every row of that cell's fit (the rows of the epochs in which the
#: cell fires), so no row of the cell carries it.
KERNEL_ZERO_ON_CELL_ROWS = (
    "its columns are zero on every row of the cell's fit (no event of the set, "
    "or no event with a centered weight other than zero, reaches a row of the "
    "epochs in which the cell fires)"
)


def _silent_epochs(prepared: PreparedDay) -> np.ndarray:
    """True where a cell has no spike on an epoch's rows, shape
    ``(n_cells, n_epochs)``."""
    n_epochs = len(prepared.sessions)
    spikes = np.zeros((prepared.counts.shape[1], n_epochs))
    for e in range(n_epochs):
        rows = prepared.session_index == e
        spikes[:, e] = prepared.counts[rows].sum(axis=0, dtype=np.int64)
    return spikes == 0


def baseline_columns(design: DayDesign, prepared: PreparedDay) -> dict[int, int]:
    """Each epoch's place in ``prepared.sessions`` -> its baseline column in
    ``design`` (built on ``prepared``).

    Raises
    ------
    ValueError
        If a baseline column is not one epoch's.
    """
    out = {}
    for j in design.term_columns[SESSION_KEY].tolist():
        epochs = np.unique(prepared.session_index[design.X[:, j] != 0.0])
        if epochs.size != 1:
            raise ValueError(f"baseline column {j} is not one epoch's")
        out[int(epochs[0])] = j
    return out


def _inactive_epochs(
    design: DayDesign, prepared: PreparedDay, silent: np.ndarray
) -> Inactive | None:
    """The rows and baseline of each epoch in which a cell is silent, left out
    of that cell's fit (``responses.Inactive``); None when no cell is silent
    in an epoch. ``silent`` has shape ``(n_fitted, n_epochs)``."""
    if not silent.any():
        return None
    columns = np.zeros((silent.shape[0], design.n_shared), dtype=bool)
    for e, j in baseline_columns(design, prepared).items():
        columns[:, j] = silent[:, e]
    return Inactive(
        row_group=prepared.session_index.astype(np.int64), rows=silent, columns=columns
    )


def _kernels_without_data(
    design: DayDesign, prepared: PreparedDay, silent: np.ndarray
) -> dict[int, list[str]]:
    """Each cell (position) -> the kernels of the design (term keys) whose
    columns are zero on every row of the epochs in which the cell fires; a
    cell with none is not a key. ``silent`` has shape ``(n_cells,
    n_epochs)``."""
    keys = [
        key
        for key in design.model.terms
        if key in design.term_columns
        and any(isinstance(p, KernelTerm) for p in TERMS[key].build(prepared.settings))
    ]
    if not keys:
        return {}
    # whether each kernel has a column other than zero on each epoch's rows
    carried = np.array(
        [
            [np.any(design.X[s][:, design.term_columns[key]] != 0.0) for key in keys]
            for s in prepared.slices.values()
        ],
        dtype=bool,
    )
    has = ((~silent).astype(int) @ carried.astype(int)) > 0
    return {
        int(b): [keys[k] for k in np.flatnonzero(~has[b])]
        for b in np.flatnonzero(~has.all(axis=1))
    }


@dataclass(frozen=True)
class DaySearch:
    """How a day fit's log penalties were found, per cell.

    Attributes
    ----------
    choice : str
        :data:`PER_CELL` (each cell its own, by its own REML) or
        :data:`POOLED` (one per block for the day, by REML pooled over the
        cells): the setting of ``fit_day``.
    method : str
        ``"nested"`` or ``"interleaved"`` (``responses``' searches); ``"none"``
        when every free block was given.
    finish : bool
        With ``"interleaved"``: whether the exact search ran from the
        iteration's answer (False: the interleaved answer alone).
    start : str
        Where the search started: ``"initial start"`` (mgcv's starting values,
        per cell for :data:`PER_CELL`), ``"parent start"``, ``"warm start"``
        (the settings' ``start_log_penalties``), ``"grid"``, ``"grid on a
        subset"`` (pooled only), or ``"none"``.
    converged : np.ndarray of bool, shape (B,)
        Per cell, True when its search ended at a stationary point (pooled:
        the day's search, for every cell in the choice); False for a cell not
        in a search.
    reason : tuple of str, length B
        Why a cell's search did not converge, or why the cell was in none
        (``""`` otherwise).
    n_steps : np.ndarray of int, shape (B,)
        Accepted Newton steps of the cell's search (pooled: the day's).
    n_evaluations : np.ndarray of int, shape (B,)
        The cell's exact evaluations (:data:`PER_CELL`); -1 under
        :data:`POOLED`, which does not count them per cell.
    n_rounds : int
        Batched evaluations of the search until the last cell ended
        (:data:`PER_CELL`); the pooled search's steps under :data:`POOLED`.
    interleaved_stop : tuple of str, length B
        How each cell's interleaved iteration stopped (pooled: the day's);
        ``""`` without one.
    n_iterations : np.ndarray of int, shape (B,)
        Its iterations (0 without one).
    """

    choice: str
    method: str
    finish: bool
    start: str
    converged: np.ndarray
    reason: tuple[str, ...]
    n_steps: np.ndarray
    n_evaluations: np.ndarray
    n_rounds: int
    interleaved_stop: tuple[str, ...]
    n_iterations: np.ndarray

    def record(self, b: int) -> dict:
        """Cell position ``b``'s search, JSON-ready."""
        return {
            "choice": self.choice,
            "method": self.method,
            "finish": bool(self.finish),
            "start": self.start,
            "converged": bool(self.converged[b]),
            "reason": self.reason[b],
            "n_steps": int(self.n_steps[b]),
            "n_evaluations": int(self.n_evaluations[b]),
            "interleaved_stop": self.interleaved_stop[b],
            "n_iterations": int(self.n_iterations[b]),
        }


@dataclass(frozen=True)
class DayFit:
    """One model's fit on one recording day: one fit per cell.

    Attributes
    ----------
    model : MpfcModel
    day : tuple of str
        ``(animal, session_date)``.
    cell_ids : np.ndarray of int, shape (B,)
        ``mpfc_rows.CELL`` of each cell, in the order of the day's cells.
    design : DayDesign
    beta : np.ndarray, shape (B, P)
        NaN for a cell not fitted.
    covariance : np.ndarray, shape (B, P, P)
        ``(H + S)^-1``; NaN for a fit that is not kept.
    status : tuple of str, length B
        ``newton`` statuses; ``"design not identified"`` for a cell not given
        to the fitter (:attr:`why_not_fitted`); :data:`SEARCH_NOT_CONVERGED`
        for a cell whose own smoothness search did not converge (its reason
        in ``search.reason``).
    edf : dict of str to np.ndarray, shape (B,)
        Term key -> each cell's effective degrees of freedom (a penalized
        term's, summed over its blocks: a curve's penalized directions and
        its null space; ``session`` the baselines in the cell's fit, a silent
        epoch's not counted; NaN for a fit not kept).
    n_iter : np.ndarray of int, shape (B,)
    newton_decrement : np.ndarray, shape (B,)
    rho : np.ndarray, shape (B, n_blocks)
        Each cell's log penalties (by block, :attr:`DayDesign.block_names`):
        its own REML choice under :data:`PER_CELL` (NaN for a cell not given
        to the fitter), the day's pooled choice repeated on every row under
        :data:`POOLED`, the given values for held blocks. A cell's bands are
        conditional on its row.
    at_boundary : np.ndarray of bool, shape (B, n_blocks)
        A log penalty chosen by REML within ``AT_BOUNDARY_MARGIN`` of a bound.
    in_null_space : np.ndarray of bool, shape (B, n_blocks)
        A curve chosen by REML shrunk to its penalty's null space in that
        cell: the edf of its REML block within ``NULL_SPACE_EDF_TOL`` of 0,
        its penalized directions shrunk away. A kernel (held at zero at both
        ends, no null space) is then flat at zero; a clock curve or the own
        history is left with its straight line, which has the weak prior
        (its own block, never flagged). The score is flat there, so the log
        penalty's value says nothing more; a flat kernel's narrow band is
        not evidence of no response. Under :data:`POOLED`, the day's state
        (in every cell of the choice) repeated on every row.
    penalty_set : tuple of str, length n_blocks
        How each was set (``record.PenaltySet``): ``"reml"``, ``"fixed"`` (a
        weak prior: ``rew``, a well's level, a curve's null space),
        ``"held_log_penalties"`` (given).
    search : DaySearch
        The choice, the search, where it started and how it ended per cell.
    in_choice : np.ndarray of int
        The cells (positions) with a search of their own (:data:`PER_CELL`),
        or whose REML scores chose the penalties (:data:`POOLED`).
    grid_cells : np.ndarray of int
        The cells (positions) the grid was evaluated on; empty without a
        grid.
    set_aside : dict of int to str
        Cell id -> why it was not in the choice or not fitted.
    why_not_fitted : dict of int to str
        Cell id -> why it was not given to the fitter.
    silent_epochs : dict of int to dict of str to int
        Cell id -> each epoch (``animal/date/epoch``) in which the cell has
        no spike on the rows -> the epoch's rows: the cell's rate there is
        zero, and the epoch's rows and baseline are left out of its fit
        (its baseline coefficient is NaN, :data:`SILENT_EPOCH`).
    cell_terms_left_out : dict of int to dict of str to str
        Cell id -> each term of the day's design (term key) that is out of
        that cell's fit -> why: a kernel whose columns are zero on every row
        of the cell's fit (:data:`KERNEL_ZERO_ON_CELL_ROWS`). The fitter keeps
        the columns (a penalized column may not be inactive); with no row
        to carry them they are held at zero by their penalty alone and the
        cell's other coefficients, their covariance and log penalties are
        those of the fit without them. Their coefficients, covariance rows
        and columns, edf and log penalty are NaN for that cell, and every
        reading of the term for that cell has ``term left out``.
    settings : VisitRateSettings
    rows_dropped : dict of str to int
        The day's rows left out (:attr:`PreparedDay.rows_dropped`).
    sessions : list of tuple
        The epochs fitted, in the order of their rows.
    n_rows, n_visits : int
    n_spikes : np.ndarray of int, shape (B,)
        Each cell's spikes on the rows.
    collinearity : dict or None
        The day's design's collinearity (:func:`design_collinearity`), which
        every cell's record holds; None when it was not measured (the fit
        stage's ``--collinearity skip``, a fit made without it, a fit stored
        before it was recorded): the records' ``collinearity`` is then empty.
    """

    model: MpfcModel
    day: tuple[str, str]
    cell_ids: np.ndarray
    design: DayDesign
    beta: np.ndarray
    covariance: np.ndarray
    status: tuple[str, ...]
    edf: dict[str, np.ndarray]
    n_iter: np.ndarray
    newton_decrement: np.ndarray
    rho: np.ndarray
    at_boundary: np.ndarray
    in_null_space: np.ndarray
    penalty_set: tuple[str, ...]
    search: DaySearch
    in_choice: np.ndarray
    grid_cells: np.ndarray
    set_aside: dict[int, str]
    why_not_fitted: dict[int, str]
    silent_epochs: dict[int, dict[str, int]]
    cell_terms_left_out: dict[int, dict[str, str]]
    settings: sf.VisitRateSettings
    rows_dropped: dict[str, int]
    sessions: list[tuple]
    n_rows: int
    n_visits: int
    n_spikes: np.ndarray
    collinearity: dict | None = None

    @property
    def kept(self) -> np.ndarray:
        """True for a cell whose fit converged, shape ``(B,)``."""
        return np.array([s == newton.CONVERGED for s in self.status])

    def why_term_no_value(self, b: int, keys: Sequence[str]) -> str:
        """The ``why_no_value`` entry of a reading of cell position ``b`` that
        reads the terms ``keys`` (term keys): ``term left out`` for the first
        of them out of the cell's fit (:attr:`cell_terms_left_out`), else
        empty."""
        own = self.cell_terms_left_out.get(int(self.cell_ids[b]), {})
        for key in keys:
            if key in own:
                return sf.no_value(sf.TERM_LEFT_OUT, f"{key}: {own[key]}")
        return ""

    def why_no_value(self, b: int) -> str:
        """The ``why_no_value`` entry of cell position ``b`` (empty for a kept
        fit)."""
        if self.status[b] == newton.CONVERGED:
            return ""
        return sf.no_value(sf.FIT_NOT_KEPT, self.why_not_kept(b))

    def why_not_kept(self, b: int) -> str:
        """Why cell position ``b``'s fit is not kept: its status and its
        cause (``"<status>; <cause>"``), the cause the reason it was not
        fitted, else why it was set aside, else, for a smoothness search that
        did not converge, the search's reason; the status alone without a
        cause."""
        cell = int(self.cell_ids[b])
        cause = (
            self.why_not_fitted.get(cell)
            or self.set_aside.get(cell)
            or (self.search.reason[b] if self.status[b] == SEARCH_NOT_CONVERGED else "")
        )
        return self.status[b] + (f"; {cause}" if cause else "")

    def penalties_of(self, b: int) -> dict[str, dict]:
        """Cell position ``b``'s penalty entries by block name, in the shared
        record's vocabulary."""
        chosen_by = (
            "REML of the cell alone"
            if self.search.choice == PER_CELL
            else "REML pooled over the day's cells"
        )
        out = {}
        for j, name in enumerate(self.design.block_names):
            entry = {"set": self.penalty_set[j], "log_penalty": float(self.rho[b, j])}
            if self.penalty_set[j] == PenaltySet.REML:
                entry |= {
                    "at_boundary": bool(self.at_boundary[b, j]),
                    "in_null_space": bool(self.in_null_space[b, j]),
                    "search": self.search.start,
                    "chosen_by": chosen_by,
                }
            out[name] = entry
        return out

    def records(self) -> list[FitRecord]:
        """One ``FitRecord`` per cell, in the shared record's vocabulary
        (``kind`` :data:`KIND`, the cell's id and its search in
        ``model_settings``): ``model_settings["terms_left_out"]`` holds the
        terms (term keys) left out of the day's design or out of the cell's
        fit, a term with a piece left out among them; ``left_out`` the pieces
        left out of the day's design (design names); ``collinearity`` the
        day's (:attr:`collinearity`'s ``terms``, the same in every cell's
        record; empty when not measured), with its ``pairs`` and
        :data:`COLLINEARITY_RULE` in ``model_settings``."""
        d = self.design
        left = {name: Removed.SUPPORT for name, reason in d.left_out.items() if reason}
        measured = self.collinearity or {}
        noted = (
            {
                "collinearity_rule": COLLINEARITY_RULE,
                "collinearity_pairs": dict(measured["pairs"]),
            }
            if measured
            else {}
        )
        out = []
        for b, cell in enumerate(self.cell_ids.tolist()):
            out.append(
                FitRecord(
                    model=self.model.name,
                    kind=KIND,
                    animal=self.day[0],
                    session_date=self.day[1],
                    epoch="",
                    likelihood="poisson",
                    n_rows=self.n_rows,
                    n_units=self.n_visits,
                    n_events=float(self.n_spikes[b]),
                    cohort_counts={"rows_dropped": dict(self.rows_dropped)},
                    coef_names=list(d.coef_names),
                    coef=self.beta[b].tolist(),
                    vcov=self.covariance[b].tolist(),
                    log_penalty=self.penalties_of(b),
                    edf={k: float(v[b]) for k, v in self.edf.items()},
                    status=self.status[b],
                    newton_decrement=float(self.newton_decrement[b]),
                    n_iter=int(self.n_iter[b]),
                    left_out=dict(left),
                    left_out_round={},
                    support=dict(d.support),
                    collinearity=dict(measured.get("terms", {})),
                    basis={},
                    standardization=d.pooled.standardization_record(),
                    table_sha256={},
                    no_fit="",
                    fit_by="day",
                    sessions=[
                        dict(zip(SESSION_COLUMNS, key, strict=True))
                        for key in self.sessions
                    ],
                    model_settings={
                        "cell_id": cell,
                        "layer": self.model.layer,
                        "terms": list(self.model.terms),
                        # by term key (``series_form.term_left_out``): a
                        # term with a piece left out is left out; the pieces
                        # are in ``left_out`` by design name
                        "terms_left_out": dict(d.terms_left_out)
                        | dict(self.cell_terms_left_out.get(cell, {})),
                        "why_not_fitted": self.why_not_fitted.get(cell, ""),
                        "silent_epochs": dict(self.silent_epochs.get(cell, {})),
                        "search": self.search.record(b),
                        **noted,
                    },
                )
            )
        return out


def _per_cell_values(
    given: Mapping[str, float | np.ndarray], n_cells: int
) -> dict[str, np.ndarray]:
    """Each given block's log penalty as one value per cell, shape
    ``(n_cells,)``.

    Raises
    ------
    ValueError
        If a value is neither one number nor one per cell.
    """
    out = {}
    for name, value in given.items():
        v = np.asarray(value, dtype=float)
        if v.ndim == 0:
            v = np.full(n_cells, float(v))
        if v.shape != (n_cells,):
            raise ValueError(
                f"log penalty of {name!r} of shape {v.shape}: one number, or one "
                f"per cell of the day ({n_cells})"
            )
        out[name] = v
    return out


def _parent_rows(parent: DayFit, design: DayDesign, cell_ids: np.ndarray) -> np.ndarray:
    """Each cell's log penalties of the parent's REML blocks that the design
    shares (by block name), NaN elsewhere, shape ``(B, n_blocks)``; the cells
    matched by id."""
    out = np.full((cell_ids.size, len(design.blocks)), np.nan)
    row_of = {int(c): i for i, c in enumerate(parent.cell_ids.tolist())}
    for j, name in enumerate(design.block_names):
        if name not in parent.design.block_names:
            continue
        k = parent.design.block_names.index(name)
        if parent.penalty_set[k] != PenaltySet.REML:
            continue
        for b, cell in enumerate(cell_ids.tolist()):
            if cell in row_of:
                out[b, j] = parent.rho[row_of[cell], k]
    return out


def fit_day(
    model: str | MpfcModel,
    prepared: PreparedDay,
    *,
    log_penalties: Mapping[str, float | np.ndarray] | None = None,
    parent: DayFit | None = None,
    choice: str = PER_CELL,
    search: str = INTERLEAVED_SEARCH,
    finish: bool = False,
    control: InterleavedControl | None = None,
    grid_subset: int | None = GRID_SUBSET,
    first_start: str = INITIAL_START,
    response_chunk: int | None = None,
    row_chunk: int | None = None,
    keep: KeptChunks | None = None,
) -> DayFit:
    """Fit one model to every cell of a day.

    The free blocks' log penalties (the curves, the kernels, the own history)
    are chosen by REML: by each cell for itself (``choice=PER_CELL``, the
    default; ``response_search.select_response_penalties(choice="per_response")``),
    or pooled over the day's cells (``choice=POOLED``), the weak priors
    held. With every free block given (``log_penalties``, or the settings'
    ``held_log_penalties``), the cells are fitted there, for a fold or a
    rerun: at one vector for every cell (``responses.fit_responses``) or at
    each cell's own (``per_response.fit_each_response``).

    Where the search starts, :data:`PER_CELL`: from the settings'
    ``start_log_penalties`` (``"warm start"``); else from ``parent``, the
    parent model's fit of the same day: each cell from its own log penalties
    there for the blocks the two share (``"parent start"``); else at mgcv's
    starting values (``"initial start"``); a block with no value from either
    starts at that cell's mgcv starting value. :data:`POOLED`: from the
    settings' start, else the parent's (the day's one vector), the other free
    blocks at their design start; else mgcv's starting values pooled over the
    cells (``first_start="initial"``) or the grid on ``grid_subset`` cells
    (``first_start="grid"``). A cell whose own columns are zero on every row
    is not given to the fitter (a model with the own history): it is kept
    with the status ``"design not identified"`` and its reason.

    Parameters
    ----------
    model : str or MpfcModel
    prepared : PreparedDay
    log_penalties : mapping of str to float or np.ndarray, optional
        Block name (:attr:`DayDesign.block_names`) -> a log penalty held
        there, one number for every cell or one per cell of the day (shape
        ``(n_cells,)``, the order of the day's cells); merged over the
        settings' ``held_log_penalties``. Per-cell values for some blocks
        with other blocks free are refused (the fitter holds a block at one
        value).
    parent : DayFit, optional
        The fit of this model's parent on the same day (the table's parent
        order is the order of a day's fits), with the same ``choice``.
    choice : {"per_response", "pooled"}
        :data:`PER_CELL` or :data:`POOLED`.
    search : {"nested", "interleaved"}
        As ``response_search.select_response_penalties``. The default is the
        interleaved iteration alone, the search of mgcv's ``bam`` (the
        project lead's decision M18); the exact search after it (``finish``)
        and the nested search, mgcv's ``gam``, are one setting away. The
        interleaved search needs a start: under :data:`POOLED`,
        without a warm or parent start, it starts at mgcv's starting values
        whatever ``first_start`` says.
    finish : bool
        With ``search="interleaved"``: False (the default) takes the
        interleaved answer alone; True runs the exact search from it.
    control : InterleavedControl, optional
        The interleaved iteration's settings.
    grid_subset : int or None
        :data:`POOLED` with the grid: the cells the grid is evaluated on;
        None: every cell. Not read under :data:`PER_CELL`.
    first_start : {"grid", "initial"}
        :data:`POOLED` without a parent or a warm start: mgcv's starting
        values pooled over the cells (``"initial"``) or the grid. Not read
        under :data:`PER_CELL`, which starts each cell at its own mgcv
        starting values.
    response_chunk, row_chunk : int, optional
        As ``responses.fit_responses``.
    keep : KeptChunks, optional
        As ``responses.fit_responses``.

    Returns
    -------
    DayFit

    Raises
    ------
    ValueError
        For a block given that the design lacks, a held value of the wrong
        shape or not allowed, per-cell held values beside free blocks or
        under :data:`POOLED`, a parent of another day or choice, an unknown
        ``choice``, ``search`` or ``first_start``; and as the fitter.
    """
    if choice not in (PER_CELL, POOLED):
        raise ValueError(f"choice must be {PER_CELL!r} or {POOLED!r}, not {choice!r}")
    if search not in (NESTED_SEARCH, INTERLEAVED_SEARCH):
        raise ValueError(
            f"search must be {NESTED_SEARCH!r} or {INTERLEAVED_SEARCH!r}, not {search!r}"
        )
    if first_start not in ("grid", INITIAL_START):
        raise ValueError(f"first_start must be 'grid' or {INITIAL_START!r}")
    design = build_day_design(model, prepared)
    settings = prepared.settings
    cell_ids = prepared.cells[mr.CELL].to_numpy(dtype=np.int64)
    B, P, m = len(cell_ids), design.n_columns, len(design.blocks)
    given = dict(settings.held_log_penalties or {}) | dict(log_penalties or {})
    unknown = sorted(set(given) - set(design.block_names))
    if unknown:
        raise ValueError(f"log penalties of blocks not in the design: {unknown}")
    given_rows = _per_cell_values(given, B)
    if parent is not None:
        if parent.day != prepared.day:
            raise ValueError(f"the parent's fit is of {parent.day}, not {prepared.day}")
        if parent.search.choice != choice:
            raise ValueError(
                f"the parent's fit chose by {parent.search.choice!r}, this fit by "
                f"{choice!r}"
            )
    start_given = dict(settings.start_log_penalties or {})
    held = design.held.copy()
    penalty_set = [PenaltySet.FIXED if h else PenaltySet.REML for h in held]
    rho0 = np.tile(design.log_penalties, (B, 1))
    for j, name in enumerate(design.block_names):
        if name in given_rows:
            rho0[:, j], held[j] = given_rows[name], True
            penalty_set[j] = PenaltySet.HELD
    why_not_fitted: dict[int, str] = {}
    status = [newton.NOT_IDENTIFIED] * B
    silent = _silent_epochs(prepared)
    no_spike = silent.all(axis=1)
    for b in np.flatnonzero(no_spike):
        why_not_fitted[int(cell_ids[b])] = NO_SPIKE
        status[b] = newton.NO_FINITE_MAXIMUM
    fitted = np.flatnonzero(~no_spike)
    own = prepared.own_history() if design.n_own else None
    if own is not None:
        zero = own.zero_on_every_row() & ~no_spike
        for b in np.flatnonzero(zero):
            why_not_fitted[int(cell_ids[b])] = OWN_ZERO
        fitted = np.flatnonzero(~zero & ~no_spike)
    silent_epochs = {
        int(cell_ids[b]): {
            "/".join(prepared.sessions[e]): int(np.sum(prepared.session_index == e))
            for e in np.flatnonzero(silent[b])
        }
        for b in fitted.tolist()
        if silent[b].any()
    }
    inactive = _inactive_epochs(design, prepared, silent[fitted])
    beta = np.full((B, P), np.nan)
    covariance = np.full((B, P, P), np.nan)
    n_iter = np.zeros(B, dtype=int)
    decrement = np.full(B, np.nan)
    edf_blocks = np.full((B, m), np.nan)
    Y = prepared.counts.T
    own_block = None
    if own is not None:

        def own_block(indices: np.ndarray) -> np.ndarray:
            return own(fitted[indices])

    rho = np.full((B, m), np.nan)
    at_boundary = np.zeros((B, m), dtype=bool)
    in_null_space = np.zeros((B, m), dtype=bool)
    in_choice = np.zeros(0, dtype=int)
    grid_cells = np.zeros(0, dtype=int)
    set_aside: dict[int, str] = {}
    day_search = DaySearch(
        choice=choice,
        method="none",
        finish=True,
        start="none",
        converged=np.zeros(B, dtype=bool),
        reason=tuple(why_not_fitted.get(int(c), "") for c in cell_ids.tolist()),
        n_steps=np.zeros(B, dtype=int),
        n_evaluations=np.zeros(B, dtype=int),
        n_rounds=0,
        interleaved_stop=("",) * B,
        n_iterations=np.zeros(B, dtype=int),
    )
    common = {
        "own_block": own_block,
        "n_own": design.n_own,
        "response_chunk": response_chunk,
        "row_chunk": row_chunk,
        "keep": keep,
        "inactive": inactive,
    }
    if fitted.size:
        not_converged = np.zeros(fitted.size, dtype=bool)
        Y_fit = Y[fitted]
        lik = Poisson()
        rows_fit = rho0[fitted]
        per_cell_held = [
            j for j in np.flatnonzero(held) if np.ptp(rows_fit[:, j]) > 0.0
        ]
        if per_cell_held and not held.all():
            raise ValueError(
                "per-cell held log penalties of "
                f"{[design.block_names[j] for j in per_cell_held]} beside free "
                "blocks: give every free block, or one value per block"
            )
        if held.all():
            if per_cell_held:
                fits = fit_each_response(
                    lik,
                    design.X,
                    Y_fit,
                    prepared.offset,
                    design.blocks,
                    rows_fit,
                    **common,
                )
            else:
                fits = fit_responses(
                    lik,
                    design.X,
                    Y_fit,
                    prepared.offset,
                    design.blocks,
                    rows_fit[0],
                    **common,
                )
            in_choice = fitted.copy()
            rho[fitted] = rows_fit
        else:
            held_map = {j: float(rows_fit[0, j]) for j in np.flatnonzero(held)}
            if choice == PER_CELL:
                start, label = _per_cell_start(
                    design, held, start_given, parent, cell_ids[fitted]
                )
                found = select_response_penalties(
                    lik,
                    design.X,
                    Y_fit,
                    prepared.offset,
                    design.blocks,
                    held=held_map or None,
                    start=start,
                    search=search,
                    finish=finish,
                    control=control,
                    choice=PER_RESPONSE_CHOICE,
                    **common,
                )
                fits = found.responses
                rho[fitted] = found.rho
                at_boundary[fitted] = np.asarray(found.at_boundary, dtype=bool) & ~held
                in_null_space[fitted] = found.in_null_space & ~held
                in_choice = fitted[found.in_choice]
                day_search = _per_cell_search(
                    day_search, found, fitted, label, search, finish
                )
                # a cell whose own search did not converge is not read as an
                # estimate (a set-aside cell has no search and keeps its
                # Newton status)
                not_converged = ~np.asarray(found.converged, dtype=bool)
                not_converged[found.set_aside] = False
                for i, why in zip(
                    found.set_aside.tolist(), found.set_aside_reasons, strict=True
                ):
                    set_aside[int(cell_ids[fitted[i]])] = f"{why}: no search"
            else:
                found, label = _pooled_fit(
                    lik,
                    design,
                    prepared,
                    Y_fit,
                    rows_fit[0],
                    held=held,
                    held_map=held_map,
                    start_given=start_given,
                    parent=parent,
                    grid_subset=grid_subset,
                    first_start=first_start,
                    search=search,
                    finish=finish,
                    control=control,
                    common=common,
                )
                fits = found.responses
                rho[:] = found.rho
                at_boundary[:] = np.asarray(found.at_boundary, dtype=bool) & ~held
                in_null_space[:] = found.in_null_space & ~held
                grid_cells = fitted[found.grid_responses]
                in_choice = fitted[found.in_choice]
                day_search = _pooled_search(
                    day_search, found, fitted, label, search, finish
                )
                for i, why in zip(
                    found.set_aside.tolist(), found.set_aside_reasons, strict=True
                ):
                    set_aside[int(cell_ids[fitted[i]])] = (
                        f"{why}: left out of the choice"
                    )
        for i, b in enumerate(fitted.tolist()):
            fit = fits.fits[i]
            beta[b] = fit.beta
            status[b] = fit.status
            n_iter[b] = fit.n_iter
            decrement[b] = fit.newton_decrement
            if fit.converged and not not_converged[i]:
                covariance[b] = fits.covariance[i]
                edf_blocks[b] = fits.edf[i]
            else:
                beta[b] = np.nan
                if fit.converged:
                    status[b] = SEARCH_NOT_CONVERGED
            if fit.status == newton.NO_FINITE_MAXIMUM and fit.running_away.size:
                running = ", ".join(design.coef_names[j] for j in fit.running_away)
                cell = int(cell_ids[b])
                set_aside[cell] = "; ".join(
                    filter(None, (set_aside.get(cell), f"running away: {running}"))
                )
    if held.all() and choice == POOLED:
        rho[:] = rho0  # the given values, on every row as the pooled choice's
    # a kernel with no row of a cell's fit in its reach: out of that cell's
    # fit (its columns stay in the fitter's design, held at zero by their
    # penalty alone, which leaves the cell's other coefficients as they are
    # without them; the fitter refuses an inactive penalized column)
    cell_terms_left_out: dict[int, dict[str, str]] = {}
    without = _kernels_without_data(design, prepared, silent)
    for b in fitted.tolist():
        for key in without.get(b, []):
            cell_terms_left_out.setdefault(int(cell_ids[b]), {})[key] = (
                KERNEL_ZERO_ON_CELL_ROWS
            )
            cols = design.term_columns[key]
            beta[b, cols] = np.nan
            covariance[b][cols, :] = np.nan
            covariance[b][:, cols] = np.nan
            for j in np.flatnonzero(np.array(design.block_terms) == key):
                edf_blocks[b, j] = rho[b, j] = np.nan
                at_boundary[b, j] = in_null_space[b, j] = False
    edf: dict[str, np.ndarray] = {}
    for j, key in enumerate(design.block_terms):
        edf[key] = edf.get(key, np.zeros(B)) + edf_blocks[:, j]
    # the baselines in each cell's fit: a silent epoch's is not (every kept
    # epoch has its baseline in the design)
    n_session = design.term_columns[SESSION_KEY].size - silent.sum(axis=1)
    kept = np.array([s == newton.CONVERGED for s in status])
    edf[SESSION_KEY] = np.where(kept, n_session, np.nan)
    return DayFit(
        model=design.model,
        day=prepared.day,
        cell_ids=cell_ids,
        design=design,
        beta=beta,
        covariance=covariance,
        status=tuple(str(s) for s in status),
        edf=edf,
        n_iter=n_iter,
        newton_decrement=decrement,
        rho=rho,
        at_boundary=at_boundary,
        in_null_space=in_null_space,
        penalty_set=tuple(str(s) for s in penalty_set),
        search=day_search,
        in_choice=in_choice,
        grid_cells=grid_cells,
        set_aside=set_aside,
        why_not_fitted=why_not_fitted,
        silent_epochs=silent_epochs,
        cell_terms_left_out=cell_terms_left_out,
        settings=settings,
        rows_dropped=dict(prepared.rows_dropped),
        sessions=list(prepared.sessions),
        n_rows=len(prepared.rows),
        n_visits=int(prepared.unit.max() + 1) if prepared.unit.size else 0,
        n_spikes=prepared.counts.sum(axis=0, dtype=np.int64),
    )


def _per_cell_start(
    design: DayDesign,
    held: np.ndarray,
    start_given: Mapping[str, float],
    parent: DayFit | None,
    cell_ids: np.ndarray,
) -> tuple[np.ndarray | str, str]:
    """The per-cell search's start (``"initial"``, or one row per fitted cell
    with NaN where that cell's mgcv starting value is taken) and its label."""
    if start_given:
        start = np.full((cell_ids.size, len(design.blocks)), np.nan)
        for j, name in enumerate(design.block_names):
            if name in start_given and not held[j]:
                start[:, j] = float(start_given[name])
        return start, "warm start"
    if parent is not None:
        start = _parent_rows(parent, design, cell_ids)
        start[:, held] = np.nan
        return start, "parent start"
    return INITIAL_START, "initial start"


def _per_cell_search(
    none: DaySearch,
    found,
    fitted: np.ndarray,
    label: str,
    search: str,
    finish: bool,
) -> DaySearch:
    """The day's search from a ``per_response.PerResponseFit`` of the cells
    ``fitted``; the other cells keep their entries of ``none``."""
    converged = none.converged.copy()
    converged[fitted] = found.converged
    reason = list(none.reason)
    for i, b in enumerate(fitted.tolist()):
        reason[b] = found.reason[i] or ""
    n_steps, n_evaluations = none.n_steps.copy(), none.n_evaluations.copy()
    n_steps[fitted] = found.n_steps
    n_evaluations[fitted] = found.n_evaluations
    stop, n_iterations = list(none.interleaved_stop), none.n_iterations.copy()
    if found.interleaved is not None:
        for i, b in enumerate(fitted.tolist()):
            stop[b] = found.interleaved.stop[i]
        n_iterations[fitted] = found.interleaved.n_iterations
    return dataclasses.replace(
        none,
        method=search,
        finish=bool(finish) if search == INTERLEAVED_SEARCH else True,
        start=label,
        converged=converged,
        reason=tuple(reason),
        n_steps=n_steps,
        n_evaluations=n_evaluations,
        n_rounds=int(found.n_rounds),
        interleaved_stop=tuple(stop),
        n_iterations=n_iterations,
    )


def _pooled_fit(
    lik: Poisson,
    design: DayDesign,
    prepared: PreparedDay,
    Y_fit: np.ndarray,
    rho0: np.ndarray,
    *,
    held: np.ndarray,
    held_map: dict[int, float],
    start_given: Mapping[str, float],
    parent: DayFit | None,
    grid_subset: int | None,
    first_start: str,
    search: str,
    finish: bool,
    control: InterleavedControl | None,
    common: dict,
):
    """The pooled choice (``response_search.select_response_penalties``) and the
    label of its start: the settings' start (``"warm start"``), else the
    parent's day value of each free block it has (``"parent start"``), each
    other block at ``rho0``; without either, mgcv's starting values pooled
    over the cells, or the grid."""
    given, label = dict(start_given), "warm start"
    if not given and parent is not None:
        given = {
            name: float(np.nanmax(parent.rho[:, j]))
            for j, name in enumerate(parent.design.block_names)
            if parent.penalty_set[j] == PenaltySet.REML
            and np.isfinite(parent.rho[:, j]).any()
        }
        label = "parent start"
    free = [
        j for j, name in enumerate(design.block_names) if name in given and not held[j]
    ]
    start: np.ndarray | str | None = None
    if start_given or free:
        start = rho0.copy()
        for j in free:
            start[j] = float(given[design.block_names[j]])
    elif first_start == INITIAL_START or search == INTERLEAVED_SEARCH:
        start, label = INITIAL_START, "initial start"
    found = select_response_penalties(
        lik,
        design.X,
        Y_fit,
        prepared.offset,
        design.blocks,
        held=held_map or None,
        start=start,
        grid_subset=grid_subset,
        search=search,
        finish=finish,
        control=control,
        **common,
    )
    if start is None:
        label = "grid"
        if found.grid_responses.size < found.in_choice.size:
            label = "grid on a subset"
    return found, label


def _pooled_search(
    none: DaySearch,
    found,
    fitted: np.ndarray,
    label: str,
    search: str,
    finish: bool,
) -> DaySearch:
    """The day's search from a ``responses.PooledResponseFit``: the day's
    search on every cell of the choice; the other cells keep their entries
    of ``none``."""
    kept = fitted[found.in_choice]
    converged, n_steps = none.converged.copy(), none.n_steps.copy()
    converged[kept] = True
    n_steps[kept] = int(found.n_outer_steps)
    stop, n_iterations = list(none.interleaved_stop), none.n_iterations.copy()
    if found.interleaved is not None:
        for b in kept.tolist():
            stop[b] = found.interleaved.stop
        n_iterations[kept] = int(found.interleaved.n_iterations)
    return dataclasses.replace(
        none,
        method=search,
        finish=bool(finish) if search == INTERLEAVED_SEARCH else True,
        start=label,
        converged=converged,
        n_steps=n_steps,
        n_evaluations=np.full_like(none.n_evaluations, -1),
        n_rounds=int(found.n_outer_steps),
        interleaved_stop=tuple(stop),
        n_iterations=n_iterations,
    )


# --- The readings of one fit -------------------------------------------------------------


def fit_key(fit: DayFit, b: int | None = None) -> dict:
    """The key columns of a fit's table rows: the day (``epoch`` empty,
    ``fit_by`` ``"day"``), the cell id of position ``b`` (none when None),
    ``kind``, ``model`` and ``settings`` (``series_readings.settings_id``)."""
    out: dict = {
        "animal": fit.day[0],
        "session_date": fit.day[1],
        "epoch": "",
        "fit_by": "day",
    }
    if b is not None:
        out[mr.CELL] = int(fit.cell_ids[b])
    return out | {
        "kind": KIND,
        "model": fit.model.name,
        "settings": settings_id(fit.settings),
    }


def _penalty_of(fit: DayFit, name: str, b: int) -> dict:
    """The penalty columns of cell position ``b``'s rows of a curve: how its
    block was set, the cell's log penalty, ``at_boundary`` and
    ``in_null_space`` (the curve shrunk to its limit: a flat kernel)."""
    if name not in fit.design.block_names:
        return {
            "penalty_set": "",
            "log_penalty": np.nan,
            "at_boundary": None,
            "in_null_space": None,
        }
    j = fit.design.block_names.index(name)
    return {
        "penalty_set": fit.penalty_set[j],
        "log_penalty": float(fit.rho[b, j]),
        "at_boundary": bool(fit.at_boundary[b, j]),
        "in_null_space": bool(fit.in_null_space[b, j]),
    }


#: The pointwise band's normal quantile, at the simultaneous band's level.
_POINTWISE_Z = float(norm.ppf(0.5 + BAND_LEVEL / 2))


def _curve_table(
    fit: DayFit,
    C: np.ndarray | None,
    grid: np.ndarray,
    point: str,
    term: str,
    key: str,
    seed: int,
    extra: Mapping[str, object] | None = None,
    block_name: str | None = None,
    left_out: str = "",
    keys: Sequence[str] = (),
) -> pd.DataFrame:
    """One row per cell and grid point of ``C @ beta`` with its pointwise
    and simultaneous bands (``bands.simultaneous_band``), or NaN and the
    reason (``why_no_value``): the rate readings' columns. ``C`` None: the
    curve is left out of the day's design, for the reason ``left_out``.
    ``keys``: the terms the curve reads (``(key,)`` when empty); a cell
    whose fit lacks one of them (:meth:`DayFit.why_term_no_value`) has NaN
    and that reason."""
    n, g = fit.cell_ids.size, grid.size
    estimate, se, low, high = (np.full((n, g), np.nan) for _ in range(4))
    critical = np.full(n, np.nan)
    cells, whys = [], []
    for b in range(n):
        if C is None:
            why = sf.no_value(sf.TERM_LEFT_OUT, f"{key}: {left_out}")
        elif fit.status[b] != newton.CONVERGED:
            why = fit.why_no_value(b)
        elif fit.why_term_no_value(b, keys or (key,)):
            why = fit.why_term_no_value(b, keys or (key,))
        else:
            band = simultaneous_band(C, fit.beta[b], fit.covariance[b], seed=seed)
            estimate[b], se[b], low[b], high[b] = (
                band.estimate,
                band.se,
                band.low,
                band.high,
            )
            critical[b] = band.critical
            why = ""
        whys.append(why)
        cells.append(
            {
                **fit_key(fit, b),
                "term": term,
                **(extra or {}),
                **_penalty_of(fit, block_name or term, b),
            }
        )
    if not n or not g:
        return pd.DataFrame([])
    out = pd.DataFrame(cells).loc[np.repeat(np.arange(n), g)].reset_index(drop=True)
    out[point] = np.tile(np.asarray(grid, dtype=float), n)
    out["estimate"] = estimate.ravel()
    out["se"] = se.ravel()
    out["low"] = low.ravel()
    out["high"] = high.ravel()
    out["pointwise_low"] = (estimate - _POINTWISE_Z * se).ravel()
    out["pointwise_high"] = (estimate + _POINTWISE_Z * se).ravel()
    out["critical"] = np.repeat(critical, g)
    why = np.repeat(np.array(whys, dtype=object), g)
    why[(why == "") & ~np.isfinite(estimate.ravel())] = sf.no_value(sf.VALUE_NOT_FINITE)
    out["why_no_value"] = why
    return out


def _kernel_rows(design: DayDesign, key: str, grid: np.ndarray) -> np.ndarray | None:
    """The rows of the coefficient vector giving a kernel at the lags
    ``grid`` (s), shape ``(n_points, P)``; None when the kernel is left out."""
    if key not in design.term_columns:
        return None
    basis, Z, _ = kernel_basis()
    out = np.zeros((grid.size, design.n_columns))
    out[:, design.term_columns[key]] = basis.design(grid) @ Z
    return out


def _kernels_of(fit: DayFit) -> list[tuple[str, KernelTerm]]:
    return [
        (key, piece)
        for key in fit.model.terms
        for piece in TERMS[key].build(fit.settings)
        if isinstance(piece, KernelTerm)
    ]


def kernel_curves(fit: DayFit, *, seed: int = 0) -> pd.DataFrame:
    """Each kernel of the fit, per cell, on :data:`KERNEL_GRID_S` (``lag_s``,
    from the event's start) with its pointwise and simultaneous bands.

    The value at a lag is the log rate ratio of a row with one event of the
    set at that lag against a row with none within the half-width; for a
    weighted kernel, the change of that ratio per unit of the weight.
    A kernel left out of the day's design has NaN and ``term left out``.
    """
    tables = []
    for key, piece in _kernels_of(fit):
        C = _kernel_rows(fit.design, key, KERNEL_GRID_S)
        tables.append(
            _curve_table(
                fit,
                C,
                KERNEL_GRID_S,
                "lag_s",
                piece.name,
                key,
                seed,
                {"event_set": piece.event_set, "weight": piece.weight or ""},
                left_out=fit.design.left_out.get(piece.name, ""),
            )
        )
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def kernel_difference_curves(
    fit: DayFit,
    first: str = "E_swr",
    second: str = "E_noswr",
    *,
    seed: int = 0,
) -> pd.DataFrame:
    """The difference of two unweighted kernels of one fit (``first`` less
    ``second``; SWR less No SWR by default), per cell on
    :data:`KERNEL_GRID_S`, with its bands from the fit's joint covariance.

    Raises
    ------
    ValueError
        If the model does not have both kernels.
    """
    a, b = kernel_key(first), kernel_key(second)
    if a not in fit.model.terms or b not in fit.model.terms:
        raise ValueError(f"{fit.model.name} does not have both {a} and {b}")
    Ca = _kernel_rows(fit.design, a, KERNEL_GRID_S)
    Cb = _kernel_rows(fit.design, b, KERNEL_GRID_S)
    name = f"{KernelTerm(first).name} - {KernelTerm(second).name}"
    if Ca is None or Cb is None:
        left = "; ".join(
            f"{k}: {fit.design.left_out[k]}"
            for k in (KernelTerm(first).name, KernelTerm(second).name)
            if k in fit.design.left_out
        )
        return _curve_table(
            fit, None, KERNEL_GRID_S, "lag_s", name, f"{a} - {b}", seed, left_out=left
        )
    return _curve_table(
        fit,
        Ca - Cb,
        KERNEL_GRID_S,
        "lag_s",
        name,
        f"{a} - {b}",
        seed,
        block_name="",
        keys=(a, b),
    )


def own_history_curves(fit: DayFit, *, seed: int = 0) -> pd.DataFrame:
    """The own-history curve per cell on :data:`OWN_GRID_S` (``lag_s``, from
    an earlier spike's row to the row), with its bands: the log rate ratio of
    a row with one earlier spike of the cell at that lag against a row with
    none within :data:`OWN_MAX_LAG_S`.

    Raises
    ------
    ValueError
        If the model has no own history.
    """
    if OWN_KEY not in fit.model.terms:
        raise ValueError(f"{fit.model.name} has no own history")
    basis, Z, _ = own_basis()
    C = np.zeros((OWN_GRID_S.size, fit.design.n_columns))
    C[:, fit.design.term_columns[OWN_KEY]] = (
        basis.design(np.log(OWN_GRID_S + OWN_AXIS_CONSTANT_S)) @ Z
    )
    return _curve_table(
        fit, C, OWN_GRID_S, "lag_s", OwnHistoryTerm().name, OWN_KEY, seed
    )


def _smooth_rows(design: DayDesign, name: str, x: np.ndarray) -> np.ndarray:
    """The rows of the coefficient vector giving the base smooth ``name`` at
    ``x`` (on its own axis), shape ``(n_points, P)``; in the eigenbasis of
    its penalty when the design's columns are (:attr:`DayDesign.rotations`)."""
    pooled = design.pooled
    designed = pooled.by_name[name]
    frame = pd.DataFrame(0.0, index=np.arange(x.size), columns=list(pooled.columns))
    frame[designed.covariate] = x
    if designed.level is not None:
        frame[designed.level[0]] = designed.level[1]
    values = pooled.build(frame).X[:, designed.columns]
    cols = np.array(
        [design.coef_names.index(pooled.coef_names[j]) for j in designed.columns]
    )
    if name in design.rotations:
        rotated, V = design.rotations[name]
        if not np.array_equal(rotated, cols):
            raise ValueError(f"the rotation of {name} is not on its columns")
        values = values @ V
    out = np.zeros((x.size, design.n_columns))
    out[:, cols] = values
    return out


def clock_curves(fit: DayFit, *, seed: int = 0) -> pd.DataFrame:
    """The base's curves over time per cell, with their bands: the arrival
    curve and the leaving curve (``point`` s on each clock's grid,
    ``series_form.clock_grid``; ``axis`` the clock), and the reward effect
    (``rew`` plus its curve) over time since arrival. A curve the model lacks
    is not read; one left out of the day's design has NaN and its reason."""
    settings = fit.settings
    out = []
    pieces = {
        key: TERMS[key].build(settings)[0]
        for key in (ARRIVAL_KEY, LEAVING_KEY, REWARD_EFFECT_KEY)
        if key in fit.model.terms
    }
    for key, piece in pieces.items():
        clock = sf.ARRIVAL if key != LEAVING_KEY else sf.LEAVING
        grid = sf.clock_grid(clock, settings)
        name = term_name(piece, 1) if key == REWARD_EFFECT_KEY else term_name(piece)
        C = None
        if name not in fit.design.left_out:
            C = _smooth_rows(fit.design, name, settings.axis(grid))
            if key == REWARD_EFFECT_KEY:
                if sf.REWARD in fit.design.coef_names:
                    C[:, fit.design.coef_names.index(sf.REWARD)] += 1.0
                else:
                    C = None
        label = "reward_effect" if key == REWARD_EFFECT_KEY else name
        left = fit.design.left_out.get(name) or fit.design.left_out.get(sf.REWARD, "")
        out.append(
            _curve_table(
                fit,
                C,
                grid,
                "point",
                label,
                key,
                seed,
                {"axis": clock},
                block_name=name,
                left_out=left,
            )
        )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


#: The value estimands: ``rew`` and each well's level, read as the rate
#: series reads them (the level less the mean of the day's wells with a
#: level).
WELL_LEVEL_ESTIMANDS: dict[int, str] = {w: f"well_level_{w}" for w in WELLS}


def simple_values(fit: DayFit) -> pd.DataFrame:
    """The simple coefficients per cell, with standard errors: ``rew`` (per
    raw unit, a 0/1 column) and each well's level as the well's deviation
    from the mean of the day's wells with a level (``well_level_<w>``). A
    value that cannot exist has NaN and its reason."""
    d = fit.design
    rows = []
    contrasts: dict[str, np.ndarray | str] = {}
    if REWARD_KEY in fit.model.terms:
        if sf.REWARD in d.coef_names:
            c = np.zeros(d.n_columns)
            c[d.coef_names.index(sf.REWARD)] = 1.0
            contrasts[sf.REWARD] = c
        else:
            contrasts[sf.REWARD] = sf.no_value(
                sf.TERM_LEFT_OUT, f"{REWARD_KEY}: {d.left_out.get(sf.REWARD, '')}"
            )
    if WELL_KEY in fit.model.terms:
        present = [w for w in WELLS if WELL_COLUMNS[w] in d.coef_names]
        for w, estimand in WELL_LEVEL_ESTIMANDS.items():
            if w not in present or len(present) < 2:
                reason = d.left_out.get(
                    WELL_COLUMNS[w], "fewer than two wells with a level"
                )
                contrasts[estimand] = sf.no_value(
                    sf.COEFFICIENT_LEFT_OUT, f"{reason}: {WELL_COLUMNS[w]}"
                )
                continue
            c = np.zeros(d.n_columns)
            for v in present:
                c[d.coef_names.index(WELL_COLUMNS[v])] -= 1.0 / len(present)
            c[d.coef_names.index(WELL_COLUMNS[w])] += 1.0
            contrasts[estimand] = c
    key_of = {
        estimand: REWARD_KEY if estimand == sf.REWARD else WELL_KEY
        for estimand in contrasts
    }
    for b in range(fit.cell_ids.size):
        for estimand, c in contrasts.items():
            estimate = se = np.nan
            if isinstance(c, str):
                why = c
            elif fit.status[b] != newton.CONVERGED:
                why = fit.why_no_value(b)
            elif fit.why_term_no_value(b, (key_of[estimand],)):
                why = fit.why_term_no_value(b, (key_of[estimand],))
            else:
                # the contrast on the columns it uses: a coefficient out of
                # the cell's fit elsewhere (a silent epoch's baseline, NaN)
                # does not reach it
                used = np.flatnonzero(c)
                beta = fit.beta[b, used]
                cov = fit.covariance[b][np.ix_(used, used)]
                if np.isfinite(beta).all() and np.isfinite(cov).all():
                    estimate = float(c[used] @ beta)
                    se = float(np.sqrt(c[used] @ cov @ c[used]))
                    why = ""
                else:
                    why = sf.no_value(
                        sf.COEFFICIENT_LEFT_OUT,
                        ", ".join(
                            d.coef_names[j] for j in used[~np.isfinite(beta)].tolist()
                        )
                        or "a covariance entry not finite",
                    )
            rows.append(
                {
                    **fit_key(fit, b),
                    "estimand_id": estimand,
                    "scale": "raw",
                    "estimate": estimate,
                    "se": se,
                    "why_no_value": why,
                }
            )
    return pd.DataFrame(rows)
