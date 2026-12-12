"""The mPFC series' table of models: the axes and bases, the terms, the models.

The series is built in the rate and content series' form
(``docs/rate_series.md``, ``docs/content_series.md``): a base in steps
(``B0`` to ``B6``), one model for each question, and one model with every
term (:data:`MODELS`, the one table of its models). The outcome is a cell's
spike count in each 2 ms row of a recording day (``rows.day_rows``), with
the offset ``log`` of the row's length, so a baseline is a log rate per
second. A day's design is built in ``design``, its fit in ``fit``, and
what is read from a fit in ``readings``.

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
  clocks' log axis and bases, ``series_form.clock_smooth`` over
  ``clock_basis`` of the run's settings, the arrival clock to the settings'
  ``arrival_range_s``; the weak prior on ``rew``
  and on each well's level; one 0/1 column per well with no reference well).
  Each curve sums to zero over the day's rows (the reward-effect curve over
  those with ``rew`` 1), as the rate series' curves over their unit's rows.
- ``s(lag, by = E_x)``: a kernel on an event set of ``rows.EVENT_SETS``.
  A row's term is the sum of the curve ``f`` over the set's events whose
  start lies within :data:`KERNEL_HALF_WIDTH_S` of the row, at the lag from
  the event's start to the row's center (``design.kernel_columns``). ``f`` is a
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
  (one of :data:`WEIGHTS`: ``current``, ``near_well``, ``near_trunk``,
  ``far_trunk``, ``rec`` or ``rew``) less the mean of ``m`` over the events the
  kernel is built from (the day's events of the set with a start and a value
  of ``m`` that reach at least one kept row; in a fold, one kept training
  row: ``design.centered_weights``), so that the unweighted kernel of the same set is
  the response at the mean ``m`` and the weighted one is the change per unit
  of ``m`` (not scaled by an SD). An event with no value of ``m`` is left out
  of the weighted kernel only, and counted.
- ``s(lag, arm, by = E_x)``: the place-difference term of a kind (Q-place,
  Q-place-content; :class:`PlaceTerm`), beside the kind's plain kernel ``g``.
  Nine arm-difference curves ``d_a`` over the lags, each event weighted by
  its share on arm ``a`` (:data:`SHARE_WEIGHTS`, ``rows.ARM_SHARES``), not
  centered, the nine held to sum to zero at every lag: the coefficients of
  the nine curves are ``(C kron I_K) gamma``, ``C`` the orthonormal
  sum-to-zero contrast of the arms in the term (:func:`place_contrast`),
  ``K`` a kernel's coefficients (mgcv's ``"sz"`` factor-smooth basis). One
  smoothing parameter for the term, its penalty ``I kron S`` on ``gamma``
  (``S`` the kernel's). An event's response is ``g + sum_a share_a d_a``, so
  an event wholly on arm ``a`` gets ``g + d_a`` and ``g`` is the equal-weight
  mean of the arms' responses. An arm whose share fails the support rule is
  left out of the term (the contrast is over the arms that remain) and takes
  ``g``; with fewer than two arms the term is left out. Why one term and one
  penalty, not one kernel per arm: with nine kernels in place of the plain
  kernel, each with its own penalty, each arm saw about a ninth of the
  events, REML flattened most of them to zero and one arm took the whole
  response (the limited simulated run, 2026-12-11).
- ``s(lag, by = own_spikes)``: the cell's own spike history, the last step
  of the base (``B6``). A row's term is the sum of a curve ``g`` over the
  cell's spikes in the bins of the epoch's time axis within
  :data:`OWN_MAX_LAG_S` before the row, whatever those bins are: rows of the
  same piece or of another, or bins that are not rows (the lead-in the day
  stores, ``rows.lead_in_bins``: the animal moving between two stops,
  the time before a visit); never a bin before the epoch's first, nor of
  another epoch (the project lead's decision M22, 2026-12-03). It is on the
  log axis ``log(lag + OWN_AXIS_CONSTANT_S)``, held at zero at
  :data:`OWN_MAX_LAG_S` with a second-difference penalty: the form of the
  rate series' event history (``rate.event_history``). Its columns are each
  cell's own (``design.OwnHistory``), made for a chunk of cells when the fitter
  asks; a row's columns do not depend on which rows a fit holds.

**The weak prior** (the project lead's decision, plan row M27: "a weak prior
on every direction that no smoothness penalty touches, plus reward and wells,
with one SD"): a Normal prior of mean 0 and SD ``settings.weak_prior_sd``
(:data:`MPFC_WEAK_PRIOR_SD` by default, :func:`default_settings`), held at
``settings.weak_log_penalty``, on ``rew``, each well's level and each curve's
penalty null space: the straight line of each clock curve (summing to zero
over its rows) and of the own history (through zero at 150 ms). Such a curve
has its coefficients in the eigenbasis of its penalty
(:func:`penalty_eigenbasis`, ``design.DayDesign.rotations``, :func:`own_basis`),
so its null coordinate has a held block of its own beside the REML block of
its penalized directions. A kernel's penalty has no null space and gets
nothing; the epochs' baselines have no prior. The prior keeps the fit of a
cell that never fires within 150 ms of its own spike finite (without it the
likelihood rises without bound along the own history's line).
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal

import numpy as np

from continuum_swr_replay.analysis.regression.constants import REML_GRID_CENTER
from continuum_swr_replay.analysis.regression.pspline import (
    PSplineBasis,
    difference_penalty,
    point_constraint,
)
from continuum_swr_replay.analysis.regression.reml import PenaltyBlock
from continuum_swr_replay.analysis.regression.terms import Category, Slope
from continuum_swr_replay.data_loaders.constants import (
    LEAF_ARMS,
    TRACK_SEGMENT_TO_PATCH,
    TRUNK_ARMS,
    WELL_ARMS,
)

from .. import series_form as sf
from . import rows as mr

__all__ = [
    "ALL_MODELS",
    "BASE",
    "KERNEL_GRID_S",
    "KERNEL_HALF_WIDTH_S",
    "KERNEL_KNOT_SPACING_S",
    "KERNEL_SETS",
    "KIND",
    "KernelTerm",
    "MATCHED",
    "PlaceTerm",
    "MODELS",
    "MPFC_WEAK_PRIOR_SD",
    "NULL_SPACE_SUFFIX",
    "MpfcModel",
    "OWN_AXIS_CONSTANT_S",
    "OWN_GRID_S",
    "OWN_KEY",
    "OWN_MAX_LAG_S",
    "OWN_N_BASIS",
    "OwnHistoryTerm",
    "PLACE",
    "PLACE_CONTENT",
    "PLACE_CONTENT_OMITS",
    "PLACE_SETS",
    "SHARE_LABELS",
    "SHARE_WEIGHTS",
    "START_LOG_PENALTY",
    "STEP_TOLERANCE",
    "STORED_TRANSFORM_ATOL",
    "TERMS",
    "VARIANTS",
    "WELL_COLUMNS",
    "check_orthonormal",
    "check_zero_at",
    "checked_eigenbasis",
    "checked_transform",
    "default_settings",
    "kernel_basis",
    "kernel_key",
    "lag_cells",
    "model_of",
    "model_terms",
    "on_base",
    "own_basis",
    "penalty_eigenbasis",
    "place_contrast",
    "place_key",
    "start_column_of",
]

#: The family's label in the records and tables (the rate and content
#: series' ``kind``): the outcome is one cell's spikes.
KIND = "mPFC cell"

# --- The axes and bases --------------------------------------------------------

#: The kernel's half-width (s): its lags run over ``[-0.25, 0.25]``
#: (``rows.KERNEL_HALF_WIDTH_S``, the rows' margin from excluded time).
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
#: has no effect in the model (``rows.OWN_HISTORY_REACH_S``, the reach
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
#: How far a stored transform given to a design may be from what it must
#: satisfy (orthonormal columns, a curve zero where its constraint makes it
#: zero, a penalty diagonal in the stored eigenvalues; the last relative to
#: the largest eigenvalue). A transform read back is the stored one exactly,
#: so this allows only the rounding of the checks' own products.
STORED_TRANSFORM_ATOL = 1e-8
#: How far the row steps of a day may differ from their median (relative):
#: the own history's lags are counted in rows of one length.
STEP_TOLERANCE = 0.01

#: The start column of each event set (``rows``): ``E_swr@lfp`` is
#: placed at each event's matched ripple start.
_START_COLUMN = {"E_swr@lfp": "lfp_start_s"}
#: The weights of a weighted kernel (``rows.nonlocal_event_sets``): the
#: event's content weights (``rows.ARM_WEIGHTS``: its shares on the content
#: series' places, the current well's arm, the other well of the current
#: patch, the current patch's trunk and the other patches' trunks, against
#: the far wells; and the share-weighted recency of the visited far wells),
#: and reward on the visit.
WEIGHTS: tuple[str, ...] = (*mr.ARM_WEIGHTS, "rew")
#: The weights of the place-difference term's curves: the event's share on
#: each of the nine arms (``rows.ARM_SHARES``). Not centered (module
#: docstring).
SHARE_WEIGHTS: tuple[str, ...] = mr.ARM_SHARES
#: Each share weight's plain name: the arm, leaf or trunk, and its well or
#: patch (``data_loaders.constants``: arm ``i`` of the six leaf arms ends at
#: well ``i``; the trunk arms join a patch to the center).
SHARE_LABELS: dict[str, str] = {
    **{f"arm_{a}": f"arm {a} (leaf arm, well {a})" for a in LEAF_ARMS},
    **{
        f"arm_{a}": f"arm {a} (trunk arm, patch {TRACK_SEGMENT_TO_PATCH[a]})"
        for a in TRUNK_ARMS
    },
}


def start_column_of(event_set: str) -> str:
    """The column of an event set's events that a kernel's lags are measured
    from: ``lfp_start_s`` for ``E_swr@lfp``, ``event_start_s`` otherwise."""
    return _START_COLUMN.get(event_set, "event_start_s")


def checked_transform(
    value: np.ndarray, shape: tuple[int, ...], what: str
) -> np.ndarray:
    """A stored transform given to a design, as a float array of the shape the
    design needs: a copy that cannot be written, so the design does not share
    the caller's array.

    Raises
    ------
    ValueError
        If its shape is not ``shape``; the message names ``what``.
    """
    array = np.array(value, dtype=float)
    if array.shape != shape:
        raise ValueError(
            f"the stored transform of {what} has shape {array.shape}, not {shape}"
        )
    array.setflags(write=False)
    return array


def check_orthonormal(Z: np.ndarray, what: str) -> None:
    """Refuse a stored transform whose columns are not orthonormal.

    Raises
    ------
    ValueError
        If ``Z' Z`` differs from the identity by more than
        :data:`STORED_TRANSFORM_ATOL`; the message names ``what``.
    """
    if not np.allclose(Z.T @ Z, np.eye(Z.shape[1]), rtol=0, atol=STORED_TRANSFORM_ATOL):
        raise ValueError(f"the stored transform of {what} is not orthonormal")


def check_zero_at(values: np.ndarray, what: str, where: str) -> None:
    """Refuse a stored constraint whose curve is not zero where the constraint
    makes it zero: ``values`` is the basis there times the constraint.

    Raises
    ------
    ValueError
        If an entry exceeds :data:`STORED_TRANSFORM_ATOL`; the message names
        ``what`` and ``where``.
    """
    if np.max(np.abs(values), initial=0.0) > STORED_TRANSFORM_ATOL:
        raise ValueError(f"the stored transform of {what} is not zero at {where}")


def checked_eigenbasis(
    Z: np.ndarray, eigenvalues: np.ndarray, penalty: np.ndarray, what: str
) -> int:
    """Check that a stored transform and the stored eigenvalues belong to a
    penalty, and give its null space's dimension.

    The penalty of a curve built with a stored transform is the stored
    eigenvalues' diagonal, so a transform that is transposed, scaled, or
    paired with another curve's eigenvalues would give columns whose penalty
    is not theirs. This check refuses it.

    Parameters
    ----------
    Z : np.ndarray, shape (n, q)
        The stored transform (a curve's rotation ``V``, ``n = q``; the own
        history's constraint).
    eigenvalues : np.ndarray, shape (q,)
    penalty : np.ndarray, shape (n, n)
        The penalty before the transform.
    what : str
        The term's name, for the messages.

    Returns
    -------
    int
        The number of zero eigenvalues (at least 1).

    Raises
    ------
    ValueError
        If the columns are not orthonormal; if the eigenvalues are not zero
        on a null space that comes first (at least one) and positive after it;
        if ``Z' penalty Z`` is not the eigenvalues' diagonal within
        :data:`STORED_TRANSFORM_ATOL` relative to the largest eigenvalue.
    """
    check_orthonormal(Z, what)
    n_null = int(np.sum(eigenvalues == 0.0))
    if (
        n_null == 0
        or np.any(eigenvalues[:n_null] != 0.0)
        or np.any(eigenvalues[n_null:] <= 0.0)
    ):
        raise ValueError(
            f"the stored eigenvalues of {what} are not zero on a null space "
            "that comes first and positive after it"
        )
    scale = max(1.0, float(eigenvalues.max()))
    if not np.allclose(
        Z.T @ penalty @ Z,
        np.diag(eigenvalues),
        rtol=0,
        atol=STORED_TRANSFORM_ATOL * scale,
    ):
        raise ValueError(
            f"the stored transform of {what} does not diagonalize its penalty "
            "to the stored eigenvalues"
        )
    return n_null


def kernel_basis(
    constraint: np.ndarray | None = None,
) -> tuple[PSplineBasis, np.ndarray, np.ndarray]:
    """The kernel's basis, its constraint and its penalty.

    Parameters
    ----------
    constraint : np.ndarray, shape (n_basis, n_basis - 2), optional
        A stored constraint (``design.DayTransforms.kernel``), taken as ``Z``
        in place of the one computed: a complete QR's last columns are any
        orthonormal basis of the space, so the stored one fixes the basis of
        the coefficients stored with it.

    Returns
    -------
    basis : PSplineBasis
        Cubic, knots every :data:`KERNEL_KNOT_SPACING_S` over
        ``[-KERNEL_HALF_WIDTH_S, KERNEL_HALF_WIDTH_S]``.
    Z : np.ndarray, shape (n_basis, n_basis - 2)
        Orthonormal; ``B Z`` is zero at both ends.
    S : np.ndarray, shape (n_basis - 2, n_basis - 2)
        ``Z' D2' D2 Z``, full rank.

    Raises
    ------
    ValueError
        If ``constraint`` is not of the shape above, is not orthonormal, or
        does not make the kernel zero at both ends.
    """
    h = KERNEL_HALF_WIDTH_S
    basis = PSplineBasis.from_spacing(-h, h, KERNEL_KNOT_SPACING_S)
    if constraint is None:
        ends = basis.design(np.array([-h, h]))
        Q, _ = np.linalg.qr(ends.T, mode="complete")
        Z = Q[:, 2:]
    else:
        Z = checked_transform(
            constraint, (basis.n_basis, basis.n_basis - 2), "the kernel constraint"
        )
        check_orthonormal(Z, "the kernel constraint")
        check_zero_at(
            basis.design(np.array([-h, h])) @ Z,
            "the kernel constraint",
            "the kernel's ends",
        )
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


def own_basis(
    stored: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[PSplineBasis, np.ndarray, np.ndarray]:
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

    Parameters
    ----------
    stored : tuple of np.ndarray, optional
        A stored constraint ``Z`` and the penalty's eigenvalues
        (``design.DayTransforms.own``), shapes ``(OWN_N_BASIS, OWN_N_BASIS -
        1)`` and ``(OWN_N_BASIS - 1,)``, taken in place of the ones computed
        (the complete QR of ``Z0`` and the eigenvectors ``V`` are defined up
        to a rotation): ``S`` is then the eigenvalues' diagonal.

    Returns
    -------
    basis : PSplineBasis
    Z : np.ndarray, shape (OWN_N_BASIS, OWN_N_BASIS - 1)
    S : np.ndarray, shape (OWN_N_BASIS - 1, OWN_N_BASIS - 1)
        Diagonal, ``S[0, 0]`` zero.

    Raises
    ------
    ValueError
        If ``stored`` is not of the shapes above, the constraint is not zero
        at the largest lag, or it does not diagonalize the penalty to the
        stored eigenvalues (:func:`checked_eigenbasis`).
    """
    c = OWN_AXIS_CONSTANT_S
    lo, hi = np.log(0.002 + c), np.log(OWN_MAX_LAG_S + c)
    basis = PSplineBasis(float(lo), float(hi), OWN_N_BASIS)
    if stored is not None:
        what = OwnHistoryTerm().name
        Z = checked_transform(stored[0], (OWN_N_BASIS, OWN_N_BASIS - 1), what)
        eigenvalues = checked_transform(stored[1], (OWN_N_BASIS - 1,), what)
        check_zero_at(basis.design(np.array([float(hi)])) @ Z, what, "the largest lag")
        checked_eigenbasis(Z, eigenvalues, difference_penalty(OWN_N_BASIS, 2), what)
        return basis, Z, np.diag(eigenvalues)
    Z0 = point_constraint(basis, float(hi))
    V, eigenvalues, _ = penalty_eigenbasis(
        Z0.T @ difference_penalty(OWN_N_BASIS, 2) @ Z0
    )
    return basis, Z0 @ V, np.diag(eigenvalues)


# --- The terms ---------------------------------------------------------------------


#: The event sets a kernel can be on: the day's sets and the matched-count
#: sets (``rows.MATCHED_EVENT_SETS``).
KERNEL_SETS: tuple[str, ...] = (*mr.EVENT_SETS, *mr.MATCHED_EVENT_SETS)


@dataclass(frozen=True)
class KernelTerm:
    """A kernel on an event set, optionally weighted.

    Attributes
    ----------
    event_set : str
        One of ``rows.EVENT_SETS``.
    weight : str or None
        One of :data:`WEIGHTS`; None for the unweighted kernel.
    """

    event_set: str
    weight: str | None = None

    def __post_init__(self) -> None:
        if self.event_set not in KERNEL_SETS:
            raise ValueError(f"event set must be one of {KERNEL_SETS}")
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


#: The kinds a place-difference term can be on.
PLACE_SETS: tuple[str, ...] = ("E_swr", "E_noswr")


@dataclass(frozen=True)
class PlaceTerm:
    """The place-difference term of a kind (module docstring): nine
    arm-difference curves on the event's shares on the arms, summing to zero,
    with one penalty.

    Attributes
    ----------
    event_set : str
        One of :data:`PLACE_SETS`.
    """

    event_set: str

    def __post_init__(self) -> None:
        if self.event_set not in PLACE_SETS:
            raise ValueError(f"event set must be one of {PLACE_SETS}")

    @property
    def name(self) -> str:
        """The design name: ``d(<set>:arm)``."""
        return f"d({self.event_set}:arm)"

    @property
    def start_column(self) -> str:
        """The events' column the lags are measured from."""
        return start_column_of(self.event_set)

    def arm_name(self, weight: str) -> str:
        """One arm's difference curve: ``d(<set>:arm_<a>)``."""
        return f"d({self.event_set}:{weight})"

    def response_name(self, weight: str) -> str:
        """The response to an event wholly on one arm, ``g + d_a``:
        ``k(<set>:arm_<a>)``."""
        return f"k({self.event_set}:{weight})"


def place_contrast(n_arms: int) -> np.ndarray:
    """The orthonormal sum-to-zero contrast of a place-difference term over
    ``n_arms`` arms: the normalized Helmert contrast, a closed form (no
    decomposition, so it is the same on every machine).

    Returns
    -------
    np.ndarray, shape (n_arms, n_arms - 1)
        Orthonormal columns, each summing to zero: column ``j`` is ``1`` on
        the first ``j + 1`` arms, ``-(j + 1)`` on arm ``j + 1``, zero after,
        divided by its norm.

    Raises
    ------
    ValueError
        If ``n_arms`` is below 2.
    """
    if n_arms < 2:
        raise ValueError(f"a contrast needs at least 2 arms: {n_arms}")
    C = np.zeros((n_arms, n_arms - 1))
    for j in range(n_arms - 1):
        C[: j + 1, j] = 1.0
        C[j + 1, j] = -(j + 1.0)
        C[:, j] /= np.sqrt((j + 1.0) * (j + 2.0))
    return C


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


def place_key(event_set: str) -> str:
    """A place-difference term's key: ``s(lag, arm, by = <set>)``."""
    return f"s(lag, arm, by = {event_set})"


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
START_LOG_PENALTY = REML_GRID_CENTER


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
            build=lambda settings: [sf.clock_smooth(sf.ARRIVAL, settings)],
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
                sf.clock_smooth(sf.ARRIVAL, settings, by=_REW, levels=(1,))
            ],
        ),
        sf.TermDefinition(
            LEAVING_KEY,
            "a curve over time until the final poke-out",
            reads=(sf.LEAVING,),
            build=lambda settings: [sf.clock_smooth(sf.LEAVING, settings)],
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
        *(_kernel_definition(event_set) for event_set in mr.MATCHED_EVENT_SETS),
        *(
            _kernel_definition(event_set, weight)
            for weight in WEIGHTS
            for event_set in ("E_swr", "E_noswr")
        ),
        *(
            sf.TermDefinition(
                place_key(event_set),
                f"the place-difference term of {event_set}: nine arm-difference "
                "curves over -250 to 250 ms, each event weighted by its share on "
                "the arm (not centered), summing to zero over the arms, one penalty",
                reads=("bin_start_s", "bin_end_s"),
                build=lambda settings, s=event_set: [PlaceTerm(s)],
            )
            for event_set in PLACE_SETS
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

#: The matched-count control's name.
MATCHED = "Q-lfp-only matched"
#: The place models' names (the project lead's decisions of 2026-12-11).
PLACE, PLACE_CONTENT = "Q-place", "Q-place-content"
#: The content weight of Q-content that Q-place-content leaves out: the far
#: trunks' share, which with the near trunk's is the share on the three
#: trunk arms, a sum the place-difference term already represents (``_QUESTIONS``).
PLACE_CONTENT_OMITS = "far_trunk"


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
    # The matched-count control (the project lead, 2026-12-03 16:40 PST,
    # "6. Yes"): the response to each kind estimated on as many events as the
    # ripple-only response, every other event with a kernel of its own
    # (``rows.matched_event_sets``). A reading model: in no comparison
    # and on the full base only.
    (
        MATCHED,
        tuple(kernel_key(s) for s in (*mr.MATCHED_EVENT_SETS, "E_lfp_only")),
        "Does an SWR with no non-local event change activity as often as the "
        "same number of SWR and No SWR events?",
        BASE,
    ),
    (
        "Q-lfp-start",
        (kernel_key("E_swr@lfp"), _NOSWR),
        "Is the non-local event's start a better alignment than its ripple's start?",
        BASE,
    ),
    (
        "Q-content",
        tuple(k for w in mr.ARM_WEIGHTS for k in _weighted(w)),
        "Does the response depend on how much of the event represents the arm of "
        "the current well, the other well of its patch, its patch's trunk, the "
        "other patches' trunks (each instead of the other patches' wells) and "
        "arms not visited recently?",
        "Q-kinds",
    ),
    (
        "Q-reward",
        _weighted("rew"),
        "Does it depend on reward on this visit?",
        "Q-kinds",
    ),
    # The place models (the project lead, 2026-12-11; the one-penalty
    # place-difference term, 2026-12-11, "try it"): Q-kinds and each kind's
    # place-difference term (module docstring). Q-kinds is Q-place with the
    # arm differences zero.
    (
        PLACE,
        tuple(place_key(s) for s in PLACE_SETS),
        "Does a unit respond differently depending on which arm the event represents?",
        "Q-kinds",
    ),
    # Q-place with the centered weights of Q-content but far_trunk: an
    # event's near_trunk + far_trunk is its share on the three trunk arms, so
    # a far_trunk kernel h is represented by the arm differences
    # d_a = h (1[a trunk] - 1/3) together with a shift of the kind's kernel
    # by h / 3 and a near_trunk kernel of -h; beside the place-difference
    # term it is identified only through the penalties, and it is left out.
    (
        PLACE_CONTENT,
        tuple(
            k for w in mr.ARM_WEIGHTS if w != PLACE_CONTENT_OMITS for k in _weighted(w)
        ),
        "Does the response depend on the arm the event represents beyond the "
        "arm's relation to the animal?",
        PLACE,
    ),
)

#: The joint model: Q-kinds and the terms of Q-lfp-only, Q-content and
#: Q-reward (not the place-difference terms of Q-place). The event's length is in no
#: model of the series (the project
#: lead, 2026-12-03, 16:40 PST "5. Take it out", 16:53 "Standalone length
#: can go").
_JOINT_OF = ("Q-lfp-only", "Q-content", "Q-reward")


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


#: The variants that are fitted: every question model but the matched-count
#: control, and the joint model, on the session base B0, and Q-kinds on B5.
VARIANTS: dict[str, MpfcModel] = {
    m.name: m
    for m in (
        *(
            on_base(name, "B0")
            for name, s in MODELS.items()
            if s.layer != "base" and name != MATCHED
        ),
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
    terms of the base, :class:`KernelTerm`, :class:`PlaceTerm` and
    :class:`OwnHistoryTerm`."""
    spec = model_of(model)
    return [piece for key in spec.terms for piece in TERMS[key].build(settings)]
