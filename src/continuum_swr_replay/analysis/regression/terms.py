"""Model terms and the design they build, the same for every session.

A model is a list of terms and, for the diagonal families, an intercept:

- :class:`Smooth`: a cubic P-spline of one column over a fixed range
  (:class:`.pspline.PSplineBasis`, clamped beyond it) with one sum-to-zero
  constraint on the pooled rows;
  with ``by``, one smooth for each level of a category, zero on the
  rows of the other levels. Its ``penalty`` is required: ``"none"`` (the same
  basis, unpenalized) or a fixed log penalty.
- :class:`LinearFunctional`: a smooth curve over lags whose column ``b`` is
  ``sum_l B_b(log l) r_l`` (``r_l`` the value at lag ``l``), with no constraint
  and the same required ``penalty``.
- :class:`SmoothSum`: a smooth curve ``f`` of one variable that enters a row
  as the sum of ``f`` over the row's values (a column of lists: for example
  the lags of a bin's past events on the curve's axis), so that column ``b``
  is ``sum_x B_b(x)``: zero for a row with no value, with no sum-to-zero
  constraint (optionally the curve is held at zero at one point, ``zero_at``,
  absorbed into the basis) and the same required ``penalty``. A value outside
  its range is refused. It is a lag functional to the fitting loop
  (kind ``"lag"``).
- :class:`Category`: one 0/1 column for each level but the reference and
  the levels declared ``uncoded``, whose rows are at the reference in the
  category's term and which stay levels for a ``by``. A
  missing value (None or NaN) makes its row missing; any other value outside
  the levels is an error. The reference level must have rows in every fit:
  without them the intercept (or, under the grouped softmax, the other
  levels) and the levels' columns are collinear, and the loop refuses the
  fit, naming it, the category and its reference level, whether or not the
  category is penalized (a penalty would hide the collinearity and split the
  levels by the prior alone). For a category that is a baseline (below), each
  session of a fit keeps the reference level, so the reference level must
  have rows in every session of the fit.
- :class:`Slope`: one column, or one for each level of a category.

A :class:`Category` and a :class:`Slope` take the same required ``penalty``
as a smooth. A fixed log penalty puts the identity on each of the term's
columns (each coded level; each level's slope), as its own penalty block: a
Normal prior of mean 0 on each coefficient, of SD
``exp(-rho / 2)`` (the inverse of :func:`log_penalty_from_prior_sd`). The coefficient is in the unit the
convention reports (a 0/1 step; one pooled SD of a continuous covariate, see
Standardization), so the prior SD is in that unit too. A category used only
as the ``by`` of another term is not a term: its ``penalty`` is not read.
- :class:`Offset`: ``log`` of a column (an exposure), the Poisson offset.

:func:`build_design` computes, once, from the pooled rows of the model (every
session's rows of the model and kind) what every session shares: the knots, the
sum-to-zero constraints, the penalties and the standardization of each slope.
Nothing pooled is computed per session. :meth:`Design.session` maps one
session's rows to its design matrix and offset.

Names. Every term and coefficient is named by one rule, which estimands and
records use to find them:

- a :class:`Smooth` is the term ``s(<column>)``, its columns
  ``s(<column>).<b>`` (``b`` from 0);
- a :class:`Slope` is the term and the coefficient ``<column>``;
- a :class:`LinearFunctional` is ``lf(<first lag column>..<last lag
  column>)``, its columns ``lf(...).<b>``; a :class:`SmoothSum` is
  ``lf(<column>)``;
- a :class:`Category` is the term ``<column>``, each level's coefficient
  ``<column>[<level>]``;
- a smooth or a slope fitted for one level of a category ``by`` appends
  ``:<by column>=<level>`` to its term name (``s(clock_s):role=current``,
  ``reward_fraction:role=current``), and its columns follow from it;
- the intercept is ``(Intercept)``.

Standardization (:func:`standardization`): each covariate of a design has one
scale and one centering reference, computed once over the pooled rows of every
level on which any :class:`Slope` of the design reads it (all rows for a slope
without ``by``), so that "per SD" means the same for every term of the
covariate. A covariate that is 0/1 on those rows enters as it is. Any other is
divided by its pooled standard deviation (population form, ``ddof = 0``), and a
slope fitted for each level of a category (an interaction) is first centered
at the pooled mean, the fixed reference; a slope alone is not centered.

The design check: the fitter limits each Newton step to ``MAX_STEP_LENGTH`` in
coefficient units, so a column whose values are all very small needs a
coefficient too large to reach in the steps allowed, and its fit ends at the
step limit. A term's size is its largest absolute value over the rows; a
smooth's columns are measured together, as one term. Only the terms whose
columns take values other than 0 and 1 are measured: a smooth, a lag
functional and a continuous slope (standardized, a slope can still be small
on the pooled rows that are not missing: when it shares its scale with a
slope of the covariate on another level, or when its spread lies on rows
missing for another term). On the pooled rows that are not missing, a term
below ``SMALLEST_COLUMN_SIZE`` is the caller's error (a units problem):
:func:`build_design` raises, naming it. In one session, a term below it on the
session's rows (:meth:`Design.small_terms`) fails the support rule in that
session and is made inactive. A term zero on every row of a session (a level
the session does not have, a term by such a level) is not small: the support
rule makes it inactive, a level or a slope by its counts, a smooth or a lag
functional because its columns are zero there.

Each term of a built design is described once, by a :class:`DesignTerm`: its
kind, columns, level, covariate, penalty block and the terms that leave a
session with it. The fitting loop and the support rule read these.

Baselines (design C, ``docs/design/2026-11-24-unit-of-fit.md``, section 4.1).
A model declares its baseline terms to :func:`build_design` (``baseline``):
the intercept (``(Intercept)``) or a :class:`Category` by its column. In a fit
of several sessions (:meth:`Design.for_sessions`) each baseline term is
replaced by one copy for each session, zero on the rows of the other sessions:
the intercept becomes one 0/1 column for each session, and each coded level of
a category one column for each session, so each session keeps the category's
reference level. A copy is named ``<name>@<animal>/<session_date>/<epoch>``
(``(Intercept)@a/20260101/02_r1``, ``arm[3]@a/20260101/02_r1``) and is a
``level`` term whose level is the base level and the session key
(``("(Intercept)", key)`` for the intercept, ``(column, value, key)`` for a
level), with no dependents and its ``group`` set to the key. So the loop
judges and drops it as a level, on its session's rows: an intercept copy that
fails the support rule, or that the refit leaves out, drops its session's rows
from the fit; a level copy that fails drops that level's rows in its session
only. This is the one statement of the rule; the loop (:mod:`.sessions`)
applies it. A model may state a baseline category's reference level for
each session (:meth:`Design.with_baseline_references`): in a fit of several
sessions each session's copies then code every level but its own reference,
named as above (a copy of the category's reference level, which the pooled
design has no column of, is that level's rows in the session), so that a
session's reference can be a level with rows that carry the response. The
fitted values do not depend on the reference where the likelihood is
unchanged by a constant added to every row of a session (the grouped
softmax), only the copies' coefficients do. A baseline carries no penalty, and no term may be fitted ``by`` a
baseline category (such a term could not leave one session's rows when that
session's copy of the level fails): :func:`build_design` refuses both. A
baseline is never tested and never read by a contrast. The collinearity
record projects the copies out, as it does the intercept, and neither the edf
nor :attr:`Design.term_columns` holds them. In a fit of one session nothing is
copied.

Day copies (``docs/design/2026-11-24-unit-of-fit.md``, section 4.1). A model
may declare tested categories whose coded levels are estimated for each
recording day inside a fit of several days (``per_day``, checked once, by
:meth:`Design.with_per_day`): only the column of a penalized :class:`Category`
term that is not a baseline (the coordinator's call, 2026-11-27, not the
lead's: no slope is copied until the families' coding of a tested 0/1 term is
decided). In a fit whose sessions span two days or more
(:meth:`Design.for_sessions`) each coded level of such a category is replaced
by one copy for each day (``unit_key(key, "day")``, in the order of the days'
first sessions), zero on the other days' rows, named
``<name>@<animal>/<session_date>`` (``role[current]@a/20260101``): a ``level``
term whose level is ``(column, value, day)``, with no dependents and its
``group`` set to the day's key. Unlike a baseline copy each day copy keeps the
base level's penalty, in its own block at the base level's log penalty, and it
is a column of its category's model term: the edf has an entry for each copy
and the category's total, and the collinearity record measures the copies
with the term (only the intercept and the baseline copies are projected out).
A term ``by`` the category stays shared: it reads the level's rows of every
day. The loop judges and drops a day copy as any level: one that fails the
support rule drops that level's rows on that day, counted under the copy's
name; the terms by the level keep their other rows. The category's reference
level must have rows on every day of the fit. A declared contrast reads such a
level as the plain mean of its active copies (:meth:`Design.contrast_on`): the
weight ``1/n`` on each of the ``n`` copies not left out, so the variance is
the exact ``c' V c``; with every copy left out it reads them all, and the
estimand has no value, for their cause (:meth:`Design.copies_of` lets a
caller count the copies left out). In a fit of one day nothing of the
category is copied, so the fit is the shared fit.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy import sparse

from continuum_swr_replay.tables.session_keys import SessionKey, unit_key

from .constants import check_log_penalty
from .pspline import PSplineBasis, point_constraint, sum_to_zero_constraint
from .record import FitRecord, PenaltySet
from .reml import PenaltyBlock

__all__ = [
    "INTERCEPT",
    "SMALLEST_COLUMN_SIZE",
    "ColumnsTooSmall",
    "SessionKey",
    "Category",
    "Design",
    "DesignCache",
    "DesignTerm",
    "LinearPredictor",
    "LinearFunctional",
    "Offset",
    "SessionDesign",
    "Slope",
    "Smooth",
    "SmoothSum",
    "Standardization",
    "UnitFitRefused",
    "build_design",
    "copy_name",
    "design_names",
    "log_penalty_from_prior_sd",
    "smooth_basis",
    "standardization",
    "term_name",
    "term_reads",
    "with_penalty",
]

#: The design check's threshold on a column's largest absolute value over a
#: session's rows. Measured (simulated designs of 600 rows: an intercept, three
#: N(0,1) columns and a P-spline of 7 columns, Poisson, Bernoulli and grouped
#: softmax, five seeds, each N(0,1) column multiplied in turn by 1e-4 to 1e-2,
#: fitted by ``reml.fit_at_penalties`` at log penalty 2): every fit whose column's
#: largest absolute value was 3.3e-3 or less ended at the step limit in at least
#: one case, and every fit at 6.0e-3 or more converged. 1e-2 is three times the
#: largest that failed.
SMALLEST_COLUMN_SIZE = 1e-2

#: The intercept's coefficient and term name.
INTERCEPT = "(Intercept)"


def copy_name(name: str, key: tuple) -> str:
    """The name of a copy of a term or coefficient for a group of a fit's
    rows: ``<name>@<animal>/<session_date>/<epoch>`` for a session's copy of a
    baseline, ``<name>@<animal>/<session_date>`` for a day's copy of a per-day
    level."""
    return f"{name}@{'/'.join(key)}"


Penalty = Literal["none"] | float


def _check_penalty(penalty: Penalty) -> None:
    """Raise unless ``penalty`` is ``"none"`` or a log penalty in the bounds."""
    if penalty == "none":
        return
    if isinstance(penalty, bool) or not isinstance(penalty, int | float):
        raise ValueError(f'penalty must be "none" or a log penalty, not {penalty!r}')
    check_log_penalty(penalty, "log penalty")


def log_penalty_from_prior_sd(sd: float) -> float:
    """The log penalty of a Normal prior of SD ``sd`` on one coefficient.

    The fit minimizes ``-l + exp(rho) b**2 / 2``, so a prior ``N(0, sd**2)``
    is ``rho = log(1 / sd**2)``. Under the Gaussian the penalty is on the
    scale of the residual sum of squares (:mod:`.reml`), so there ``sd`` is in
    units of the residual SD.

    Parameters
    ----------
    sd : float
        The prior SD, positive and finite, in the coefficient's unit.

    Returns
    -------
    float
    """
    if not (np.isfinite(sd) and sd > 0):
        raise ValueError(f"a prior SD must be positive and finite, not {sd}")
    return float(-2.0 * np.log(sd))


@dataclass(frozen=True)
class Category:
    """A category: one 0/1 column for each level but ``reference``.

    Every row's value must be one of ``levels``. A category is also the ``by``
    of a :class:`Smooth` or :class:`Slope`.

    Attributes
    ----------
    column : str
    levels : tuple
        Every value the column takes, in the order of its columns.
    reference : object
        The level without a column (absorbed by the intercept or, under the
        grouped softmax, by the other levels).
    penalty : "none" or float
        ``"none"`` for no penalty, else the fixed log penalty of the identity
        on each coded level's column (module docstring); not read when the
        category is only a ``by``.
    uncoded : tuple
        Levels, beside the reference, with no column of their own in the
        category's term: there their rows are at the reference. They stay
        levels for a ``by`` (a smooth or a slope can be fitted for one), and
        their rows are not the reference's rows when the loop asks for those.
        Use it only for a level that is an exact function of other terms
        (its coefficient is not a parameter of the model). It is not a way to
        merge a level into the reference, which the support rule refuses
        (:mod:`.support`). The fitter does not check that the level is such a
        function: the caller must check it on its rows. Empty by default:
        every level but the reference has a column.
    """

    column: str
    levels: tuple
    reference: object
    penalty: Penalty
    uncoded: tuple = ()

    def __post_init__(self) -> None:
        _check_penalty(self.penalty)
        object.__setattr__(self, "levels", tuple(self.levels))
        object.__setattr__(self, "uncoded", tuple(self.uncoded))
        if len(set(self.levels)) != len(self.levels):
            raise ValueError(f"{self.column}: levels repeat: {self.levels}")
        if self.reference not in self.levels:
            raise ValueError(
                f"{self.column}: reference {self.reference!r} not among the levels "
                f"{self.levels}"
            )
        if len(set(self.uncoded)) != len(self.uncoded):
            raise ValueError(f"{self.column}: uncoded levels repeat: {self.uncoded}")
        unknown = [level for level in self.uncoded if level not in self.levels]
        if unknown:
            raise ValueError(
                f"{self.column}: uncoded levels {unknown} not among the levels "
                f"{self.levels}"
            )
        if self.reference in self.uncoded:
            raise ValueError(
                f"{self.column}: the reference {self.reference!r} has no column "
                "already; it cannot be uncoded"
            )
        if not _coded(self):
            raise ValueError(
                f"{self.column}: no coded level: every level is the reference or "
                f"uncoded ({self.uncoded})"
            )


def _by_levels(by: Category | None, levels: tuple | None, name: str) -> tuple:
    """The levels of ``by`` a term is fitted for: ``levels``, or all."""
    if by is None:
        if levels is not None:
            raise ValueError(f"{name}: levels given without a by category")
        return ()
    if levels is None:
        return by.levels
    levels = tuple(levels)
    unknown = [level for level in levels if level not in by.levels]
    if unknown or not levels:
        raise ValueError(
            f"{name}: levels {levels} must be a non-empty subset of {by.column}'s "
            f"levels {by.levels}"
        )
    return levels


@dataclass(frozen=True)
class Smooth:
    """A cubic P-spline of ``column`` over ``[lo, hi]``, clamped beyond it.

    Attributes
    ----------
    column : str
    lo, hi : float
        The range of the knots (the same for every session).
    n_basis : int
        Basis functions before the sum-to-zero constraint (one fewer after).
    penalty : "none" or float
        ``"none"`` for no penalty, else the fixed log strength of the
        second-order difference penalty.
    by : Category or None
        One smooth for each of ``levels`` of this category, each zero on the
        rows of the other levels, with its own constraint and penalty.
    levels : tuple or None
        The levels of ``by`` that get a smooth; all when None.

    The sum-to-zero constraint is computed on the pooled rows (of the level).
    """

    column: str
    lo: float
    hi: float
    n_basis: int
    penalty: Penalty
    by: Category | None = None
    levels: tuple | None = None

    def __post_init__(self) -> None:
        _check_penalty(self.penalty)
        PSplineBasis(self.lo, self.hi, self.n_basis)
        object.__setattr__(
            self, "levels", _by_levels(self.by, self.levels, f"s({self.column})")
        )


@dataclass(frozen=True)
class LinearFunctional:
    """A smooth curve ``f`` over log lag, entering as ``sum_l f(log l) r_l``.

    Column ``b`` of the design is ``sum_l B_b(log l) r_l``, with ``r_l`` the
    value of ``lag_columns[l]`` (for reward history, 1 rewarded, 0 omitted).
    There is no sum-to-zero constraint.

    Attributes
    ----------
    lag_columns : tuple of str
        One column per lag, in the order of ``lags``.
    lags : tuple of int
        The lags (at least 1); the basis is over ``log(lags)``.
    lo, hi : float
        The range of the knots, on the log-lag scale.
    n_basis : int
    penalty : "none" or float
        As :class:`Smooth`.
    """

    lag_columns: tuple[str, ...]
    lags: tuple[int, ...]
    lo: float
    hi: float
    n_basis: int
    penalty: Penalty

    def __post_init__(self) -> None:
        object.__setattr__(self, "lag_columns", tuple(self.lag_columns))
        object.__setattr__(self, "lags", tuple(int(lag) for lag in self.lags))
        if len(self.lag_columns) != len(self.lags) or not self.lags:
            raise ValueError("one lag column per lag, at least one")
        if min(self.lags) < 1:
            raise ValueError(f"lags must be at least 1, not {self.lags}")
        _check_penalty(self.penalty)
        PSplineBasis(self.lo, self.hi, self.n_basis)


@dataclass(frozen=True)
class SmoothSum:
    """A cubic P-spline ``f`` of a variable over ``[lo, hi]``, entering a row
    as ``sum_x f(x)`` over the row's values.

    ``column`` holds a list of values for each row (a ``pandas`` column of
    ``pyarrow`` lists of floats; a missing list makes the row missing).
    Column ``b`` of the design is ``sum_x B_b(x)`` over the row's values, so
    a row with no value has zeros and a row with two values has the sum of
    their basis rows. There is no sum-to-zero constraint: the curve's level
    is the effect of one value against none. A value outside ``[lo, hi]`` is
    refused (not clamped): the caller cuts its values to the range.

    With ``zero_at``, the curve is held at zero there: the constraint
    ``f(zero_at) = 0`` is absorbed into the basis (``B Z``, with ``Z`` from
    ``pspline.point_constraint``, one column fewer) and the penalty is
    ``Z' P Z``, whose null space is the straight line through zero at
    ``zero_at``.

    Attributes
    ----------
    column : str
    lo, hi : float
        The range of the knots, on the variable's own scale.
    n_basis : int
        Basis functions before the constraint (one fewer after it).
    penalty : "none" or float
        As :class:`Smooth`.
    zero_at : float or None
        A point of ``[lo, hi]`` where the curve is zero; None for none.
    """

    column: str
    lo: float
    hi: float
    n_basis: int
    penalty: Penalty
    zero_at: float | None = None

    def __post_init__(self) -> None:
        _check_penalty(self.penalty)
        PSplineBasis(self.lo, self.hi, self.n_basis)
        if self.zero_at is not None and not self.lo <= self.zero_at <= self.hi:
            raise ValueError(
                f"lf({self.column}): zero_at {self.zero_at} outside [{self.lo}, "
                f"{self.hi}]"
            )


@dataclass(frozen=True)
class Slope:
    """A linear term in ``column``; with ``by``, one for each of ``levels``.

    Attributes
    ----------
    column : str
    penalty : "none" or float
        ``"none"`` for no penalty, else the fixed log penalty of the identity
        on the slope's column (on each level's, with ``by``).
    by : Category or None
    levels : tuple or None
        The levels of ``by`` that get a slope (the rows of the others are zero
        and their values are not read); all when None.
    support : str or None
        How the support rule counts the slope (``support.design_support``).
        None (the default): split at the median of its rows. A column name: a
        0/1 column of the rows that count, and the slope passes when enough
        units have such a row where its column is 0 and enough have one
        where it is not (``support.zero_split_support``): the rule for a
        column that is 0 on most rows, whose median split never passes. The
        design column is the same either way. Not with ``by``: a standardized
        slope by a category is centered (:class:`Standardization`), so its
        column is 0 on no row and the rule could not pass; the combination
        is refused for every column.
    """

    column: str
    penalty: Penalty
    by: Category | None = None
    levels: tuple | None = None
    support: str | None = None

    def __post_init__(self) -> None:
        _check_penalty(self.penalty)
        if self.by is not None and self.support is not None:
            raise ValueError(
                f"{self.column}: the zero-split support ({self.support!r}) is not "
                f"for a slope by a category ({self.by.column!r}): a standardized "
                "one is centered, so its column is 0 on no row"
            )
        object.__setattr__(
            self, "levels", _by_levels(self.by, self.levels, self.column)
        )


@dataclass(frozen=True)
class Offset:
    """The Poisson offset ``log(column)``, the column an exposure (> 0)."""

    column: str


Term = Smooth | LinearFunctional | SmoothSum | Category | Slope | Offset


class Standardization(NamedTuple):
    """A covariate's scale: ``x / sd``, or ``(x - reference) / sd`` for a
    slope in an interaction.

    Attributes
    ----------
    sd : float
        The pooled population standard deviation (``ddof = 0``).
    reference : float
        The pooled mean.
    """

    sd: float
    reference: float


def standardization(values: np.ndarray) -> Standardization | None:
    """The pooled standardization of a covariate.

    Parameters
    ----------
    values : np.ndarray, shape (n_rows,)
        The pooled rows' values (finite).

    Returns
    -------
    Standardization or None
        None for a 0/1 column, which enters as it is (never centered, never
        scaled).

    Raises
    ------
    ValueError
        If the values are constant.
    """
    values = np.asarray(values, dtype=float)
    if np.isin(values, (0.0, 1.0)).all():
        return None
    sd = float(np.std(values, ddof=0))
    if not sd > 0:
        raise ValueError("a constant column cannot be standardized")
    return Standardization(sd, float(np.mean(values)))


Kind = Literal["intercept", "level", "binary", "slope", "smooth", "lag"]

#: The kinds whose columns take values other than 0 and 1, so that they can be
#: below ``SMALLEST_COLUMN_SIZE`` (the design check measures only these).
_MEASURED = ("slope", "smooth", "lag")


@dataclass(frozen=True, eq=False)
class DesignTerm:
    """One term of a design as a session's fit judges it and removes it.

    Attributes
    ----------
    name : str
        A level's or a slope's coefficient name; a smooth's or a lag
        functional's term name; the intercept's. The support rule and the
        records name the term by it.
    term : str
        The model term it belongs to: a level's category (``role`` for
        ``role[previous]``); else ``name``. The edf and the collinearity are
        per model term.
    kind : {"intercept", "level", "binary", "slope", "smooth", "lag"}
        ``level`` a level of a :class:`Category`; ``binary`` a 0/1
        :class:`Slope`; ``slope`` a continuous :class:`Slope`; ``lag`` a
        :class:`LinearFunctional` or a :class:`SmoothSum`.
    columns : np.ndarray of int, shape (k,)
        Its design columns.
    level : tuple or None
        ``(column, value)``: the level a ``level`` codes, or the level a term
        ``by`` a category is fitted for; None otherwise.
    covariate : str or None
        The column a slope or a smooth reads; None otherwise.
    block : int or None
        Its penalty block's place in :attr:`Design.blocks`; None without a
        penalty. Each level of a penalized category has its own block.
    dependents : tuple of str
        For a level, the names of the terms fitted for it: when the level is
        removed from a session, its rows are dropped (not merged into the
        reference level) and these terms leave with it.
    group : tuple or None
        For a copy (module docstring), the key of the rows it is the term of:
        a session's key for a baseline copy, a day's key for a day copy;
        None otherwise.
    support : tuple or None
        For a slope with a stated support (``Slope.support``), ``(column,
        1)``: the key of the rows its support is counted on (in
        ``SessionDesign.level_rows``); None otherwise.
    """

    name: str
    term: str
    kind: Kind
    columns: np.ndarray
    level: tuple | None = None
    covariate: str | None = None
    block: int | None = None
    dependents: tuple[str, ...] = ()
    group: tuple | None = None
    support: tuple | None = None

    @property
    def is_copy(self) -> bool:
        """A copy of a term for one group of a fit's rows: a session's copy of
        a baseline, or a day's copy of a per-day level (module docstring)."""
        return self.group is not None

    @property
    def reads(self) -> tuple | None:
        """The level whose rows the term reads; None for every row (a level
        is judged on every row)."""
        return None if self.kind == "level" else self.level


@dataclass(frozen=True, eq=False)
class _Built:
    """A term as built on the pooled rows: its name, its design terms and how
    to compute its columns at any rows."""

    name: str
    term: Term
    design_terms: tuple[DesignTerm, ...]
    level: tuple | None = None  # (by column, level) for a term by a category
    basis: PSplineBasis | None = None
    constraint: np.ndarray | None = None
    penalty: np.ndarray | None = None  # a simple term's: on each column
    scale: Standardization | None = None

    @property
    def category(self) -> Category | None:
        """The category the term codes or is fitted by."""
        if isinstance(self.term, Category):
            return self.term
        return getattr(self.term, "by", None)

    @property
    def centered(self) -> bool:
        """A standardized slope by a category is centered at its reference."""
        return self.scale is not None and self.term.by is not None

    @property
    def log_penalty(self) -> float | None:
        """The fixed log penalty; None without one."""
        return None if self.penalty is None else float(self.term.penalty)

    def values(
        self, rows: pd.DataFrame, levels: _Levels, cache: DesignCache | None = None
    ) -> np.ndarray:
        """The term's columns at ``rows``, shape ``(n_rows, k)``; NaN where a
        value it reads is missing (a missing level of the category it codes
        or is fitted by, among them). With ``cache``, columns computed before
        for this piece at rows of the same values are read again (read-only)."""
        key = None
        if cache is not None:
            key = ("values", self.identity, levels.digest(self.reads))
            if key in cache._values:
                return cache._values[key]
        out = self._values(rows, levels)
        if self.category is not None:
            out[levels.index(self.category) < 0] = np.nan
        if key is not None:
            out.setflags(write=False)
            cache._values[key] = out
        return out

    @property
    def reads(self) -> tuple[str, ...]:
        """The columns of the rows the term's columns are computed from."""
        return _reads(self.term)

    @cached_property
    def identity(self) -> tuple:
        """What the term's columns depend on besides the rows: the term
        without its penalty (which they do not read), its level, its
        constraint and its scale."""
        constraint = None
        if self.constraint is not None:
            constraint = (
                self.constraint.shape,
                hashlib.blake2b(np.ascontiguousarray(self.constraint)).digest(),
            )
        term = self.term
        if not isinstance(term, Offset):
            term = with_penalty(term, "none")
        return (term, self.level, constraint, self.scale)

    def _values(self, rows: pd.DataFrame, levels: _Levels) -> np.ndarray:
        """:meth:`values` before the rows of a missing level are set to NaN."""
        term = self.term
        n = len(rows)
        if isinstance(term, Category):
            index = levels.index(term)
            return np.column_stack(
                [index == term.levels.index(level) for level in _coded(term)]
            ).astype(float)
        if isinstance(term, LinearFunctional):
            lags = rows[list(term.lag_columns)].to_numpy(dtype=float)
            return lags @ self.basis.design(np.log(np.asarray(term.lags, float)))
        if isinstance(term, SmoothSum):
            out = _summed_basis(rows[term.column], self.basis, term.column)
            return out if self.constraint is None else out @ self.constraint
        x = rows[term.column].to_numpy(dtype=float)
        if isinstance(term, Smooth):
            if self.level is None:
                return self._spline(x)
            inside = levels.rows(term.by, self.level[1])
            out = np.empty((n, self.constraint.shape[1]))
            # A row of another level is zero: the basis at 0 times 0, whose
            # signed zeros the rows of the level do not change.
            out[~inside] = 0.0 * self._spline(np.zeros(1))
            out[inside] = self._spline(x[inside])
            return out
        mask = (
            np.ones(n, dtype=bool)
            if self.level is None
            else levels.rows(term.by, self.level[1])
        )
        x = np.where(mask, x, 0.0)
        if self.scale is not None:
            reference = self.scale.reference if self.centered else 0.0
            x[mask] = (x[mask] - reference) / self.scale.sd
        return x[:, None]

    def _spline(self, x: np.ndarray) -> np.ndarray:
        """The constrained basis at ``x``, shape ``(n, k)``; NaN where ``x`` is
        not finite."""
        out = self.basis.design(np.nan_to_num(x)) @ self.constraint
        out[~np.isfinite(x)] = np.nan
        return out

    @property
    def columns(self) -> slice:
        """The term's design columns."""
        return slice(
            int(self.design_terms[0].columns[0]),
            int(self.design_terms[-1].columns[-1]) + 1,
        )

    def record(self) -> dict | None:
        """The term's basis record (C7 ``basis``); None for a term without one."""
        if self.basis is None:
            return None
        kind = {Smooth: "pspline", SmoothSum: "smooth_sum"}.get(
            type(self.term), "linear_functional"
        )
        return {
            "kind": kind,
            "knots": self.basis.knots.tolist(),
            "degree": self.basis.degree,
            "range": [self.basis.lo, self.basis.hi],
            "constraint": None if self.constraint is None else self.constraint.tolist(),
            # a smooth sum refuses a value outside its range
            "clamp": not isinstance(self.term, SmoothSum),
            **(
                {"zero_at": self.term.zero_at}
                if isinstance(self.term, SmoothSum)
                else {}
            ),
        }


def _reads(term: Term) -> tuple[str, ...]:
    """The columns of the rows a term reads: its column (its lag columns for
    a :class:`LinearFunctional`) and its ``by`` category's column."""
    out = (
        list(term.lag_columns) if isinstance(term, LinearFunctional) else [term.column]
    )
    if getattr(term, "by", None) is not None:
        out.append(term.by.column)
    if getattr(term, "support", None) is not None:
        out.append(term.support)
    return tuple(dict.fromkeys(out))


def term_reads(terms: Sequence[Term]) -> tuple[str, ...]:
    """The columns of the rows that the design of ``terms`` reads, each once,
    in the order of the terms (an offset's exposure among them): the columns
    :func:`build_design` and :meth:`Design.build` read."""
    out = [
        c for t in terms for c in ((t.column,) if isinstance(t, Offset) else _reads(t))
    ]
    return tuple(dict.fromkeys(out))


def _column_digest(column: pd.Series) -> bytes:
    """A digest of one column's values (with its dtype and length): equal
    digests mean equal values, so a piece computed from one column is the
    piece of the other. A column of lists is digested by what a smooth sum
    reads: each row's list length, missing lists and the values."""
    h = hashlib.blake2b(digest_size=20)
    dtype = column.dtype
    h.update(f"{dtype}|{len(column)}".encode())
    if isinstance(dtype, pd.ArrowDtype) and pa.types.is_list(dtype.pyarrow_dtype):
        lists = pa.array(column.array)
        if isinstance(lists, pa.ChunkedArray):
            lists = lists.combine_chunks()
        for part in (
            lists.value_lengths().fill_null(0).to_numpy(zero_copy_only=False),
            lists.is_null().to_numpy(zero_copy_only=False),
            lists.flatten().to_numpy(zero_copy_only=False),
        ):
            part = np.ascontiguousarray(part)
            h.update(f"{part.dtype}|{part.size}".encode())
            h.update(part)
        return h.digest()
    values = column.to_numpy()
    if values.dtype == object:
        values = pd.util.hash_pandas_object(column, index=False).to_numpy()
    h.update(np.ascontiguousarray(values))
    return h.digest()


class DesignCache:
    """Pieces of designs built once and read again, by every design build
    given this cache (:func:`build_design`, :meth:`Design.build`).

    Two kinds of piece are kept: a smooth's sum-to-zero constraint on the
    pooled rows it was built on, and a term's columns at the rows they were
    computed on. Each is keyed by the term without its penalty (which neither
    reads), its level, its constraint and scale, and a digest of the values of
    the columns it reads at those rows (:func:`_column_digest`). So a piece is
    read again only for the same term at rows of the same values, in the
    same order: a design built with the cache is the design built without it,
    to the bit. The pieces are read-only arrays, kept until the cache is
    dropped or cleared; a design built with it does not keep it.

    One cache serves the fits of one set of rows: the models of a unit (each
    piece computed once for all the models that have the term), the two event
    kinds (their rows are the same bins: the terms that do not read the kind
    are shared) and a unit's design rows and fit rows.
    """

    def __init__(self) -> None:
        self._constraints: dict[tuple, np.ndarray] = {}
        self._values: dict[tuple, np.ndarray] = {}

    def clear(self) -> None:
        """Drop every piece."""
        self._constraints.clear()
        self._values.clear()

    @property
    def nbytes(self) -> int:
        """The bytes of the pieces kept."""
        return sum(
            a.nbytes for d in (self._constraints, self._values) for a in d.values()
        )

    def __len__(self) -> int:
        return len(self._constraints) + len(self._values)


def _summed_basis(column: pd.Series, basis: PSplineBasis, name: str) -> np.ndarray:
    """``sum_x B_b(x)`` over each row's values of a column of lists, shape
    ``(n_rows, n_basis)``; NaN for a missing list or a value not finite.

    The basis rows of all the values are summed into their rows by a sparse
    product (the rows' incidence times the sparse basis), so no array of
    values by basis functions is formed.
    """
    dtype = column.dtype
    if not (isinstance(dtype, pd.ArrowDtype) and pa.types.is_list(dtype.pyarrow_dtype)):
        raise ValueError(f"{name}: a smooth sum reads a column of lists, not {dtype}")
    lists = pa.array(column.array)
    if isinstance(lists, pa.ChunkedArray):
        lists = lists.combine_chunks()
    lengths = lists.value_lengths().fill_null(0).to_numpy(zero_copy_only=False)
    values = lists.flatten().to_numpy(zero_copy_only=False).astype(float)
    finite = np.isfinite(values)
    outside = finite & ((values < basis.lo) | (values > basis.hi))
    if outside.any():
        raise ValueError(
            f"{name}: {int(outside.sum())} value(s) outside the smooth sum's range "
            f"[{basis.lo}, {basis.hi}] (first {values[outside][0]!r}); a smooth "
            "sum does not clamp: cut the values to the range first"
        )
    indptr = np.concatenate([[0], np.cumsum(lengths)])
    incidence = sparse.csr_matrix(
        (finite.astype(float), np.arange(values.size), indptr),
        shape=(len(column), values.size),
    )
    out = (incidence @ basis.sparse_design(np.where(finite, values, 0.0))).toarray()
    row_of = np.repeat(np.arange(len(column)), lengths)
    out[row_of[~finite]] = np.nan
    out[lists.is_null().to_numpy(zero_copy_only=False)] = np.nan
    return out


def _coded(category: Category) -> list:
    """The levels with a column: every level but the reference and the
    uncoded levels."""
    return [
        level
        for level in category.levels
        if level != category.reference and level not in category.uncoded
    ]


class _Levels:
    """Each category's level at a set of rows, read and checked once.

    ``index(category)`` is each row's place in ``category.levels``, -1 where
    the value is missing (None or NaN: the row is missing); any other value
    outside the levels is an error. ``rows(category, value)`` is the rows of
    one level.
    """

    def __init__(self, rows: pd.DataFrame) -> None:
        self._frame = rows
        self._index: dict[Category, np.ndarray] = {}
        self._digests: dict[str, bytes] = {}

    def digest(self, columns: Sequence[str]) -> tuple[bytes, ...]:
        """The digests of the rows' ``columns`` (:func:`_column_digest`),
        each computed once."""
        for column in columns:
            if column not in self._digests:
                self._digests[column] = _column_digest(self._frame[column])
        return tuple(self._digests[column] for column in columns)

    def index(self, category: Category) -> np.ndarray:
        """Each row's place in ``category.levels``; -1 for a missing value."""
        if category not in self._index:
            self._index[category] = _level_index(self._frame, category)
        return self._index[category]

    def rows(self, category: Category, value: object) -> np.ndarray:
        """True for a row whose ``category`` is ``value``."""
        return self.index(category) == category.levels.index(value)


def _level_index(rows: pd.DataFrame, category: Category) -> np.ndarray:
    """Each row's place in ``category.levels``, shape ``(n_rows,)``: -1 for a
    missing value (None or NaN); a value outside the levels is an error."""
    values = rows[category.column]
    missing = values.isna().to_numpy()
    index = pd.Index(list(category.levels)).get_indexer(values)
    index[missing] = -1
    unknown = (index == -1) & ~missing
    if unknown.any():
        raise ValueError(
            f"{category.column}: values outside the levels {category.levels}: "
            f"{sorted(map(str, set(values.to_numpy()[unknown])))}"
        )
    return index


def term_name(term: Term, level: object = None) -> str:
    """The design name of a term, the one rule by which :func:`build_design`
    names its design terms (and a held penalty names its curve):
    ``s(<column>)`` for a smooth, ``lf(<first>..<last>)`` for a lag
    functional of its lag columns, ``lf(<column>)`` for a smooth sum, the
    column for a slope or a category. With ``level``: a smooth's or a
    slope's piece on that level of its ``by`` (``s(<column>):<by>=<level>``,
    ``<column>:<by>=<level>``), a category's coded level
    (``<column>[<level>]``, its coefficient name).

    Raises
    ------
    ValueError
        If ``level`` is given for a term without a ``by`` (or a lag
        functional), or the term is an :class:`Offset` (not a design term).
    """
    if isinstance(term, Offset):
        raise ValueError(f"an offset ({term.column}) is not a design term")
    if isinstance(term, SmoothSum | LinearFunctional):
        if level is not None:
            raise ValueError(f"a lag functional has no level: {level!r}")
        if isinstance(term, SmoothSum):
            return f"lf({term.column})"
        return f"lf({term.lag_columns[0]}..{term.lag_columns[-1]})"
    if isinstance(term, Category):
        return term.column if level is None else f"{term.column}[{level}]"
    base = f"s({term.column})" if isinstance(term, Smooth) else term.column
    if level is None:
        return base
    if term.by is None:
        raise ValueError(f"{base} has no by: no level {level!r}")
    return f"{base}:{term.by.column}={level}"


def design_names(term: Term) -> tuple[str, ...]:
    """The names of the design terms a term builds (:func:`term_name`): one
    per level of a ``by``, one for each coded level of a category, none for
    an offset."""
    if isinstance(term, Offset):
        return ()
    if isinstance(term, Category):
        return tuple(term_name(term, level) for level in _coded(term))
    if isinstance(term, Smooth | Slope) and term.by is not None:
        return tuple(term_name(term, level) for level in term.levels)
    return (term_name(term),)


def with_penalty(term: Term, log_penalty: Penalty) -> Term:
    """``term`` at another penalty (``"none"`` or a log penalty)."""
    if isinstance(term, Offset):
        raise ValueError(f"an offset ({term.column}) has no penalty")
    if isinstance(term, Smooth | Slope) and term.by is None:
        # a term without a by keeps no levels (its check refuses any given)
        return replace(term, penalty=log_penalty, levels=None)
    return replace(term, penalty=log_penalty)


def smooth_basis(term: Smooth, x: np.ndarray) -> np.ndarray:
    """A smooth's columns at ``x`` with its sum-to-zero constraint computed on
    ``x`` itself: its basis (``term.lo``, ``term.hi``, ``term.n_basis``),
    clamped to its range, as :func:`build_design` builds it on pooled rows
    ``x``. Its ``by`` is not read.

    Parameters
    ----------
    term : Smooth
    x : np.ndarray, shape (n_rows,)
        Values of the smooth's column, finite.

    Returns
    -------
    np.ndarray, shape (n_rows, term.n_basis - 1)
    """
    return PSplineBasis(term.lo, term.hi, term.n_basis).constrained(x).design


def _build_term(
    term: Term,
    pooled: pd.DataFrame,
    scales: dict[str, Standardization | None],
    levels: _Levels,
    cache: DesignCache | None = None,
) -> list[_Built]:
    """The built pieces of one term (one per level of a ``by``), their design
    terms' columns numbered from 0 within the piece."""
    if isinstance(term, Category):
        return [_build_category(term, levels)]
    if isinstance(term, LinearFunctional | SmoothSum):
        return [_build_lag(term)]
    by_levels = term.levels if term.by is not None else (None,)
    if isinstance(term, Smooth):
        return [
            _build_smooth(term, level, pooled, levels, cache) for level in by_levels
        ]
    return [_build_slope(term, level, scales) for level in by_levels]


def _build_category(term: Category, levels: _Levels) -> _Built:
    """A category: one level column for each coded level."""
    levels.index(term)
    kinds = tuple(
        DesignTerm(
            term_name(term, level),
            term.column,
            "level",
            np.array([j]),
            level=(term.column, level),
        )
        for j, level in enumerate(_coded(term))
    )
    return _Built(term.column, term, kinds, penalty=_identity(term))


def _build_lag(term: LinearFunctional | SmoothSum) -> _Built:
    """A lag functional: its basis over the log lags (a smooth sum: over its
    variable)."""
    name = term_name(term)
    basis = PSplineBasis(term.lo, term.hi, term.n_basis)
    Z = None
    if isinstance(term, SmoothSum) and term.zero_at is not None:
        Z = point_constraint(basis, term.zero_at)
    n_columns = term.n_basis if Z is None else Z.shape[1]
    kind = DesignTerm(name, name, "lag", np.arange(n_columns))
    penalty = None
    if term.penalty != "none":
        penalty = basis.penalty() if Z is None else Z.T @ basis.penalty() @ Z
    return _Built(name, term, (kind,), basis=basis, constraint=Z, penalty=penalty)


def _build_smooth(
    term: Smooth,
    level: object,
    pooled: pd.DataFrame,
    levels: _Levels,
    cache: DesignCache | None = None,
) -> _Built:
    """A smooth, or its piece on one level of its ``by``: the sum-to-zero
    constraint on the pooled rows (of the level; with ``cache``, read again
    when made before on rows of the same values), and the penalty ``Z' P Z``."""
    name = term_name(term, level)
    basis = PSplineBasis(term.lo, term.hi, term.n_basis)
    key = None
    if cache is not None:
        key = (
            "constraint",
            with_penalty(term, "none"),
            level,
            levels.digest(_reads(term)),
        )
    if key is not None and key in cache._constraints:
        Z = cache._constraints[key]
    else:
        x = pooled[term.column].to_numpy(dtype=float)
        if level is not None:
            x = x[levels.rows(term.by, level)]
        x = _finite(x, name)
        Z = sum_to_zero_constraint(basis.design(x))
        if key is not None:
            Z.setflags(write=False)
            cache._constraints[key] = Z
    level_key = None if level is None else (term.by.column, level)
    kind = DesignTerm(
        name,
        name,
        "smooth",
        np.arange(term.n_basis - 1),
        level=level_key,
        covariate=term.column,
    )
    penalty = None if term.penalty == "none" else Z.T @ basis.penalty() @ Z
    return _Built(
        name, term, (kind,), level_key, basis=basis, constraint=Z, penalty=penalty
    )


def _build_slope(
    term: Slope, level: object, scales: dict[str, Standardization | None]
) -> _Built:
    """A slope, or its piece on one level of its ``by``: 0/1 unscaled, a
    continuous column standardized."""
    name = term_name(term, level)
    scale = scales[term.column]
    level_key = None if level is None else (term.by.column, level)
    kind = DesignTerm(
        name,
        name,
        "binary" if scale is None else "slope",
        np.arange(1),
        level=level_key,
        covariate=term.column,
        support=None if term.support is None else (term.support, 1),
    )
    return _Built(name, term, (kind,), level_key, scale=scale, penalty=_identity(term))


def _identity(term: Category | Slope) -> np.ndarray | None:
    """A simple term's penalty on each of its columns: the identity; None
    without a penalty."""
    return None if term.penalty == "none" else np.eye(1)


def _covariate_scales(
    terms: Sequence[Term], pooled: pd.DataFrame, levels: _Levels
) -> dict[str, Standardization | None]:
    """Each slope covariate's one standardization: over the pooled rows of
    every level on which any slope of the covariate reads it."""
    reads: dict[str, np.ndarray] = {}
    for term in terms:
        if not isinstance(term, Slope):
            continue
        rows = np.ones(len(pooled), dtype=bool)
        if term.by is not None:
            index = levels.index(term.by)
            rows = np.isin(index, [term.by.levels.index(lv) for lv in term.levels])
        reads[term.column] = reads.get(term.column, np.zeros(len(pooled), bool)) | rows
    return {
        column: standardization(
            _finite(pooled[column].to_numpy(dtype=float)[rows], column)
        )
        for column, rows in reads.items()
    }


def _finite(x: np.ndarray, name: str) -> np.ndarray:
    """``x``, checked non-empty and finite."""
    if x.size == 0:
        raise ValueError(f"{name}: no pooled rows")
    if not np.isfinite(x).all():
        raise ValueError(
            f"{name}: {np.sum(~np.isfinite(x))} pooled rows not finite; drop "
            "the rows with missing values before building the design"
        )
    return x


#: The rows of a design read at once by the design check (a maximum is exact
#: in any order).
_CHUNK_ROWS = 65536


def _column_sizes(X: np.ndarray) -> np.ndarray:
    """Each column's largest absolute value over the rows of ``X``, shape
    ``(p,)`` (0 with no rows), read in chunks of rows: no temporary of the
    design's size."""
    size = np.zeros(X.shape[1])
    for start in range(0, X.shape[0], _CHUNK_ROWS):
        np.maximum(size, np.abs(X[start : start + _CHUNK_ROWS]).max(axis=0), out=size)
    return size


def _small_terms(
    X: np.ndarray, terms: Sequence[DesignTerm], size: np.ndarray | None = None
) -> dict[str, float]:
    """The design check on the rows of ``X``: each term of a measured kind
    whose largest absolute value is above zero and below
    ``SMALLEST_COLUMN_SIZE``, with that value (a smooth's columns measured
    together, as one term). ``size``: :func:`_column_sizes` of ``X``, when
    the caller has it."""
    size = _column_sizes(X) if size is None else size
    return _below_smallest(
        lambda term: float(np.max(size[term.columns], initial=0.0)), terms
    )


def _below_smallest(
    largest: Callable[[DesignTerm], float], terms: Sequence[DesignTerm]
) -> dict[str, float]:
    """Each measured term, in the check's order, whose largest absolute value
    (``largest(term)``) is above zero and below ``SMALLEST_COLUMN_SIZE``,
    with that value."""
    out = {}
    for term in _check_order(terms):
        size = largest(term)
        if 0.0 < size < SMALLEST_COLUMN_SIZE:
            out[term.name] = size
    return out


def _check_order(terms: Sequence[DesignTerm]) -> list[DesignTerm]:
    """The measured terms, the smooths and lag functionals first."""
    measured = [t for t in terms if t.kind in _MEASURED]
    return sorted(measured, key=lambda t: t.kind == "slope")


class SessionDesign(NamedTuple):
    """A design built at a set of rows (:meth:`Design.build`).

    Attributes
    ----------
    X : np.ndarray, shape (n_rows, p)
        NaN where a value read is missing.
    offset : np.ndarray or None, shape (n_rows,)
        ``log`` of the exposure (NaN where it is not positive); None without
        an :class:`Offset`.
    missing : np.ndarray of bool, shape (n_rows,)
        True for a row with a missing value the design reads.
    level_rows : dict of tuple to np.ndarray of bool
        ``(column, value)`` -> the rows of that level, for every level a
        design term codes or is fitted for, and every uncoded level of a
        category term.
    """

    X: np.ndarray
    offset: np.ndarray | None
    missing: np.ndarray
    level_rows: dict[tuple, np.ndarray]


class LinearPredictor(NamedTuple):
    """A fit's linear predictor at rows of one of its sessions
    (:meth:`Design.linear_predictor`).

    Attributes
    ----------
    eta : np.ndarray, shape (n_rows,)
        ``X @ beta``, without the offset; NaN on a row with a missing value.
    offset : np.ndarray or None, shape (n_rows,)
        ``log`` of the exposure; None without an :class:`Offset`.
    missing : np.ndarray of bool, shape (n_rows,)
        True for a row with a missing value the design reads.
    built : SessionDesign
        The design built at the rows (its ``X`` and ``level_rows``).
    """

    eta: np.ndarray
    offset: np.ndarray | None
    missing: np.ndarray
    built: SessionDesign


@dataclass(frozen=True)
class Design:
    """The terms of a model as built on its pooled rows (:func:`build_design`).

    Attributes
    ----------
    terms : tuple of DesignTerm
        One per term as a session's fit judges it, in column order: the
        intercept, each level of a category, each slope, smooth and lag
        functional (one per level of a ``by``).
    coef_names : tuple of str
        One per design column, in order.
    blocks : tuple of PenaltyBlock
        One per term with a fixed penalty, in the order of the terms; a
        penalized category has one per coded level.
    log_penalties : np.ndarray, shape (n_blocks,)
        Each block's fixed log penalty.
    offset : Offset or None
    baseline : tuple of str
        The baseline terms (module docstring): ``(Intercept)`` or a category's
        column.
    sessions : tuple of SessionKey
        The sessions of a fit whose terms are copied (:meth:`for_sessions`);
        empty for the design of the pooled rows.
    per_day : tuple of str
        The categories whose coded levels are copied for each day in a fit of
        several days (module docstring, "Day copies"; :meth:`with_per_day`).
    baseline_references : tuple of (str, SessionKey, object)
        A baseline category's reference level in a session, where the model
        states one (module docstring, "Baselines";
        :meth:`with_baseline_references`): ``(column, session key, level)``.
    """

    terms: tuple[DesignTerm, ...]
    coef_names: tuple[str, ...]
    blocks: tuple[PenaltyBlock, ...]
    log_penalties: np.ndarray
    offset: Offset | None
    _built: tuple[_Built, ...] = field(repr=False)
    baseline: tuple[str, ...] = ()
    sessions: tuple[SessionKey, ...] = ()
    per_day: tuple[str, ...] = ()
    baseline_references: tuple[tuple[str, SessionKey, object], ...] = ()
    # A design with copies: the design of the pooled rows, and for each column
    # the base column it copies (-1: the rows of the copy's level, a level the
    # pooled design has no column of; :meth:`with_baseline_references`).
    _base: Design | None = field(default=None, repr=False)
    _source: np.ndarray | None = field(default=None, repr=False)

    @cached_property
    def by_name(self) -> dict[str, DesignTerm]:
        """Term name -> its :class:`DesignTerm`."""
        return {term.name: term for term in self.terms}

    @cached_property
    def column_terms(self) -> tuple[DesignTerm, ...]:
        """Each design column's :class:`DesignTerm`, in column order."""
        return tuple(term for term in self.terms for _ in term.columns)

    def term_of(self, coef_name: str) -> DesignTerm:
        """The :class:`DesignTerm` of a coefficient, by its name.

        Raises
        ------
        KeyError
            If the design has no such coefficient.
        """
        if coef_name not in self._coef_index:
            raise KeyError(f"the design has no coefficient {coef_name!r}")
        return self.column_terms[self._coef_index[coef_name]]

    @cached_property
    def _coef_index(self) -> dict[str, int]:
        return {name: j for j, name in enumerate(self.coef_names)}

    def column_sd(self, column: str) -> float:
        """The SD by which the design divides a slope's column: the
        column's standardization (:meth:`standardization_record`), or 1 for
        a 0/1 column, which enters as it is (:func:`standardization`).

        Only a 0/1 column has SD 1 by rule: a continuous slope's column must
        have its SD in the record.

        Raises
        ------
        ValueError
            If a continuous slope reads ``column`` and the record has no SD
            for it, or no slope of the design reads ``column``.
        """
        entry = self.standardization_record().get(column)
        if entry is not None:
            return float(entry["sd"])
        kinds = {t.kind for t in self.terms if t.covariate == column}
        if "slope" in kinds:
            raise ValueError(
                f"{column!r} is read by a continuous slope but has no SD in the "
                "design's standardization record (only a 0/1 column enters with "
                "SD 1)"
            )
        if "binary" in kinds:
            return 1.0
        raise ValueError(f"no slope of the design reads {column!r}")

    @property
    def categories(self) -> tuple[Category, ...]:
        """The :class:`Category` terms, in order (a category that is only the
        ``by`` of another term is not a term)."""
        return tuple(b.term for b in self._built if isinstance(b.term, Category))

    @property
    def intercept_column(self) -> int | None:
        """The intercept's column (0); None without one."""
        return 0 if self.terms and self.terms[0].kind == "intercept" else None

    def is_baseline_copy(self, term: DesignTerm) -> bool:
        """``term`` is a session's copy of a baseline (a day copy is not)."""
        return term.is_copy and term.term in self.baseline

    @property
    def term_columns(self) -> dict[str, np.ndarray]:
        """Model term name -> its column indices, in column order (the
        intercept and the baseline copies are not terms; a day copy is a
        column of its category's term)."""
        out: dict[str, list[np.ndarray]] = {}
        for term in self.terms:
            if term.kind != "intercept" and not self.is_baseline_copy(term):
                out.setdefault(term.term, []).append(term.columns)
        return {name: np.concatenate(parts) for name, parts in out.items()}

    @property
    def projected_columns(self) -> list[int]:
        """The columns the collinearity record projects out, in column order:
        the intercept's, or every baseline copy's (module docstring)."""
        return [
            int(j)
            for term in self.terms
            if term.kind == "intercept" or self.is_baseline_copy(term)
            for j in term.columns
        ]

    def session_baselines(self) -> dict[tuple, list[str]]:
        """Session key -> the coefficient names of its baseline copies, in
        column order; empty without copies."""
        out: dict[tuple, list[str]] = {key: [] for key in self.sessions}
        for term in self.terms:
            if self.is_baseline_copy(term):
                out[term.group] += [self.coef_names[j] for j in term.columns]
        return out

    def baseline_read(self, c: np.ndarray) -> list[str]:
        """The coefficients of a baseline term on which ``c`` (shape
        ``(n_coef,)``, over :attr:`coef_names`) is not zero."""
        return [
            self.coef_names[j]
            for j in np.flatnonzero(c)
            if self.column_terms[j].term in self.baseline
        ]

    @staticmethod
    def copies_of(name: str, coef_names: Sequence[str]) -> list[str]:
        """The copies of the coefficient ``name`` among a fit's
        ``coef_names`` (those named ``<name>@...``), in their order."""
        prefix = f"{name}@"
        return [n for n in coef_names if n.startswith(prefix)]

    def contrast_on(
        self,
        c: np.ndarray,
        coef_names: Sequence[str],
        left_out: Mapping[str, str] | Sequence[str] = (),
    ) -> np.ndarray:
        """``c`` over this design's coefficients as a contrast of a fit whose
        coefficients are ``coef_names`` (a fit of one unit, whose copies
        replace the design's baselines and per-day levels), by name.

        An entry on a coefficient of the fit maps to it. An entry on a
        per-day level copied in the fit reads the plain mean of its active
        copies (module docstring, "Day copies"): ``c_j / n`` on each of the
        ``n`` copies not in ``left_out``; when every copy is left out,
        ``c_j / n`` on all of them, so that the contrast reads the coefficients
        left out and has no value, for their cause. Without ``left_out`` a
        copy left out is read, and the estimate is NaN, never a wrong number.

        Parameters
        ----------
        c : np.ndarray, shape (n_coef,)
        coef_names : sequence of str
            The fit's coefficient names (a record's ``coef_names``).
        left_out : mapping or sequence of str
            The fit's coefficients left out (a record's ``left_out``).

        Returns
        -------
        np.ndarray, shape (len(coef_names),)

        Raises
        ------
        ValueError
            If ``c`` reads a baseline (a baseline has one copy per session in
            a fit of several sessions, and no contrast reads it), or a
            coefficient that is neither in the fit nor copied there.
        """
        read = self.baseline_read(c)
        if read:
            raise ValueError(f"a contrast reads the baseline {read}")
        index = {name: j for j, name in enumerate(coef_names)}
        out = np.zeros(len(coef_names))
        for j in np.flatnonzero(c):
            name = self.coef_names[j]
            if name in index:
                out[index[name]] = c[j]
                continue
            copies = self.copies_of(name, coef_names)
            if not copies:
                raise ValueError(
                    f"{name!r} is neither a coefficient of the fit nor copied in it"
                )
            active = [n for n in copies if n not in left_out] or copies
            for n in active:
                out[index[n]] = c[j] / len(active)
        return out

    def with_per_day(self, per_day: Sequence[str]) -> Design:
        """This design with ``per_day`` the categories whose coded levels are
        copied for each day in a fit of several days (module docstring, "Day
        copies"); the one check of what may be declared.

        Parameters
        ----------
        per_day : sequence of str
            Columns of penalized :class:`Category` terms of the design that
            are not baselines, each once.

        Returns
        -------
        Design

        Raises
        ------
        ValueError
            If a name is not the column of a penalized category term (a slope,
            a smooth, a lag functional, the intercept, an unpenalized category
            or an unknown name: only a category's coded levels are copied; no
            slope is), is a baseline, or repeats; if a coefficient name of a
            design that declares one holds ``'@'`` (the copies' separator); or
            if the design is a fit's (:meth:`for_sessions`).
        """
        per_day = tuple(per_day)
        if self._base is not None:
            raise ValueError("per_day is declared on the design of the pooled rows")
        penalized = {
            b.term.column
            for b in self._built
            if isinstance(b.term, Category) and b.log_penalty is not None
        }
        baseline = [name for name in per_day if name in self.baseline]
        if baseline:
            raise ValueError(f"per_day: {baseline} is a baseline, copied per session")
        wrong = [name for name in per_day if name not in penalized]
        if wrong:
            raise ValueError(
                f"per_day copies only the coded levels of a penalized Category "
                f"term that is not a baseline, not {wrong} (the design's: "
                f"{sorted(penalized)}); no slope is copied: how a tested 0/1 term "
                "enters the per-day rule is not decided"
            )
        if len(set(per_day)) != len(per_day):
            raise ValueError(f"per_day names repeat: {list(per_day)}")
        marked = [n for n in self.coef_names if "@" in n]
        if per_day and marked:
            raise ValueError(
                f"per_day: coefficient names with '@', the copies' separator: {marked}"
            )
        return replace(self, per_day=per_day)

    def with_baseline_references(
        self, column: str, references: Mapping[SessionKey, object]
    ) -> Design:
        """This design with the reference level of a baseline category stated
        for each session (module docstring, "Baselines"): in a fit of several
        sessions each session's copies code every level of the category but
        its own reference (and the uncoded levels). A session not named keeps
        the category's reference. In a fit of one session nothing is copied,
        so the category's own reference is the session's: the caller builds
        the category with it.

        Parameters
        ----------
        column : str
            The column of a baseline :class:`Category` of the design.
        references : mapping of SessionKey to object
            Each session's reference level, one of the category's levels and
            not an uncoded one.

        Returns
        -------
        Design

        Raises
        ------
        ValueError
            If ``column`` is not a baseline category of the design, a level is
            not one of its levels or is uncoded, or the design is a fit's
            (:meth:`for_sessions`).
        """
        if self._base is not None:
            raise ValueError(
                "baseline references are stated on the design of the pooled rows"
            )
        category = next((c for c in self.categories if c.column == column), None)
        if category is None or column not in self.baseline:
            raise ValueError(f"{column!r} is not a baseline category of the design")
        wrong = {
            "/".join(key): level
            for key, level in references.items()
            if level not in category.levels or level in category.uncoded
        }
        if wrong:
            raise ValueError(
                f"{column}: references {wrong} are not coded levels of "
                f"{category.levels} (uncoded: {category.uncoded})"
            )
        kept = [r for r in self.baseline_references if r[0] != column]
        stated = [(column, tuple(key), level) for key, level in references.items()]
        return replace(self, baseline_references=tuple(kept + stated))

    def with_log_penalties(self, values: Mapping[str, float]) -> Design:
        """This design with the log penalties of some curves set: each
        smooth or lag functional named, by its design name, at its value
        (checked by ``constants.check_log_penalty``), as if its term had been
        built at that penalty (:func:`with_penalty`). This design itself when
        ``values`` is empty.

        Raises
        ------
        ValueError
            If a name is not a penalized smooth or lag functional of the
            design, a value is not a log penalty in the bounds, or the design
            has baseline copies (:meth:`for_sessions`: set the penalties on
            the design of the pooled rows).
        """
        if not values:
            return self
        if self.sessions:
            raise ValueError("set the penalties before the baselines are copied")
        rho = self.log_penalties.copy()
        built = list(self._built)
        place = {b.name: i for i, b in enumerate(built)}
        for name, value in values.items():
            term = self.by_name.get(name)
            if term is None or term.kind not in ("smooth", "lag") or term.block is None:
                raise ValueError(
                    f"{name!r} is not a penalized smooth or lag functional of the design"
                )
            value = check_log_penalty(value, f"the log penalty of {name}")
            rho[term.block] = value
            piece = built[place[name]]
            built[place[name]] = replace(piece, term=with_penalty(piece.term, value))
        return replace(self, log_penalties=rho, _built=tuple(built))

    def linear_predictor(
        self, record: FitRecord, rows: pd.DataFrame, session: SessionKey
    ) -> LinearPredictor:
        """A unit's fit at rows of one of its sessions: the design (this one,
        the unit's, as its fit built it) with each baseline copied for the
        fit's sessions, the session's own baseline and the fit's other
        coefficients.

        A coefficient the record lists as left out (``record.left_out``: the
        fit has no such term) adds nothing: it is read as 0. Any other
        coefficient the session's rows read must be finite (a NaN that the
        record does not explain is an error, never a silent 0).

        Parameters
        ----------
        record : FitRecord
            The unit's fit, of this design.
        rows : pd.DataFrame
            Rows of the session, with every column the design reads.
        session : (animal, session_date, epoch)
            A session of the fit (``record.session_keys``).

        Returns
        -------
        LinearPredictor

        Raises
        ------
        ValueError
            If the session is not one of the fit's, the design's coefficients
            are not the record's, or a coefficient the session's rows read is
            not finite and not left out.
        """
        keys = record.session_keys
        session = tuple(session)
        if session not in keys:
            raise ValueError(f"session {'/'.join(session)} is not in the fit")
        full = self.for_sessions(keys)
        if tuple(full.coef_names) != tuple(record.coef_names):
            raise ValueError("the design's coefficients are not the record's")
        built = full.build(rows, np.full(len(rows), keys.index(session)))
        beta = np.asarray(record.coef, dtype=float)
        read = np.array(
            [
                not t.is_copy or t.group == session[: len(t.group)]
                for t in full.column_terms
            ]
        )
        not_left_out = [
            name
            for name, value, own in zip(full.coef_names, beta, read, strict=True)
            if own and not np.isfinite(value) and name not in record.left_out
        ]
        if not_left_out:
            raise ValueError(
                f"session {'/'.join(session)}: the coefficients {not_left_out} are "
                "not finite and not left out by the fit"
            )
        eta = built.X @ np.where(np.isfinite(beta), beta, 0.0)
        return LinearPredictor(eta, built.offset, built.missing, built)

    def for_sessions(self, keys: Sequence[SessionKey]) -> Design:
        """The design of one fit of the sessions ``keys``: each baseline term
        copied for each session when there are two sessions or more, and each
        coded level of a per-day category for each day when they span two
        days or more (module docstring); this design itself when nothing is
        copied.

        Parameters
        ----------
        keys : sequence of SessionKey
            The fit's sessions, in the order of their rows.

        Returns
        -------
        Design
            Its :meth:`build` takes each row's place in ``keys``.

        Raises
        ------
        ValueError
            If ``keys`` is one session whose stated reference level of a
            baseline category (:meth:`with_baseline_references`) is not the
            category's own: nothing is copied, so the design codes the
            category's (build the category with the session's reference).
        """
        keys = [tuple(key) for key in keys]
        if len(keys) == 1:
            own = {c.column: c.reference for c in self.categories}
            wrong = {
                column: level
                for column, key, level in self.baseline_references
                if key == keys[0] and level != own[column]
            }
            if wrong:
                theirs = {column: own[column] for column in wrong}
                raise ValueError(
                    f"session {'/'.join(keys[0])} alone: its stated reference "
                    f"levels {wrong} are not the categories' own {theirs}; build "
                    "the category with the session's reference"
                )
        days = list(dict.fromkeys(unit_key(key, "day") for key in keys))
        groups = {
            **dict.fromkeys(self.baseline if len(keys) > 1 else (), keys),
            **dict.fromkeys(self.per_day if len(days) > 1 else (), days),
        }
        if not groups:
            return self
        stated: dict[str, dict] = {}
        if len(keys) > 1:
            for column, key, level in self.baseline_references:
                stated.setdefault(column, {})[key] = level
        own_reference = {c.column: c.reference for c in self.categories}
        terms, source, blocks, rho, names = [], [], [], [], []
        emitted: set[str] = set()
        for term in self.terms:
            column = term.level[0] if term.kind == "level" and term.level else None
            if column in stated and column not in emitted:
                # each session whose reference is not the category's codes
                # the category's reference level, from its rows
                emitted.add(column)
                reference = own_reference[column]
                for key in keys:
                    if stated[column].get(key, reference) == reference:
                        continue
                    source.append(-1)
                    names.append(copy_name(f"{column}[{reference}]", key))
                    terms.append(
                        DesignTerm(
                            names[-1],
                            term.term,
                            "level",
                            np.array([len(source) - 1]),
                            level=(column, reference, key),
                            group=key,
                        )
                    )
            for group in groups.get(term.term, [None]):
                if (
                    column in stated
                    and group is not None
                    and stated[column].get(group, own_reference[column])
                    == term.level[1]
                ):
                    continue  # the session's own reference has no column
                columns = np.arange(len(source), len(source) + term.columns.size)
                source.extend(term.columns.tolist())
                block = None
                if term.block is not None:  # never a baseline's (build_design)
                    block = len(blocks)
                    blocks.append(PenaltyBlock(columns, self.blocks[term.block].S))
                    rho.append(self.log_penalties[term.block])
                if group is None:
                    names.extend(self.coef_names[j] for j in term.columns)
                    terms.append(replace(term, columns=columns, block=block))
                    continue
                level = (
                    (INTERCEPT, group) if term.level is None else (*term.level, group)
                )
                names.append(copy_name(term.name, group))
                terms.append(
                    DesignTerm(
                        names[-1],
                        term.term,
                        "level",
                        columns,
                        level=level,
                        block=block,
                        group=group,
                    )
                )
        return replace(
            self,
            terms=tuple(terms),
            coef_names=tuple(names),
            blocks=tuple(blocks),
            log_penalties=np.array(rho, dtype=float),
            sessions=tuple(keys),
            _base=self,
            _source=np.array(source, dtype=int),
        )

    @property
    def columns(self) -> tuple[str, ...]:
        """The columns of the rows that :meth:`build` reads, each once, in
        the order of the terms: a term's column (its lag columns for a
        :class:`LinearFunctional`), its ``by`` category's column, a slope's
        stated support column, and the offset's exposure last."""
        out: list[str] = []
        for b in self._built:
            term = b.term
            if isinstance(term, LinearFunctional):
                out += term.lag_columns
            else:
                out.append(term.column)
            if getattr(term, "by", None) is not None:
                out.append(term.by.column)
            if getattr(term, "support", None) is not None:
                out.append(term.support)
        if self.offset is not None:
            out.append(self.offset.column)
        return tuple(dict.fromkeys(out))

    def basis_record(self) -> dict[str, dict]:
        """Term -> its basis (C7 ``basis``), for the terms with a basis."""
        return {b.name: b.record() for b in self._built if b.basis is not None}

    def log_penalty_record(self) -> dict[str, dict]:
        """Term -> how its penalty is set (C7 ``log_penalty``), for every
        term (a category by its column, a slope by a category for each
        level): ``{"set": "fixed", "log_penalty": value}`` or ``{"set":
        "none", "log_penalty": None}``."""
        return {
            b.name: {
                "set": PenaltySet.NONE if b.log_penalty is None else PenaltySet.FIXED,
                "log_penalty": b.log_penalty,
            }
            for b in self._built
        }

    def standardization_record(self) -> dict[str, dict]:
        """Covariate -> its standardization (C7 ``standardization``): its SD,
        ``ddof`` (0), reference and the terms centered at it, one entry per
        scaled covariate (every term of the covariate shares it)."""
        out: dict[str, dict] = {}
        for b in self._built:
            if b.scale is not None:
                entry = out.setdefault(
                    b.term.column,
                    {
                        "sd": b.scale.sd,
                        "ddof": 0,
                        "reference": b.scale.reference,
                        "centered": [],
                    },
                )
                if b.centered:
                    entry["centered"].append(b.name)
        return out

    def build(
        self,
        rows: pd.DataFrame,
        session: np.ndarray | None = None,
        cache: DesignCache | None = None,
    ) -> SessionDesign:
        """The design at ``rows``, missing values included (as NaN).

        Parameters
        ----------
        rows : pd.DataFrame
        session : np.ndarray of int, shape (n_rows,), or None
            Each row's place in :attr:`sessions`, each session's rows
            together and in that order; required for a design with copies
            (:meth:`for_sessions`), not read otherwise.
        cache : DesignCache, optional
            Each term's columns are read from it when computed before at rows
            of the same values (and kept there when not): the same numbers.

        Raises
        ------
        ValueError
            If a category holds a value outside its levels, or a design with
            copies is built without ``session``.
        """
        base = self if self._base is None else self._base
        if self._base is not None and (session is None or len(session) != len(rows)):
            raise ValueError("a design with copies needs each row's session")
        levels = _Levels(rows)
        n = len(rows)
        missing = np.zeros(n, dtype=bool)
        # Each base column's term values and its place among them.
        source: dict[int, tuple[np.ndarray | None, int]] = {}
        if base.intercept_column is not None:
            source[base.intercept_column] = (None, 0)
        for b in base._built:
            values = b.values(rows, levels, cache)
            missing |= ~np.isfinite(values).all(axis=1)
            for j in range(b.columns.start, b.columns.stop):
                source[j] = (values, j - b.columns.start)
        level_rows = {
            t.level: levels.rows(b.category, t.level[1])
            for b in base._built
            for t in b.design_terms
            if t.level is not None
        }
        for category in self.categories:
            for level in category.uncoded:
                level_rows[category.column, level] = levels.rows(category, level)
            if any(r[0] == category.column for r in self.baseline_references):
                level_rows[category.column, category.reference] = levels.rows(
                    category, category.reference
                )
        for b in base._built:  # the rows a stated support is counted on
            for t in b.design_terms:
                if t.support is not None:
                    level_rows[t.support] = levels.rows(
                        Category(t.support[0], (0, 1), 0, "none"), 1
                    )
        if self._base is None:
            X = np.empty((n, len(self.coef_names)))
            if self.intercept_column is not None:
                X[:, self.intercept_column] = 1.0
            for b in self._built:
                X[:, b.columns] = source[b.columns.start][0]
        else:
            X = self._place_copies(source, n, session, level_rows)
        offset = self._offset(rows)
        if offset is not None:
            missing |= ~np.isfinite(offset)
        return SessionDesign(X, offset, missing, level_rows)

    def _place_copies(
        self,
        source: Mapping[int, tuple[np.ndarray | None, int]],
        n: int,
        session: np.ndarray,
        level_rows: dict[tuple, np.ndarray],
    ) -> np.ndarray:
        """The columns of a design with copies, shape ``(n, p)``: each base
        column's values (``source``: base column -> its term's values, None
        for the intercept's ones, and its place), each copy zero outside its
        group's rows (a session's rows, which lie together, or a day's: the
        rows of the sessions whose key starts with the day's key); each copy's
        rows are added to ``level_rows``."""
        X = np.zeros((n, len(self.coef_names)))
        place = {key: s for s, key in enumerate(self.sessions)}
        bounds = np.searchsorted(session, np.arange(len(self.sessions) + 1))
        for term in self.terms:
            own: slice | np.ndarray = slice(None)
            if term.is_copy:
                if term.group in place:
                    s = place[term.group]
                    own = slice(bounds[s], bounds[s + 1])
                    rows_of = np.zeros(n, dtype=bool)
                    rows_of[own] = True
                else:
                    group = term.group
                    mine = np.array(
                        [key[: len(group)] == group for key in self.sessions]
                    )
                    rows_of = own = mine[session]
                level_rows[term.level] = (
                    rows_of
                    if term.level[0] == INTERCEPT
                    else rows_of & level_rows[term.level[:2]]
                )
            columns, origin = term.columns, self._source[term.columns]
            if origin[0] < 0:  # a level the pooled design has no column of
                X[own, columns[0]] = level_rows[term.level[:2]][own]
                continue
            values, first = source[int(origin[0])]
            block = np.array_equal(columns, columns[0] + np.arange(columns.size))
            block &= (
                all(
                    source[int(j)][0] is values and source[int(j)][1] == first + k
                    for k, j in enumerate(origin)
                )
                if values is not None
                else columns.size == 1
            )
            if block:  # one term's columns, together in both designs
                to = slice(int(columns[0]), int(columns[-1]) + 1)
                X[own, to] = (
                    1.0 if values is None else values[own, first : first + columns.size]
                )
                continue
            for column, j in zip(columns, origin, strict=True):
                values, at = source[int(j)]
                X[own, column] = 1.0 if values is None else values[own, at]
        return X

    def _offset(self, rows: pd.DataFrame) -> np.ndarray | None:
        """``log`` of the exposure, NaN where it is not positive; None without
        an :class:`Offset`."""
        if self.offset is None:
            return None
        exposure = rows[self.offset.column].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(exposure > 0, np.log(exposure), np.nan)

    def _check_pooled(
        self, rows: pd.DataFrame, levels: _Levels, cache: DesignCache | None = None
    ) -> None:
        """The design check on the pooled rows that are not missing (one
        missing value would make a column's largest value NaN and hide it),
        one built term at a time: no pooled matrix is formed.

        Raises
        ------
        ValueError
            If a term is below ``SMALLEST_COLUMN_SIZE``, naming each.
        """
        offset = self._offset(rows)
        missing = np.zeros(len(rows), bool) if offset is None else ~np.isfinite(offset)
        largest: dict[str, np.ndarray] = {}  # term -> its largest value per row
        for b in self._built:
            values = b.values(rows, levels, cache)
            missing |= ~np.isfinite(values).all(axis=1)
            start = b.columns.start
            for t in b.design_terms:
                if t.kind in _MEASURED:
                    largest[t.name] = np.max(
                        np.abs(values[:, t.columns - start]), axis=1
                    )
        _refuse_small(
            _below_smallest(
                lambda term: float(np.max(largest[term.name][~missing], initial=0.0)),
                self.terms,
            )
        )

    def missing_rows(self, rows: pd.DataFrame) -> np.ndarray:
        """True for a row with a missing value the design reads, shape
        ``(n_rows,)`` (an exposure that is not positive counts as missing)."""
        return self.build(rows).missing

    def session(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
        """One session's design and offset, at rows without missing values.

        Parameters
        ----------
        rows : pd.DataFrame
            The session's rows, without missing values (:meth:`missing_rows`).

        Returns
        -------
        X : np.ndarray, shape (n_rows, p)
        offset : np.ndarray or None, shape (n_rows,)
            ``log`` of the exposure; None without an :class:`Offset`.

        Raises
        ------
        ValueError
            If a value read is missing or a category holds a value outside
            its levels. A column too small in the session is not refused here
            (:meth:`small_terms`; the support rule makes it inactive).
        """
        built = self.build(rows)
        if built.missing.any():
            raise ValueError(
                f"{int(built.missing.sum())} rows with missing values; "
                "drop them first (Design.missing_rows)"
            )
        return built.X, built.offset

    def small_terms(
        self, X: np.ndarray, size: np.ndarray | None = None
    ) -> dict[str, float]:
        """The design check in one session: each term (named as
        :class:`DesignTerm` names it; a smooth's columns measured together)
        whose largest absolute value over the rows of ``X`` is above zero and
        below ``SMALLEST_COLUMN_SIZE``, with that value. ``size``:
        :meth:`column_sizes` of ``X``, when the caller has it."""
        return _small_terms(X, self.terms, size)

    @staticmethod
    def column_sizes(X: np.ndarray) -> np.ndarray:
        """Each column's largest absolute value over the rows of ``X``, shape
        ``(p,)`` (read in chunks of rows)."""
        return _column_sizes(X)


class UnitFitRefused(ValueError):
    """The fitter refused one unit's fit: its design is not identified, its
    pooled design has a column too small, its first fit failed numerically,
    a category has no rows of its reference level, or its penalty search
    failed (the subclasses, and ``sessions``).

    Attributes
    ----------
    unit : tuple of str
        The unit's key (``FitRecord.unit_key``: the animal, the day or the
        session); empty until ``sessions.fit_units`` names it.
    """

    def __init__(self, message: str, unit: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.unit = tuple(unit)


class ColumnsTooSmall(UnitFitRefused):
    """The pooled design check refused terms below ``SMALLEST_COLUMN_SIZE``
    (:func:`build_design`)."""


def _refuse_small(small: dict[str, float]) -> None:
    """Refuse the terms of the pooled design check, naming each."""
    if small:
        named = ", ".join(f"{name} ({size:.2g})" for name, size in small.items())
        raise ColumnsTooSmall(
            "columns whose largest absolute value is below SMALLEST_COLUMN_SIZE = "
            f"{SMALLEST_COLUMN_SIZE:g}: {named}; the fit would end at the "
            "step limit: rescale them"
        )


def build_design(
    terms: Sequence[Term],
    pooled_rows: pd.DataFrame,
    *,
    intercept: bool,
    baseline: Sequence[str] = (),
    cache: DesignCache | None = None,
    per_day: Sequence[str] = (),
) -> Design:
    """Build a model's terms on its pooled rows.

    Parameters
    ----------
    terms : sequence of terms
        At most one :class:`Offset`.
    pooled_rows : pd.DataFrame
        Every session's rows of the model and kind: the knots' constraints
        and the standardizations are computed on them, and the rows a slope
        or a smooth reads must be finite there.
    intercept : bool
        Put an intercept in column 0 (not for the grouped softmax, which
        cannot see a column constant within a group).
    baseline : sequence of str
        The model's baseline terms, copied for each session in a fit of
        several sessions (module docstring): ``(Intercept)`` (with
        ``intercept``) or the column of a :class:`Category` term.
    cache : DesignCache, optional
        The smooths' constraints and the terms' columns on the pooled rows
        are read from it when made before on rows of the same values (and
        kept there when not): the same design.
    per_day : sequence of str
        The columns of penalized :class:`Category` terms, not baselines,
        whose coded levels are copied for each day in a fit of several days
        (module docstring, "Day copies"; :meth:`Design.with_per_day`).

    Returns
    -------
    Design

    Raises
    ------
    ValueError
        If a term fails the design check on the pooled rows that are not
        missing (a units problem), naming it; if a baseline is not the
        intercept or a category term of the design; if ``per_day`` is not
        what :meth:`Design.with_per_day` takes.
    """
    offsets = [term for term in terms if isinstance(term, Offset)]
    if len(offsets) > 1:
        raise ValueError("at most one offset")
    levels = _Levels(pooled_rows)
    scales = _covariate_scales(terms, pooled_rows, levels)
    built = [
        piece
        for term in terms
        if not isinstance(term, Offset)
        for piece in _build_term(term, pooled_rows, scales, levels, cache)
    ]
    names = [b.name for b in built]
    if len(set(names)) != len(names):
        raise ValueError(f"terms repeat: {names}")
    design_terms = []
    if intercept:
        design_terms.append(
            DesignTerm(INTERCEPT, INTERCEPT, "intercept", np.array([0]))
        )
    blocks, log_penalties = [], []
    start = int(intercept)
    pieces = []
    for b in built:
        # One block per design term: a smooth or a lag functional is one
        # design term on all its columns, a category one per coded level.
        placed = []
        for t in b.design_terms:
            block = None
            if b.penalty is not None:
                block = len(blocks)
                blocks.append(PenaltyBlock(t.columns + start, b.penalty))
                log_penalties.append(b.log_penalty)
            placed.append(replace(t, columns=t.columns + start, block=block))
        placed = tuple(placed)
        start += sum(t.columns.size for t in placed)
        pieces.append(replace(b, design_terms=placed))
        design_terms.extend(placed)
    design_terms = [
        replace(
            t,
            dependents=tuple(
                d.name for d in design_terms if d.kind != "level" and d.level == t.level
            ),
        )
        if t.kind == "level"
        else t
        for t in design_terms
    ]
    coef_names = [INTERCEPT] * intercept
    for t in design_terms[int(intercept) :]:
        if t.kind in ("smooth", "lag"):
            coef_names += [f"{t.name}.{b}" for b in range(t.columns.size)]
        else:
            coef_names.append(t.name)
    design = Design(
        terms=tuple(design_terms),
        coef_names=tuple(coef_names),
        blocks=tuple(blocks),
        log_penalties=np.array(log_penalties, dtype=float),
        offset=offsets[0] if offsets else None,
        _built=tuple(pieces),
    )
    categories = {t.column: t for t in terms if isinstance(t, Category)}
    allowed = [INTERCEPT] * intercept + list(categories)
    wrong = [name for name in baseline if name not in allowed]
    if wrong or len(set(baseline)) != len(baseline):
        raise ValueError(
            f"a baseline is the intercept or a category term, once: {list(baseline)} "
            f"(the design's: {allowed})"
        )
    penalized = [
        n for n in baseline if n in categories and categories[n].penalty != "none"
    ]
    if penalized:
        raise ValueError(f"a baseline has no penalty: {penalized}")
    by_baseline = [
        b.name
        for b in built
        if getattr(b.term, "by", None) is not None and b.term.by.column in baseline
    ]
    if by_baseline:
        raise ValueError(
            f"terms by the baseline category cannot leave one session: {by_baseline}"
        )
    design = replace(design, baseline=tuple(baseline))
    design._check_pooled(pooled_rows, levels, cache)
    return design.with_per_day(per_day)
