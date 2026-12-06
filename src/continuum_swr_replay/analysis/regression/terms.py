"""The model terms: the specifications a model is written with, the same for every
session.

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
  levels by the prior alone). For a category that is a baseline (:mod:`.design`), each
  session of a fit keeps the reference level, so the reference level must
  have rows in every session of the fit.
- :class:`Slope`: one column, or one for each level of a category.

A :class:`Category` and a :class:`Slope` take the same required ``penalty``
as a smooth. A fixed log penalty puts the identity on each of the term's
columns (each coded level; each level's slope), as its own penalty block: a
Normal prior of mean 0 on each coefficient, of SD
``exp(-rho / 2)`` (the inverse of :func:`log_penalty_from_prior_sd`). The coefficient is in the unit the
convention reports (a 0/1 step; one pooled SD of a continuous covariate, see
Standardization in :mod:`.design`), so the prior SD is in that unit too. A category used only
as the ``by`` of another term is not a term: its ``penalty`` is not read.
- :class:`Offset`: ``log`` of a column (an exposure), the Poisson offset.

How a list of terms becomes a design on the pooled rows of a model (the knots,
the sum-to-zero constraints, the penalty blocks, the standardization of each
slope, the design check, the copies of baselines and of per-day levels, and the
design object) is in :mod:`.design` (:func:`.design.build_design`).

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
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .constants import check_log_penalty
from .pspline import PSplineBasis

__all__ = [
    "INTERCEPT",
    "Category",
    "LinearFunctional",
    "Offset",
    "Slope",
    "Smooth",
    "SmoothSum",
    "coded_levels",
    "columns_read",
    "design_names",
    "log_penalty_from_prior_sd",
    "term_name",
    "term_reads",
    "with_penalty",
]

#: The intercept's coefficient and term name.
INTERCEPT = "(Intercept)"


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
        if not coded_levels(self):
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


def columns_read(term: Term) -> tuple[str, ...]:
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
        c
        for t in terms
        for c in ((t.column,) if isinstance(t, Offset) else columns_read(t))
    ]
    return tuple(dict.fromkeys(out))


def coded_levels(category: Category) -> list:
    """The levels with a column: every level but the reference and the
    uncoded levels."""
    return [
        level
        for level in category.levels
        if level != category.reference and level not in category.uncoded
    ]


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
        return tuple(term_name(term, level) for level in coded_levels(term))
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
