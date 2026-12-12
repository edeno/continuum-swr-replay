"""The fitting loop: one design, one fit for each unit of the fit.

:func:`fit_sessions` takes a :class:`.design.Design`, each session's rows, a
likelihood, the names of the response and unit columns and the unit of the fit
(``fit_by``: ``"session"``, ``"day"`` or ``"animal"``,
:data:`continuum_swr_replay.tables.session_keys.FitBy`), and returns one
:class:`.record.FitRecord` per unit. It knows nothing of the task.
:func:`fit_units` is the same loop and returns, beside each record, the
design the unit was fitted with and how its penalties were set.

The design is one for every unit, or a callable that builds each unit's
design on the unit's own rows (a model that centers each unit on its own rows:
its constraints, scales and centering are the unit's). The callable takes the
unit's sessions' rows and returns the design, or a :class:`UnitDesign` (the
design and the rows the unit's fit reads, when the builder prepares them). A
unit whose rows cannot give the design is refused by the builder with
:class:`UnitNotFitted`: it gets a record with no coefficients, ``status``
:data:`NOT_FITTED` and the message in ``no_fit``, and the other units are
fitted.

The penalties of the curves (``reml_terms``). A curve of
``held_log_penalties`` is held at its value in every unit; a curve of
``start_log_penalties`` starts its REML search there. With
``penalties_from`` (the records of a fit of the same model and kind at the
animal), each unit holds every other curve at the value its animal's fit
chose by REML, at a bound or not (:func:`held_from`: a curve without such a
value, because the animal's fit is not kept, its search did not run or the
curve is inactive there, is chosen by REML in the unit's own fit, and the
record says why). This is the rule of :data:`PENALTY_RULES`: the animal's fit
chooses the penalties by REML, and a day's or a session's fit holds them; the
caller follows it by fitting the animal first and passing its records. A held
curve's ``log_penalty`` entry says where its value came from
(``record.PenaltySet.HELD_FROM_ANIMAL``, with the animal's ``at_boundary``
and ``search``, or ``record.PenaltySet.HELD``).

The sessions given are grouped by their unit
(:func:`continuum_swr_replay.tables.session_keys.unit_key`), the units in the
order of each one's first session and each unit's sessions in the order given.
Each unit is one fit, through the steps below; a unit of one session has no
baseline copies and is the per-session fit, bit for bit. In a fit of several
sessions:

- the rows are each session's rows (sorted by unit under the grouped softmax),
  in turn; each row keeps its session;
- the support unit is coded within each session and then offset, so that a
  unit id that starts again in every session (a well visit) is a different
  unit in each session;
- each baseline term of the design is copied for each session, and each
  coded level of a per-day category for each day when the sessions span two
  days or more (:meth:`.design.Design.for_sessions`). A copy is a level, so the
  steps below judge and drop it as a level; what that drops is stated once, in
  :mod:`.design` ("Baselines", "Day copies"). A copy's dropped rows are counted
  under ``rows_dropped`` by the copy's name.

The fit's design is built once, on all its rows; from then on one mask over
those rows says which are kept, with one reason for each row removed, and the
design of the kept rows is a slice. For each fit, in order:

1. The rows with a missing value the design reads are removed.
2. The levels of the categories, to a fixed point: the support rule
   (:mod:`.support`) is counted on the rows kept, and each level that fails is
   removed: its rows are dropped (not merged into the reference level) and
   the terms fitted for it leave with it (``DesignTerm.dependents``). Under
   the grouped softmax an event with no response on the rows kept is
   removed: as given without a response (``events_without_response``) when
   its response over all its rows given sums to zero (a missing share counts
   as zero), else as emptied by the rows removed, for a missing value or a
   dropped level (``events_emptied_by_dropped_rows``). A response below
   zero (Poisson, Bernoulli, grouped softmax) is refused on the rows given,
   before any row is removed.
   At the fixed point, a category without rows of its reference level on the
   rows kept (in the fit; in a session, for a baseline category's copies; on
   a day, for a per-day category's copies) is an error naming the fit, the
   category and the level, penalized or not.
3. Every other term is judged once, on the final rows: one that fails the
   support rule (or the design check in the session) is inactive in the fit.
   The record holds those counts, and for a removed level the counts that
   made it fail.
4. The session is fitted at the design's fixed log penalties by
   :func:`.penalty_search.refit_session`, which makes the columns running away inactive
   while the fit has no finite maximum along unpenalized columns only. A
   penalized simple term (a slope or a category with a fixed log penalty)
   always has a finite maximum, so it stays in the fit where the support rule
   passes it, even with no event on one side. An unpenalized simple term is
   left out only where it has no finite maximum: a 0/1 slope or a level with
   no event on a side. With few events on a side (a level whose events are
   in one to four units), or for a continuous slope, it is fitted, with a
   large standard error. So an unpenalized simple term is a baseline or a
   nuisance term, whose value is not reported or tested; a tested
   coefficient carries the penalty (:func:`.support.require_tested_penalized`).
   At the session's first fit a design not identified, or a numerical failure, is an
   error that names the session; with ``record_step_limit`` (:func:`fit_units`) a day
   or a session whose first fit ends at the step limit has instead a record without a
   kept fit, as after a later fit that ends so. When a level is left out there, it is
   removed as in step 2 and the steps run again from step 2 on the rows then
   kept. A term leaves whole: when the refit leaves out part of the columns
   of a term of several unpenalized columns (a smooth without a penalty, a
   lag functional), the whole term is removed and the session is fitted
   again without it. With ``reml_terms`` (:func:`fit_sessions`), once that
   refit converges with nothing left out, the log penalties of those terms
   are chosen by REML on the fit's rows (``penalty_search.select_penalties``, every
   other block held at the design's value, so a weak penalty stays fixed)
   and the session is fitted again at them; the record's ``log_penalty``
   gives each chosen value with ``"set": "reml"``. The search starts from the
   design's values (Newton, ``penalty_search.refine_penalties``) and falls back to the
   grid start of ``penalty_search.select_penalties`` when that does not converge, ends
   with a chosen term at the lower bound, or ends at the upper bound where
   the score is not flat or falling toward it (:func:`_choose_penalties`);
   the record names the path. A term of
   ``reml_terms`` whose search did not run, or that is inactive, says so. Each unit chooses its
   own; a penalty taken from another fit is a design value and is not named
   in ``reml_terms``.

A session with no rows, or no events, left is not fitted (``NOT_FITTED``: no
fit was tried); its record says why and the loop goes on. A fit that was tried
and not kept, because the refit ends along the intercept (nothing is dropped or
left out for it), along a penalty direction, after too many rounds or with any
other status, keeps the last fit's status and the true counts, with NaN
coefficients and its cause. Its ``left_out`` and ``left_out_round`` hold what
the refit had left out before it ended, as a record of what was tried; no rows
are dropped for it. Every cause is a code of a closed set
(:class:`.record.NoFit` for a session, :class:`.support.Removed` for a term).

A session with columns left out keeps its other terms: those columns'
coefficients and covariance are NaN and ``left_out`` says why (with the
refit's round in ``left_out_round`` for no finite maximum). The units are
the ``unit`` column (a visit for a rate model; for the grouped softmax, each
unit is one event, a group of rows). The support rule counts units with rows,
not events. Only the check that a session has events reads the response: a
row holds an event when its response is above zero (Poisson, Bernoulli), and
every row does under the softmax and the Gaussian. The edf of a penalized
simple coefficient is recorded (:func:`_edf`): near 1 the data decide its
value, near 0 the penalty does. The collinearity of each term is measured at the fit
(:func:`.collinearity.term_collinearity`), unless the caller asks for the fit
without it (``collinearity=False``: each term is then recorded as not
measured, with the reason).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.tables.session_keys import (
    FitBy,
    SessionKey,
    unit_fields,
    unit_key,
)

from .collinearity import NOT_ASKED, not_measured, term_collinearity
from .constants import LOG_PENALTY_BOUNDS
from .design import (
    ColumnsTooSmall,
    Design,
    DesignCache,
    DesignTerm,
    UnitFitRefused,
)
from .likelihoods import Bernoulli, GroupedSoftmax, Likelihood, Poisson
from .newton import CONVERGED, NO_FINITE_MAXIMUM, NOT_IDENTIFIED, STEP_LIMIT
from .penalty_search import (
    PenaltySearch,
    PenaltySearchNotConverged,
    SessionRefit,
    refine_penalties,
    refit_session,
    select_penalties,
)
from .record import FitRecord, NoFit, PenaltyEntry, PenaltySet
from .reml import (
    PenaltyBlock,
    RemlScore,
    SessionData,
)
from .support import Removed, Support, design_support

__all__ = [
    "NOT_FITTED",
    "PENALTY_RULES",
    "DesignNotIdentified",
    "NumericalFitFailure",
    "SessionKey",
    "UnitDesign",
    "UnitFit",
    "UnitFitRefused",
    "UnitNotFitted",
    "UnitReplay",
    "column_sums_of",
    "fit_sessions",
    "fit_units",
    "held_from",
    "replay_unit",
]

#: The status of a session for which no fit was tried: no rows, or no events
#: of the kind, are left.
NOT_FITTED = "not fitted"

#: How the curves' penalties are set at each unit of the fit (lead,
#: 2026-11-29, 14:47: "Animal stiffness"): an animal's fit chooses them by
#: REML; a day's (and a session's) fit holds those its animal's fit chose
#: (:func:`fit_units` with ``penalties_from``, the animal fit's records).
PENALTY_RULES: dict[str, PenaltySet] = {
    "animal": PenaltySet.REML,
    "day": PenaltySet.HELD_FROM_ANIMAL,
    "session": PenaltySet.HELD_FROM_ANIMAL,
}


class UnitNotFitted(ValueError):
    """A unit's rows cannot give its design (a builder of :func:`fit_units`
    raises it): the unit gets a record with the message in ``no_fit``, and
    the other units are fitted."""


class NumericalFitFailure(UnitFitRefused):
    """A unit's first fit ended in a numerical failure (a status other than
    converged, no finite maximum or not identified; :meth:`_Session.fit`),
    and :func:`fit_units` was not asked to record it (``record_step_limit``)."""


class DesignNotIdentified(UnitFitRefused):
    """A unit's design is not identified at its first fit
    (:meth:`_Session.fit`)."""


class UnitDesign(NamedTuple):
    """What a builder of :func:`fit_units` gives for one unit.

    Attributes
    ----------
    design : Design
        Built on the unit's rows.
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        The rows the unit's fit reads, by session (the builder's preparation
        of the rows it was given).
    """

    design: Design
    sessions: Mapping[SessionKey, pd.DataFrame]


#: A builder of each unit's design: the unit's sessions' rows -> its design,
#: or its :class:`UnitDesign`.
DesignOf = Callable[[Mapping[SessionKey, pd.DataFrame]], "Design | UnitDesign"]


class UnitFit(NamedTuple):
    """One unit's fit (:func:`fit_units`).

    Attributes
    ----------
    record : FitRecord
    design : Design or None
        The design the unit was fitted with (its held and start penalties
        set); None for a unit whose builder refused it (:class:`UnitNotFitted`).
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        The rows the unit's fit read, by session.
    held : dict of str to float
        Curve -> the log penalty held in the unit.
    start : dict of str to float
        Curve -> the start of its REML search, from ``start_log_penalties``.
    held_from : dict or None
        :func:`held_from`'s record of the animal's fit; None without
        ``penalties_from`` or for a unit not fitted.
    """

    record: FitRecord
    design: Design | None
    sessions: Mapping[SessionKey, pd.DataFrame]
    held: dict[str, float]
    start: dict[str, float]
    held_from: dict | None


# Why a row of a session is not in its fit (0: it is).
_KEPT, _MISSING, _LEVEL, _NO_RESPONSE, _EMPTIED = 0, 1, 2, 3, 4


@dataclass
class _Removal:
    """A term removed from one session's fit: its cause, the columns removed
    (with the refit's round of each, for a fit with no finite maximum) and,
    for a level, the support counts when it was removed."""

    cause: Removed
    columns: list[int]
    rounds: list[int] = field(default_factory=list)
    counts: Support | None = None


@dataclass(frozen=True)
class _Identity:
    key: tuple  # the unit's key (``unit_key``)
    fit_by: FitBy
    model: str
    kind: str
    table_sha256: Mapping[str, str]
    reml_terms: frozenset[str] = frozenset()


class _Session:
    """One fit's state: its design, built once on all its rows; a reason for
    each row removed; the terms removed; the last support counts."""

    def __init__(
        self,
        design: Design,
        lik: Likelihood,
        sessions: Mapping[SessionKey, pd.DataFrame],
        response: str,
        unit: str,
        name: str,
        reml_terms: frozenset[str] = frozenset(),
        cache: DesignCache | None = None,
        collinearity: bool = True,
    ) -> None:
        parts, units, offset = [], [], 0
        read = list(dict.fromkeys([*design.columns, response, unit]))
        for frame in sessions.values():
            frame = frame[read].reset_index(drop=True)
            if isinstance(lik, GroupedSoftmax):
                frame = frame.sort_values(unit, kind="stable").reset_index(drop=True)
            codes = pd.factorize(frame[unit].to_numpy(), use_na_sentinel=False)[0]
            parts.append(frame)
            units.append(codes + offset)
            offset += int(codes.max()) + 1 if codes.size else 0
        rows = pd.concat(parts, ignore_index=True)
        self.keys = [tuple(key) for key in sessions]
        self.session = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
        design = design.for_sessions(self.keys)
        built = design.build(rows, self.session, cache)
        self.design, self.lik, self.name = design, lik, name
        self.X, self.offset, self.level_rows = built.X, built.offset, built.level_rows
        self.y = rows[response].to_numpy(dtype=float)
        self.unit = np.concatenate(units)
        self.reason = np.where(built.missing, _MISSING, _KEPT).astype(np.int8)
        self.dropped_by = np.full(len(rows), -1)  # the place in levels_dropped
        self.levels_dropped: list[str] = []
        self.removed: dict[str, _Removal] = {}
        self.support: dict[str, Support] = {}
        self.events_counted = False
        self.rounds = 0  # the refit rounds before the current fit
        self.no_fit = ""
        self.fitted_with: tuple[SessionData, list[str]] | None = None
        self.X_kept: np.ndarray | None = None  # the rows kept, at the last judge
        self.reml_terms = reml_terms
        self.collinearity = collinearity
        # The log penalties of the last fit, by term, and the search that
        # chose those of ``reml_terms`` (None when none was run).
        self.log_penalties: dict[str, float] = {}
        self.search: PenaltySearch | None = None
        self.search_path = ""
        self.search_score = np.nan
        # What became of the warm start (:func:`_choose_penalties`).
        self.warm_start = ""

    @property
    def kept(self) -> np.ndarray:
        """True for a row in the fit, shape ``(n_rows,)``."""
        return self.reason == _KEPT

    def _not_fittable(self) -> str:
        """Why the rows kept cannot be fitted (a ``NoFit`` code); empty when
        they can."""
        kept = self.kept
        if not kept.any():
            return NoFit.NO_ROWS
        if not _holds_event(self.lik, self.y[kept]).any():
            return NoFit.NO_EVENTS
        return ""

    def _remove_empty_events(self) -> None:
        """Under the softmax, remove the events with no response on the rows
        kept: as given without a response when the event's response over all
        its rows given is not above zero (a missing share counts as zero),
        else as emptied by the rows removed."""
        kept = self.kept
        response = np.where(np.isnan(self.y), 0.0, self.y)
        given = np.bincount(self.unit, weights=response)
        total = np.bincount(
            self.unit[kept], weights=response[kept], minlength=given.size
        )
        empty = kept & (total[self.unit] <= 0)
        self.reason[empty] = np.where(
            given[self.unit[empty]] <= 0, _NO_RESPONSE, _EMPTIED
        )
        self.events_counted = True

    def _drop_level(self, level: DesignTerm) -> None:
        """Drop a removed level's rows; its dependents leave with it."""
        rows = self.kept & self.level_rows[level.level]
        self.reason[rows] = _LEVEL
        self.dropped_by[rows] = len(self.levels_dropped)
        self.levels_dropped.append(level.name)
        for name in level.dependents:
            if name not in self.removed:
                columns = self.design.by_name[name].columns.tolist()
                self.removed[name] = _Removal(Removed.WITH_LEVEL, columns)

    def judge(self) -> str:
        """The levels to a fixed point, then every other term once on the
        final rows (steps 2 and 3 of the module docstring).

        Returns
        -------
        str
            Why the session cannot be fitted (a ``NoFit`` code); empty when
            it can.
        """
        while True:
            why = self._not_fittable()
            if not why:
                if isinstance(self.lik, GroupedSoftmax):
                    self._remove_empty_events()
                why = self._not_fittable()
            if why:
                return why
            kept = self.kept
            self.X_kept = self._kept_design(kept)  # the fit of this round reads it
            self.support = design_support(
                self.design,
                self.X_kept,
                {level: rows[kept] for level, rows in self.level_rows.items()},
                self.unit[kept],
            )
            for name, counted in self.support.items():
                term = self.design.by_name[name]
                if term.kind == "level" and not counted.passes:
                    self.removed.setdefault(
                        name,
                        _Removal(counted.reason, term.columns.tolist(), counts=counted),
                    )
            pending = [
                term
                for term in self.design.terms
                if term.kind == "level"
                and term.name in self.removed
                and term.name not in self.levels_dropped
            ]
            if not pending:
                self._require_reference_rows()
                return ""
            for term in pending:
                self._drop_level(term)

    def _require_reference_rows(self) -> None:
        """Refuse a category without rows of its reference level on the rows
        kept: in the fit, and, for a category whose levels are copied, in
        each group of its copies with rows kept (each session for a baseline
        category, each day for a per-day category; :mod:`.design`).

        Raises
        ------
        UnitFitRefused
            Naming the fit, the category, its reference level (a session's
            stated one, ``Design.with_baseline_references``; and the session
            or the day, for a copy) and its levels' active coefficients.
        """
        stated = {
            (column, key): level
            for column, key, level in self.design.baseline_references
        }
        kept_session = self.session[self.kept]
        for category in self.design.categories:
            levels = [
                t
                for t in self.design.terms
                if t.kind == "level" and t.term == category.column
            ]
            groups = list(dict.fromkeys(t.group for t in levels))
            # An uncoded level's rows are zero in the columns too, but they are
            # not the reference's rows.
            uncoded = np.zeros(kept_session.size, dtype=bool)
            for level in category.uncoded:
                uncoded |= self.level_rows[category.column, level][self.kept]
            for group in groups:
                mine = [group is None or k[: len(group)] == group for k in self.keys]
                rows = np.array(mine, dtype=bool)[kept_session]
                if not rows.any():
                    continue
                own = [t for t in levels if t.group == group]
                columns = [int(j) for t in own for j in t.columns]
                at_zero = np.all(self.X_kept[np.ix_(rows, columns)] == 0, axis=1)
                if np.any(at_zero & ~uncoded[rows]):
                    continue
                where = (
                    ""
                    if group is None
                    else f" {'in session' if len(group) == 3 else 'on day'} "
                    f"{'/'.join(group)}"
                )
                active = ", ".join(t.name for t in own if t.name not in self.removed)
                reference = stated.get((category.column, group), category.reference)
                raise UnitFitRefused(
                    f"{self.name}: the category {category.column!r} has no rows of "
                    f"its reference level {reference!r}{where} on the rows "
                    f"kept, so its levels {active} are not identified (a category's "
                    "reference level must have rows in every fit, a baseline "
                    "category's in every session of the fit and a per-day "
                    "category's on every day of it)"
                )

    def left_out(self) -> dict[str, str]:
        """Coefficient name -> why it is inactive (a ``Removed`` code): the
        levels removed, the terms that left with them, the columns the refit
        left out, then the other terms that fail the support rule on the
        final rows."""
        names = self.design.coef_names
        out: dict[str, str] = {}
        for cause in ("level", Removed.WITH_LEVEL, Removed.NO_FINITE_MAXIMUM):
            for name, removal in self.removed.items():
                is_level = self.design.by_name[name].kind == "level"
                if (cause == "level") != is_level or (
                    not is_level and removal.cause != cause
                ):
                    continue
                for j in removal.columns:
                    out[names[j]] = removal.cause
        for name, counted in self.support.items():
            if not counted.passes:
                for j in self.design.by_name[name].columns:
                    out.setdefault(names[j], counted.reason)
        return out

    def left_out_round(self) -> dict[str, int]:
        """Coefficient name -> the refit's round that left it out, for the
        coefficients left out for no finite maximum."""
        names = self.design.coef_names
        return {
            names[j]: at
            for removal in self.removed.values()
            if removal.cause == Removed.NO_FINITE_MAXIMUM
            for j, at in zip(removal.columns, removal.rounds, strict=True)
        }

    def recorded_support(self) -> dict[str, Support]:
        """The support counts on the final rows; a removed level's when it was
        removed."""
        return {
            name: (
                self.removed[name].counts
                if name in self.removed and self.removed[name].counts is not None
                else counted
            )
            for name, counted in self.support.items()
        }

    def counts(self, rows: np.ndarray) -> dict:
        """The rows, units and events the fit saw of ``rows`` (a mask, shape
        ``(n_rows,)``)."""
        mine = rows & self.kept
        return {
            "n_rows": int(mine.sum()),
            "n_units": int(np.unique(self.unit[mine]).size),
            "n_events": _n_events(self.lik, self.y[mine], self.unit[mine]),
        }

    def cohort_counts(self, rows: np.ndarray) -> dict:
        """The rows and events removed before the fit, by reason, on ``rows``
        (a mask, shape ``(n_rows,)``); every dropped level, with its count."""
        reason = np.where(rows, self.reason, _KEPT)
        counts = {
            "rows_missing_values": int(np.sum(reason == _MISSING)),
            "rows_dropped": {
                name: int(np.sum((reason == _LEVEL) & (self.dropped_by == k)))
                for k, name in enumerate(self.levels_dropped)
            },
        }
        if isinstance(self.lik, GroupedSoftmax):
            counts["events_emptied_by_dropped_rows"] = self._units(_EMPTIED, reason)
            if self.events_counted:
                counts["events_without_response"] = self._units(_NO_RESPONSE, reason)
        return counts

    def session_entries(self) -> list[dict]:
        """Each session of the fit: its key, the rows, units and events the fit
        saw of it, the rows and events removed by reason
        (:meth:`cohort_counts` on its rows, a dropped level or copy only
        where it dropped rows of the session) and the names of its baseline
        copies, not its day copies (the record's ``sessions``)."""
        baselines = self.design.session_baselines()
        out = []
        for s, key in enumerate(self.keys):
            own = self.session == s
            removed = self.cohort_counts(own)
            removed["rows_dropped"] = {
                name: n for name, n in removed["rows_dropped"].items() if n
            }
            animal, session_date, epoch = key
            out.append(
                {
                    "animal": animal,
                    "session_date": session_date,
                    "epoch": epoch,
                    **self.counts(own),
                    **removed,
                    "baseline": baselines.get(key, []),
                }
            )
        return out

    def _kept_design(self, kept: np.ndarray) -> np.ndarray:
        """The design's ``kept`` rows: the design itself, not a copy, when
        every row is kept."""
        return self.X if kept.all() else self.X[kept]

    def _units(self, reason: int, reasons: np.ndarray | None = None) -> int:
        """The units with a row removed for ``reason`` (``reasons``: each row's,
        the fit's when None)."""
        reasons = self.reason if reasons is None else reasons
        return int(np.unique(self.unit[reasons == reason]).size)

    def data(self) -> tuple[SessionData, list[PenaltyBlock], np.ndarray, list[str]]:
        """The fit's data on the rows kept, every term removed inactive, and
        the penalty blocks with an active column, their log penalties and
        term names (a block whose term left with a level is not fitted)."""
        kept = self.kept
        left_out = self.left_out()
        inactive = np.array([c in left_out for c in self.design.coef_names])
        X, y = self.X_kept, self.y[kept]
        if isinstance(self.lik, GroupedSoftmax):
            aux = np.unique(self.unit[kept], return_inverse=True)[1]
        elif isinstance(self.lik, Poisson):
            aux = (
                np.zeros(int(kept.sum())) if self.offset is None else self.offset[kept]
            )
        else:
            aux = None
        blocked = [t for t in self.design.terms if t.block is not None]
        fitted = [t for t in blocked if not inactive[t.columns].all()]
        blocks = [self.design.blocks[t.block] for t in fitted]
        rho = self.design.log_penalties[[t.block for t in fitted]]
        data = SessionData(X, y, aux, self.name, ~inactive)
        return data, blocks, rho, [t.name for t in fitted]

    def fit(self, first: bool, record_step_limit: bool = False) -> SessionRefit:
        """The session's refit at the design's log penalties; then, when the
        design has active blocks of ``reml_terms`` and that refit converged
        with nothing left out, the refit at the log penalties REML chooses
        for those blocks (``penalty_search.select_penalties``, the other blocks held at
        the design's values; step 4 of the module docstring). With
        ``record_step_limit``, a first fit that ends at the step limit is
        returned as it ended, not raised.

        Raises
        ------
        DesignNotIdentified
            At the session's first fit, if its design is not identified,
            naming the session.
        UnitFitRefused
            If the penalty search fails, naming the session.
        NumericalFitFailure
            At the session's first fit, if the fit fails for a numerical
            reason, naming the session.
        """
        data, blocks, rho, names = self.data()
        try:
            refit = refit_session(self.lik, data, blocks, rho)
            start = refit.refits[0].fit.status
            if first and start == NOT_IDENTIFIED:
                raise DesignNotIdentified(
                    f"{self.name}: at its first fit its design is not identified, "
                    "in the coefficients " + _named(self.design, names, refit.refits[0])
                )
            recorded = (CONVERGED, NO_FINITE_MAXIMUM) + (
                (STEP_LIMIT,) if record_step_limit else ()
            )
            if first and start not in recorded:
                raise NumericalFitFailure(
                    f"{self.name}: at its first fit its fit ended as {start}, "
                    "a numerical failure"
                )
            chosen = [j for j, name in enumerate(names) if name in self.reml_terms]
            self.search, self.search_path, self.search_score = None, "", np.nan
            self.warm_start = ""
            if chosen and refit.fitted and not refit.left_out.size:
                held = {j: float(rho[j]) for j in range(len(names)) if j not in chosen}
                found, self.search_path, self.warm_start = _choose_penalties(
                    self.lik, data, blocks, rho, held, chosen, self.name
                )
                rho, self.search = found.rho, found.search
                self.search_score = float(found.score)
                refit = refit_session(self.lik, data, blocks, rho)
            elif chosen:
                self.search_path = (
                    "not run: the fit at the start penalties did not converge"
                    if not refit.fitted
                    else "not run: the fit at the start penalties left columns out; "
                    "the session is fitted again first"
                )
            self.log_penalties = dict(
                zip(names, np.asarray(rho, dtype=float).tolist(), strict=True)
            )
        finally:
            # The fits on this data are done (a next round makes its own), or
            # one raised: its design on the device is not kept.
            data.release()
        self.fitted_with = (data, names)
        return refit

    def log_penalty_record(self) -> dict[str, dict]:
        """The design's ``log_penalty`` record (C7), with each term of
        ``reml_terms`` stated as it was set in the last fit: ``{"set":
        "reml", "log_penalty": its chosen value, "at_boundary": bool,
        "search": "warm start" or "grid", "warm_start": what became of the
        warm start (:func:`_choose_penalties`), "score": the REML score}``
        when the search ran; ``{"set": "reml not run", "log_penalty": the start value,
        "reason": ...}`` when it did not (the fit at the start penalties did
        not converge, or left columns out and the last fit ended there); and
        ``{"set": "inactive", "log_penalty": None, "reason": ...}`` for a
        term inactive in the fit (its columns left out)."""
        out = self.design.log_penalty_record()
        names = self.fitted_with[1] if self.fitted_with else []
        boundary = (
            {}
            if self.search is None
            else dict(zip(names, self.search.at_boundary.tolist(), strict=True))
        )
        left_out = self.left_out()
        for name in self.reml_terms:
            if name not in out:
                continue
            if name in boundary:
                out[name] = {
                    "set": PenaltySet.REML,
                    "log_penalty": self.log_penalties[name],
                    "at_boundary": bool(boundary[name]),
                    "search": self.search_path,
                    "warm_start": self.warm_start,
                    "score": self.search_score,
                }
            elif name not in names:
                columns = self.design.by_name[name].columns
                reasons = sorted(
                    {left_out.get(self.design.coef_names[j], "") for j in columns}
                    - {""}
                )
                out[name] = {
                    "set": PenaltySet.INACTIVE,
                    "log_penalty": None,
                    "reason": "the term's columns are inactive in the fit"
                    + (f" ({', '.join(reasons)})" if reasons else ""),
                }
            else:
                out[name] = {
                    "set": PenaltySet.REML_NOT_RUN,
                    "log_penalty": self.log_penalties.get(name),
                    "reason": self.search_path or "no fit was tried",
                }
        return out

    def apply(self, refit: SessionRefit) -> bool:
        """Remove what the refit left out: a level as in step 2; a term of
        several unpenalized columns (a smooth without a penalty, a lag
        functional) whole, when the refit left out part of its columns.

        Returns
        -------
        bool
            True when the session is fitted again: the refit converged with a
            level left out (the steps run again on the rows then kept), or a
            term left whole.
        """
        level_left = whole = False
        for column, round_ in zip(refit.left_out, refit.rounds, strict=True):
            term = self.design.column_terms[column]
            at = self.rounds + int(round_)
            if term.kind == "level":
                self.removed[term.name] = _Removal(
                    Removed.NO_FINITE_MAXIMUM,
                    [int(column)],
                    [at],
                    counts=self.support[term.name],
                )
                level_left = True
            else:
                removal = self.removed.setdefault(
                    term.name, _Removal(Removed.NO_FINITE_MAXIMUM, [])
                )
                removal.columns.append(int(column))
                removal.rounds.append(at)
        for name, removal in self.removed.items():
            columns = self.design.by_name[name].columns
            if len(removal.columns) < columns.size:  # the refit left out part
                rest = [int(j) for j in columns if j not in removal.columns]
                removal.columns += rest
                removal.rounds += [min(removal.rounds)] * len(rest)
                whole = True
        self.rounds += len(refit.refits) - 1
        self.no_fit = "" if refit.fitted else NoFit[refit.ended.name]
        return (refit.fitted and level_left) or whole


def _warm_start_rejected(found, chosen: list[int]) -> str:
    """Why a warm-start search's result is not kept (:func:`_choose_penalties`);
    empty when it is kept."""
    at_bound = [j for j in chosen if found.search.at_boundary[j]]
    lo, hi = LOG_PENALTY_BOUNDS
    for j in at_bound:
        if found.rho[j] - lo < hi - found.rho[j]:
            return f"block {j} ended at the lower bound"
        if not found.gradient[j] <= 0.0:
            return f"block {j} at the upper bound with the score rising toward it"
    if at_bound and not found.score <= found.search.start_score:
        return "a block at the upper bound with a score worse than at the start"
    return ""


def _choose_penalties(
    lik: Likelihood,
    data: SessionData,
    blocks: list[PenaltyBlock],
    rho: np.ndarray,
    held: dict[int, float],
    chosen: list[int],
    name: str,
):
    """REML's log penalties for the blocks ``chosen``, the others held: first
    Newton from the start values ``rho`` (``penalty_search.refine_penalties``, the
    warm start). Its result is kept when no chosen block ends at a bound, or
    when every chosen block at a bound is at the UPPER bound with the score
    there no worse than at the start and its derivative in that log penalty
    not positive (the score flat or still falling toward the bound: the term
    is in its penalty's null space, a flat curve's usual end; mgcv ends
    there too). The grid start of ``penalty_search.select_penalties`` is taken when the
    warm start does not converge (``penalty_search.PenaltySearchNotConverged``; any
    other error of the warm start is raised), a chosen block ends at the
    LOWER bound, or that check fails. Returns the fit, the path used and what
    became of the warm start (``"kept"``, ``"rejected: <why>"`` or ``"did
    not converge: <the error>"``).

    Raises
    ------
    ValueError
        If the warm start fails other than by not converging.
    UnitFitRefused
        If the grid search fails, naming the session.
    """
    try:
        found = refine_penalties(lik, [data], blocks, rho, held=held)
    except PenaltySearchNotConverged as error:
        warm_start = f"did not converge: {error}"
    else:
        why = _warm_start_rejected(found, chosen)
        if not why:
            return found, "warm start", "kept"
        warm_start = f"rejected: {why}"
    try:
        return select_penalties(lik, [data], blocks, held=held), "grid", warm_start
    except ValueError as error:
        raise UnitFitRefused(f"{name}: the penalty search failed: {error}") from error


def _holds_event(lik: Likelihood, y: np.ndarray) -> np.ndarray:
    """True for a row that holds an event (module docstring)."""
    if isinstance(lik, Poisson | Bernoulli):
        return y > 0
    return np.ones(y.size, dtype=bool)


def _n_events(lik: Likelihood, y: np.ndarray, unit: np.ndarray) -> float:
    """The events in the rows: the count total (Poisson, Bernoulli), the
    units (grouped softmax), the rows (Gaussian)."""
    if isinstance(lik, Poisson | Bernoulli):
        return float(y.sum())
    if isinstance(lik, GroupedSoftmax):
        return float(np.unique(unit).size)
    return float(y.size)


def _edf(
    design: Design, fit: RemlScore, block_terms: list[str], active: np.ndarray
) -> dict[str, float]:
    """Model term -> edf: the sum over its design terms of a penalized one's
    edf from the fit and an unpenalized one's active columns. A level of a
    penalized category has its own entry too, by its coefficient name, and
    the category's entry is the sum of those: a total over all entries
    counts the levels twice. A day copy of a level is such a level."""
    penalized = dict(zip(block_terms, fit.edf.tolist(), strict=True))
    terms = [
        t
        for t in design.terms
        if t.kind != "intercept" and not design.is_baseline_copy(t)
    ]
    part = {
        t.name: penalized.get(t.name, float(active[t.columns].sum())) for t in terms
    }
    out: dict[str, float] = {}
    for t in terms:
        out[t.term] = out.get(t.term, 0.0) + part[t.name]
    for t in terms:
        if t.kind == "level" and t.block is not None:
            out[t.name] = part[t.name]
    return out


def _named(design: Design, block_terms: list[str], score: RemlScore) -> str:
    """The coefficients a design not identified involves, by name: a design
    column by its coefficient, a smooth's coordinate by its term."""
    names = []
    for direction in score.unidentified_directions:
        if direction.block is None:
            names.append(design.coef_names[direction.index])
        else:
            names.append(f"{block_terms[direction.block]} ({direction})")
    return ", ".join(dict.fromkeys(names))


def _fit_unit(
    design: Design,
    sessions: Mapping[SessionKey, pd.DataFrame],
    lik: Likelihood,
    identity: _Identity,
    response: str,
    unit: str,
    cache: DesignCache | None = None,
    collinearity: bool = True,
    record_step_limit: bool = False,
) -> FitRecord:
    """One unit's fit and record (the steps of the module docstring)."""
    name = f"{identity.fit_by} {'/'.join(identity.key)}"
    session = _Session(
        design,
        lik,
        sessions,
        response,
        unit,
        name,
        identity.reml_terms,
        cache,
        collinearity,
    )
    first = True
    while True:
        try:
            why = session.judge()
            if why:
                return _record(session, identity, why)
            refit = session.fit(first, record_step_limit)
        except UnitFitRefused as error:
            error.unit = tuple(identity.key)
            raise
        first = False
        if not session.apply(refit):
            return _record(session, identity, session.no_fit, refit)


def _session_copies(
    session: _Session, beta: np.ndarray
) -> list[tuple[slice, list[int]]] | None:
    """Each session's kept rows (contiguous in the fit's rows) and its active
    baseline copies, for the collinearity record (a day copy is a column of
    its term, not projected out); None without copies."""
    design = session.design
    if not design.sessions:
        return None
    codes = session.session[session.kept]
    bounds = np.searchsorted(codes, np.arange(len(design.sessions) + 1))
    copies = {key: [] for key in design.sessions}
    for term in design.terms:
        if design.is_baseline_copy(term):
            copies[term.group] += [int(j) for j in term.columns if np.isfinite(beta[j])]
    return [
        (slice(int(bounds[s]), int(bounds[s + 1])), copies[key])
        for s, key in enumerate(design.sessions)
    ]


def column_sums_of(
    coef_names: list[str] | tuple[str, ...], X: np.ndarray
) -> dict[str, dict[str, float]]:
    """Each design column's sum, and the sum of its absolute values, over the
    rows a fit kept: what a fit's record stores (``FitRecord.column_sums``)
    for ``stored_design.check_rebuilt_design`` to compare.

    Parameters
    ----------
    coef_names : sequence of str, length p
        The design's coefficient names (``Design.coef_names`` of the design
        with its copies, as the record names them).
    X : np.ndarray, shape (n_kept, p)
        The design at the rows the fit kept.

    Returns
    -------
    dict of str to dict
        Coefficient name -> ``{"sum": float, "sum_abs": float}``, in column
        order.
    """
    if X.shape[1] != len(coef_names):
        raise ValueError(f"{X.shape[1]} columns for {len(coef_names)} names")
    sums = np.sum(X, axis=0).tolist()
    absolute = np.sum(np.abs(X), axis=0).tolist()
    return {
        name: {"sum": total, "sum_abs": size}
        for name, total, size in zip(coef_names, sums, absolute, strict=True)
    }


def _record(
    session: _Session,
    identity: _Identity,
    no_fit: str,
    refit: SessionRefit | None = None,
) -> FitRecord:
    """The fit's :class:`.record.FitRecord`: of its last fit, kept or not,
    or, with no ``refit``, of a fit that was not tried."""
    design = session.design
    kept = session.kept
    column_sums = column_sums_of(design.coef_names, session._kept_design(kept))
    session.X = session.X_kept = None  # the record reads the fit's own design
    p = len(design.coef_names)
    beta, vcov = np.full(p, np.nan), np.full((p, p), np.nan)  # no fit tried
    collinearity, edf = {}, {}
    status, decrement, n_iter = NOT_FITTED, float("nan"), 0
    everywhere = np.ones(kept.size, dtype=bool)
    if refit is not None:
        data, block_terms = session.fitted_with
        last = refit.refits[-1]
        if not refit.fitted:
            last = last.without_fit(len(block_terms))
        status = str(last.fit.status)
        decrement, n_iter = float(last.fit.newton_decrement), int(last.fit.n_iter)
        beta, vcov = last.fit.beta, last.covariance
        if refit.fitted and not session.collinearity:
            collinearity = not_measured(beta, design.term_columns, NOT_ASKED)
        elif refit.fitted:
            # The intercept always; a baseline copy when it is active.
            projected = [
                j
                for j in design.projected_columns
                if np.isfinite(beta[j]) or design.column_terms[j].kind == "intercept"
            ]
            collinearity = term_collinearity(
                session.lik,
                data.X,
                data.y,
                data.aux,
                beta,
                design.term_columns,
                intercept=projected,
                session_copies=_session_copies(session, beta),
            )
        if refit.fitted:
            edf = _edf(design, last, block_terms, np.isfinite(beta))
    animal, session_date, epoch = unit_fields(identity.key)
    return FitRecord(
        model=identity.model,
        kind=identity.kind,
        animal=animal,
        session_date=session_date,
        epoch=epoch,
        likelihood=session.lik.name,
        **session.counts(everywhere),
        cohort_counts=session.cohort_counts(everywhere),
        coef_names=list(design.coef_names),
        coef=beta.tolist(),
        vcov=vcov.tolist(),
        log_penalty=session.log_penalty_record(),
        edf=edf,
        status=status,
        newton_decrement=decrement,
        n_iter=n_iter,
        left_out=session.left_out(),
        left_out_round=session.left_out_round(),
        support={c: s.record() for c, s in session.recorded_support().items()},
        collinearity=collinearity,
        basis=design.basis_record(),
        standardization=design.standardization_record(),
        table_sha256=dict(identity.table_sha256),
        no_fit=no_fit,
        fit_by=identity.fit_by,
        sessions=session.session_entries(),
        column_sums=column_sums,
    )


def held_from(animal: FitRecord, curves: Sequence[str]) -> tuple[dict, dict]:
    """The log penalties a unit holds from its animal's fit, and what is
    recorded of them (module docstring).

    A curve whose penalty REML chose in the animal's kept fit is held at that
    value, at a bound or not (the bound is recorded); a curve without a
    chosen value there (the animal's fit not kept, the search not run, the
    curve inactive) is chosen by REML in the unit's own fit, and the record
    says why.

    Parameters
    ----------
    animal : FitRecord
        The animal's record in the fit at the animal of the same model and
        kind.
    curves : sequence of str
        The design names of the curves whose penalties the unit would hold.

    Returns
    -------
    held : dict of str to float
        Curve -> the log penalty held.
    record : dict
        JSON-ready: the animal fit's identity (``animal``, ``model``,
        ``kind``, ``status``, ``no_fit``), its ``log_penalty`` entry of each
        curve, ``held`` and ``chosen_by_the_unit`` (curve -> why the unit
        chooses it).
    """
    held, own = {}, {}
    for curve in curves:
        entry = animal.log_penalty.get(curve, {})
        if animal.kept and entry.get("set") == PenaltySet.REML:
            held[curve] = float(entry["log_penalty"])
        else:
            own[curve] = (
                f"the animal's fit has no chosen value ({animal.status}"
                + (f", {animal.no_fit}" if animal.no_fit else "")
                + f", {entry.get('set', 'no entry')})"
            )
    record = {
        "animal": animal.animal,
        "model": animal.model,
        "kind": animal.kind,
        "status": animal.status,
        "no_fit": animal.no_fit,
        "log_penalty": {c: animal.log_penalty.get(c) for c in curves},
        "held": held,
        "chosen_by_the_unit": own,
    }
    return held, record


def _held_entry(curve: str, value: float, from_animal: dict | None) -> dict:
    """The ``log_penalty`` entry of a held curve: held from the animal's fit
    (with the animal entry's ``at_boundary`` and ``search``), or held by
    ``held_log_penalties``."""
    if from_animal is not None and curve in from_animal["held"]:
        animal = PenaltyEntry.of(from_animal["log_penalty"][curve])
        return {
            "set": PenaltySet.HELD_FROM_ANIMAL,
            "log_penalty": value,
            "at_boundary": animal.at_boundary,
            "search": animal.search,
        }
    return {"set": PenaltySet.HELD, "log_penalty": value}


def _check_design(
    design: Design,
    lik: Likelihood,
    reml_terms: Sequence[str],
    fit_by: FitBy,
    *,
    every_term: bool,
) -> None:
    """The checks of a design against the fit (:func:`fit_units`, Raises);
    with ``every_term`` False, a curve of ``reml_terms`` the design lacks is
    skipped (a unit's own design may leave a curve out)."""
    named = [n for n in reml_terms if every_term or n in design.by_name]
    smooth = {t.name for t in design.terms if t.kind in ("smooth", "lag")}
    unknown = sorted(set(named) - smooth)
    if unknown:
        raise ValueError(
            f"reml_terms {unknown} are not smooths or lag functionals of the design"
        )
    unpenalized = sorted(n for n in named if design.by_name[n].block is None)
    if unpenalized:
        raise ValueError(f"reml_terms {unpenalized} have no penalty to choose")
    if fit_by != "session" and not design.baseline:
        raise ValueError(
            f"a fit by {fit_by} needs a baseline for each session (one intercept, "
            "or one set of arm effects, for all its sessions is not the model): "
            "declare it with build_design(..., baseline=...)"
        )
    if design.intercept_column is not None and isinstance(lik, GroupedSoftmax):
        raise ValueError("the grouped softmax cannot see an intercept")
    if design.offset is not None and not isinstance(lik, Poisson):
        raise ValueError("an Offset term needs the Poisson likelihood")


def _not_fitted(
    own: Mapping[SessionKey, pd.DataFrame],
    lik: Likelihood,
    identity: _Identity,
    response: str,
    unit: str,
    error: UnitNotFitted,
) -> FitRecord:
    """The record of a unit whose builder refused it: its rows, units and
    events as given, no coefficients, ``no_fit`` the builder's message."""
    animal, session_date, epoch = unit_fields(identity.key)
    rows = pd.concat(list(own.values()), ignore_index=True)
    return FitRecord(
        model=identity.model,
        kind=identity.kind,
        animal=animal,
        session_date=session_date,
        epoch=epoch,
        likelihood=lik.name,
        n_rows=len(rows),
        n_units=int(rows[unit].nunique()) if len(rows) else 0,
        n_events=_n_events(
            lik,
            rows[response].to_numpy(dtype=float),
            pd.factorize(rows[unit])[0],
        )
        if len(rows)
        else 0.0,
        cohort_counts={},
        coef_names=[],
        coef=[],
        vcov=[],
        log_penalty={},
        edf={},
        status=NOT_FITTED,
        newton_decrement=float("nan"),
        n_iter=0,
        left_out={},
        left_out_round={},
        support={},
        collinearity={},
        basis={},
        standardization={},
        table_sha256=dict(identity.table_sha256),
        no_fit=str(error),
        fit_by=identity.fit_by,
        sessions=[
            {
                "animal": key[0],
                "session_date": key[1],
                "epoch": key[2],
                "n_rows": len(part),
            }
            for key, part in own.items()
        ],
    )


def _parents(
    penalties_from: Sequence[FitRecord], model: str, kind: str, fit_by: FitBy
) -> dict[str, FitRecord]:
    """The animal fit's records by animal, checked (:func:`fit_units`)."""
    if fit_by == "animal":
        raise ValueError("an animal's fit chooses its own penalties: no penalties_from")
    wrong = [
        r.unit_key
        for r in penalties_from
        if (r.fit_by, r.model, r.kind) != ("animal", model, kind)
    ]
    if wrong:
        raise ValueError(
            f"penalties_from must be the records of the fit at the animal of model "
            f"{model!r} and kind {kind!r}; not {wrong}"
        )
    return {r.animal: r for r in penalties_from}


def fit_units(
    design: Design | DesignOf,
    sessions: Mapping[SessionKey, pd.DataFrame],
    lik: Likelihood,
    *,
    model: str,
    kind: str,
    response: str,
    unit: str,
    table_sha256: Mapping[str, str],
    fit_by: FitBy = "session",
    reml_terms: Sequence[str] = (),
    held_log_penalties: Mapping[str, float] | None = None,
    start_log_penalties: Mapping[str, float] | None = None,
    penalties_from: Sequence[FitRecord] | None = None,
    cache: DesignCache | None = None,
    collinearity: bool = True,
    record_step_limit: bool = False,
) -> list[UnitFit]:
    """Every unit's fit, with the design it was fitted with and how its
    penalties were set, the units in the order of their first session given
    (module docstring).

    Parameters
    ----------
    design : Design or callable
        Built on the pooled rows of every session given; or a builder of
        each unit's design on the unit's rows (module docstring: the unit's
        sessions' rows -> a ``Design`` or a :class:`UnitDesign`; it may raise
        :class:`UnitNotFitted`).
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        Each session's rows: the columns the design reads, ``response`` and
        ``unit``.
    lik : Likelihood
    model, kind : str
        Recorded.
    response, unit : str
        The response column and the unit column (under the grouped softmax,
        the group id).
    table_sha256 : mapping of str to str
        The tables the rows were read from -> their hashes; recorded.
    fit_by : {"session", "day", "animal"}
        The unit of the fit: one fit for each session (the default), for each
        recording day of an animal, or for each animal.
    reml_terms : sequence of str
        The penalized curves (smooths and lag functionals, by their design
        names) whose log penalties are chosen by REML in each unit's fit
        (``penalty_search.select_penalties`` on the unit's rows), less those held; every
        other penalty stays at the design's value. A unit's own design
        (``design`` a builder) may lack a curve; it is skipped there.
    held_log_penalties : mapping of str to float, optional
        Curve of ``reml_terms`` -> a log penalty held at this value in every
        unit.
    start_log_penalties : mapping of str to float, optional
        Curve of ``reml_terms`` -> the start of its REML search, where it is
        not held (else the design's value is the start).
    penalties_from : sequence of FitRecord, optional
        The records of the fit at the animal of the same model and kind:
        each unit (a day or a session) holds the curves the record of its
        animal chose by REML (:func:`held_from`).
    cache : DesignCache, optional
        Each unit's design columns are read from it where computed before at
        rows of the same values (and kept there): the same numbers
        (``design.DesignCache``).
    collinearity : bool
        Measure each term's collinearity at the fit (the record's
        ``collinearity``). False for a fit whose readers do not read it (a
        held-out fold fit): each active term's entry is then NaN with
        ``"not_measured"`` saying it was not computed
        (``collinearity.NOT_ASKED``).
    record_step_limit : bool
        Whether a day or a session whose first fit ends at the Newton step
        limit is recorded and the other units are fitted: its record has no
        kept fit (``status`` "step limit reached", ``no_fit``
        ``NoFit.OTHER_STATUS``, no coefficient). Its maximum, if it has one,
        is out of the steps' reach, as where a curve's few events all have
        the response on one side of a time. False: the unit is refused
        (:class:`NumericalFitFailure`). An animal's fit, which gives its days
        their penalties, is refused either way, as is any unit whose first fit
        fails for another numerical reason.

    Returns
    -------
    list of UnitFit
        One per unit.

    Raises
    ------
    ValueError
        If a curve of ``reml_terms`` is not a penalized smooth or lag
        functional of the design (with a builder: of a unit's design that
        has it); if a held or start curve is not in ``reml_terms``; if
        ``penalties_from`` is given at the animal, is not of the model and
        kind at the animal, or lacks a unit's animal; if the design has an
        intercept under the grouped softmax, or an offset under another
        likelihood than the Poisson; if a session has a row whose unit id is
        missing (before any design is built, naming the session, the unit
        column and the rows); if a session has a response below zero under
        the Poisson, the Bernoulli or the grouped softmax (before any design
        is built, naming the session and the rows); if a category has no rows
        of its reference level on the rows kept of a unit (of a session, for a
        baseline category), naming the unit; if a session's first fit finds
        its design not identified or fails for a numerical reason (but see
        ``record_step_limit``), naming the unit; if ``fit_by`` is not a unit;
        if ``fit_by`` is a day or an animal and the design declares no
        baseline.
    """
    built_once = isinstance(design, Design)
    if built_once:
        _check_design(design, lik, reml_terms, fit_by, every_term=True)
    held_given = dict(held_log_penalties or {})
    start_given = dict(start_log_penalties or {})
    for what, given in (("held", held_given), ("start", start_given)):
        outside = sorted(set(given) - set(reml_terms))
        if outside:
            raise ValueError(
                f"{what} log penalties of curves not in reml_terms: {outside}"
            )
    parents = (
        None
        if penalties_from is None
        else _parents(penalties_from, model, kind, fit_by)
    )
    units: dict[tuple, list[SessionKey]] = {}
    for key in sessions:
        units.setdefault(unit_key(key, fit_by), []).append(key)
    for key, rows in sessions.items():
        n_missing = int(rows[unit].isna().sum())
        if n_missing:
            raise ValueError(
                f"session {'/'.join(key)}: {n_missing} rows with a missing {unit} "
                "(a unit id is never missing in a whole table)"
            )
        if isinstance(lik, Poisson | Bernoulli | GroupedSoftmax):
            n_negative = int(np.sum(rows[response].to_numpy(dtype=float) < 0))
            if n_negative:
                raise ValueError(
                    f"session {'/'.join(key)}: {n_negative} rows with {response} "
                    f"below zero (a {lik.name} response is never negative)"
                )
    out = []
    for key, keys in units.items():
        own = {k: sessions[k] for k in keys}
        identity = _Identity(key, fit_by, model, kind, table_sha256)
        if built_once:
            unit_design = design
        else:
            try:
                given = design(own)
            except UnitNotFitted as error:
                record = _not_fitted(own, lik, identity, response, unit, error)
                out.append(UnitFit(record, None, own, {}, {}, None))
                continue
            except ColumnsTooSmall as error:
                error.unit = tuple(key)
                raise
            unit_design, own = (
                (given.design, dict(given.sessions))
                if isinstance(given, UnitDesign)
                else (given, own)
            )
            _check_design(unit_design, lik, reml_terms, fit_by, every_term=False)
        curves = [c for c in reml_terms if c in unit_design.by_name]
        held = {c: float(v) for c, v in held_given.items() if c in curves}
        from_animal = None
        if parents is not None:
            if key[0] not in parents:
                raise ValueError(f"penalties_from has no fit of the animal {key[0]}")
            from_parent, from_animal = held_from(
                parents[key[0]], [c for c in curves if c not in held]
            )
            held |= from_parent
        start = {
            c: float(v) for c, v in start_given.items() if c in curves and c not in held
        }
        unit_design = unit_design.with_log_penalties(start | held)
        record = _fit_unit(
            unit_design,
            own,
            lik,
            replace(identity, reml_terms=frozenset(c for c in curves if c not in held)),
            response,
            unit,
            cache,
            collinearity,
            record_step_limit and fit_by != "animal",
        )
        if held:
            record = replace(
                record,
                log_penalty=dict(record.log_penalty)
                | {c: _held_entry(c, v, from_animal) for c, v in held.items()},
            )
        out.append(UnitFit(record, unit_design, own, held, start, from_animal))
    return out


def fit_sessions(
    design: Design | DesignOf,
    sessions: Mapping[SessionKey, pd.DataFrame],
    lik: Likelihood,
    *,
    model: str,
    kind: str,
    response: str,
    unit: str,
    table_sha256: Mapping[str, str],
    fit_by: FitBy = "session",
    reml_terms: Sequence[str] = (),
    held_log_penalties: Mapping[str, float] | None = None,
    start_log_penalties: Mapping[str, float] | None = None,
    penalties_from: Sequence[FitRecord] | None = None,
    record_step_limit: bool = False,
) -> list[FitRecord]:
    """Every unit's record, the units in the order of their first session
    given: :func:`fit_units`' records (its parameters and errors)."""
    return [
        fit.record
        for fit in fit_units(
            design,
            sessions,
            lik,
            model=model,
            kind=kind,
            response=response,
            unit=unit,
            table_sha256=table_sha256,
            fit_by=fit_by,
            reml_terms=reml_terms,
            held_log_penalties=held_log_penalties,
            start_log_penalties=start_log_penalties,
            penalties_from=penalties_from,
            record_step_limit=record_step_limit,
        )
    ]


class UnitReplay(NamedTuple):
    """A unit's rows and columns as its fit had them, found again without a
    fit (:func:`replay_unit`).

    Attributes
    ----------
    design : Design
        The unit's design with its baselines copied for its sessions
        (:meth:`.design.Design.for_sessions`): the record's columns.
    X : np.ndarray, shape (n_kept, p)
        The design at the rows the fit kept.
    kept : np.ndarray of bool, shape (n_rows,)
        True for a row in the fit, over the unit's rows given, session by
        session.
    left_out : dict
        Coefficient name -> why it is inactive (``FitRecord.left_out``).
    support : dict
        Term name -> its support entry (``FitRecord.support``).
    no_fit : str
        Why the rows kept cannot be fitted (``NoFit.NO_ROWS`` or
        ``NoFit.NO_EVENTS``); empty when they can.
    """

    design: Design
    X: np.ndarray
    kept: np.ndarray
    left_out: dict
    support: dict
    no_fit: str


def replay_unit(
    design: Design,
    sessions: Mapping[SessionKey, pd.DataFrame],
    lik: Likelihood,
    record: FitRecord,
    *,
    response: str,
    unit: str,
    cache: DesignCache | None = None,
) -> UnitReplay:
    """Steps 1 to 3 of the loop (module docstring) on a unit's rows, with what
    the record says the fit's refits left out: the rows kept, the columns
    left out and the support counts that the fit had, found again without a
    fit.

    The refits are read from the record, not run: each level the record lists
    as left out for no finite maximum is removed after the support step of
    the round before it, as the loop removes it (in the order of
    ``left_out_round``, and the levels of one round together), and the steps
    run again; the other terms it lists so are removed at the end (they drop
    no row). So a design rebuilt with the fit's rows gives the record's
    ``left_out`` and ``support``, and a design that differs from the fit's
    gives other ones (``stored_design.check_rebuilt_design``).

    Parameters
    ----------
    design : Design
        The unit's design, as its builder gives it (before the baselines are
        copied).
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        The rows the unit's fit read, by session, in the fit's order.
    lik : Likelihood
    record : FitRecord
        The unit's record: its ``left_out`` and ``left_out_round`` are read.
    response, unit : str
        As :func:`fit_units`.
    cache : DesignCache, optional

    Returns
    -------
    UnitReplay

    Raises
    ------
    UnitFitRefused
        As the loop: a category without rows of its reference level.
    ValueError
        If the record leaves out for no finite maximum a coefficient the
        design does not have.
    """
    name = f"{record.fit_by} {'/'.join(record.unit_key)}"
    session = _Session(
        design, lik, sessions, response, unit, name, cache=cache, collinearity=False
    )
    design = session.design
    place = {c: j for j, c in enumerate(design.coef_names)}
    unknown = [
        c
        for c, why in record.left_out.items()
        if why == Removed.NO_FINITE_MAXIMUM and c not in place
    ]
    if unknown:
        raise ValueError(
            f"{name}: the record leaves out {unknown} for no finite maximum, and "
            "the design has no such coefficient"
        )
    refit_left = [
        (int(record.left_out_round[c]), place[c])
        for c, why in record.left_out.items()
        if why == Removed.NO_FINITE_MAXIMUM
    ]
    by_round: dict[int, list[int]] = {}
    for at, j in sorted(refit_left):
        if design.column_terms[j].kind == "level":
            by_round.setdefault(at, []).append(j)
    why = session.judge()
    for at, columns in by_round.items():
        if why:
            break
        for j in columns:
            term = design.column_terms[j]
            session.removed[term.name] = _Removal(
                Removed.NO_FINITE_MAXIMUM, [j], [at], counts=session.support[term.name]
            )
        why = session.judge()
    for at, j in sorted(refit_left):
        term = design.column_terms[j]
        if term.kind != "level":
            removal = session.removed.setdefault(
                term.name, _Removal(Removed.NO_FINITE_MAXIMUM, [])
            )
            removal.columns.append(j)
            removal.rounds.append(at)
    kept = session.kept
    # the last support step's rows are the rows kept, unless it ended unfittable
    X = session.X[kept] if why or session.X_kept is None else session.X_kept
    return UnitReplay(
        design,
        X,
        kept,
        session.left_out(),
        {c: s.record() for c, s in session.recorded_support().items()},
        why,
    )
