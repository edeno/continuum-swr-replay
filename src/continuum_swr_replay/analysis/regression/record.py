"""The fit-row record: one row per (model, kind, unit of the fit) of every fit.

:class:`FitRecord` holds what a fit's readers need to use it and to judge it:
its identity, what the likelihood saw, the coefficients with their Bayesian
covariance ``(H + S)^-1``, how each penalty was set, the effective degrees of
freedom, the convergence measure, the columns left out and why, the support
rule's counts, the collinearity measures, the bases and the standardizations,
and the hashes of the tables it read.

A record whose ``status`` is not "converged", whose support fails for a declared
term, or whose declared term is over the collinearity threshold is kept; its
readers flag it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import NamedTuple

from continuum_swr_replay.tables.session_keys import SessionKey, unit_key

from .newton import CONVERGED
from .penalty_search import (
    RefitEnd,
)

__all__ = [
    "REML_OUTCOMES",
    "FitRecord",
    "NoFit",
    "PenaltyEntry",
    "PenaltySet",
    "reml_outcomes",
]


class NoFit(StrEnum):
    """Why a session has no kept fit (a record's ``no_fit``).

    ``NO_ROWS`` and ``NO_EVENTS`` are the loop's; the others are the ways
    :func:`.penalty_search.refit_session` ends without a fit, its :class:`.penalty_search.RefitEnd`
    but ``CONVERGED``, of the same names and values.
    """

    #: No rows left to fit: none given, all missing, or all dropped.
    NO_ROWS = "no_rows"
    #: No events of the kind in the rows left to fit.
    NO_EVENTS = "no_events"
    ALONG_THE_INTERCEPT = RefitEnd.ALONG_THE_INTERCEPT.value
    ALONG_A_PENALTY = RefitEnd.ALONG_A_PENALTY.value
    TOO_MANY_ROUNDS = RefitEnd.TOO_MANY_ROUNDS.value
    OTHER_STATUS = RefitEnd.OTHER_STATUS.value


class PenaltySet(StrEnum):
    """How a term's penalty was set in a fit (the ``set`` of each entry of a
    record's ``log_penalty``). A member equals its string, so a record read
    back from a file compares equal.
    """

    #: A fixed log penalty of the design (:meth:`.design.Design.log_penalty_record`).
    FIXED = "fixed"
    #: No penalty.
    NONE = "none"
    #: Chosen by REML in the unit's own fit (``sessions.fit_sessions``,
    #: ``reml_terms``).
    REML = "reml"
    #: A term of ``reml_terms`` whose search did not run: the fit at its start
    #: value did not converge, or left columns out.
    REML_NOT_RUN = "reml not run"
    #: A term of ``reml_terms`` whose columns are inactive in the fit.
    INACTIVE = "inactive"
    #: Held at the value the fit of the unit's animal chose
    #: (``sessions.fit_units``, ``penalties_from``).
    HELD_FROM_ANIMAL = "held from the animal's fit"
    #: Held at a value the caller gave (``held_log_penalties``).
    HELD = "held_log_penalties"


class PenaltyEntry(NamedTuple):
    """One term's ``log_penalty`` entry of a record, typed
    (:meth:`FitRecord.penalty`).

    Attributes
    ----------
    set : PenaltySet
    log_penalty : float or None
        None for a term without a penalty or inactive.
    at_boundary : bool or None
        Whether REML's choice is at a bound of the search (for a held entry,
        the animal's choice); None where no search ran.
    search : str or None
        ``"warm start"`` or ``"grid"``: the path of the search (for a held
        entry, the animal's); None where no search ran.
    reason : str
        Why the search did not run or the term is inactive; empty otherwise.
    """

    set: PenaltySet
    log_penalty: float | None
    at_boundary: bool | None = None
    search: str | None = None
    reason: str = ""

    @classmethod
    def of(cls, entry: Mapping) -> PenaltyEntry:
        """The typed form of a record's ``log_penalty`` entry (a dict)."""
        return cls(
            PenaltySet(entry["set"]),
            entry.get("log_penalty"),
            entry.get("at_boundary"),
            entry.get("search"),
            entry.get("reason", ""),
        )


#: The counts of :func:`reml_outcomes`, in order.
REML_OUTCOMES = ("n_reml_curves", "n_reml_at_boundary", "n_reml_grid", "n_reml_not_run")


def reml_outcomes(
    log_penalty: Mapping[str, Mapping], reml_terms: Sequence[str]
) -> dict:
    """How the REML choice of a fit's curves ended, from its record's
    ``log_penalty`` (:attr:`FitRecord.log_penalty`).

    Parameters
    ----------
    log_penalty : mapping
        Term -> its entry (:class:`PenaltyEntry`, as a dict).
    reml_terms : sequence of str
        The curves whose penalties REML chooses.

    Returns
    -------
    dict
        ``n_reml_curves``: the curves of ``reml_terms`` whose entry is
        :attr:`PenaltySet.REML` or :attr:`PenaltySet.REML_NOT_RUN` (an
        inactive or held curve, or one with no entry, is not counted);
        ``n_reml_at_boundary``: of those, the choices at a bound of the
        search; ``n_reml_grid``: the searches that fell back to the grid;
        ``n_reml_not_run``: the curves left at their start value.
    """
    entries = [
        PenaltyEntry.of(log_penalty[name]) for name in reml_terms if name in log_penalty
    ]
    chosen = [e for e in entries if e.set == PenaltySet.REML]
    not_run = [e for e in entries if e.set == PenaltySet.REML_NOT_RUN]
    return {
        "n_reml_curves": len(chosen) + len(not_run),
        "n_reml_at_boundary": sum(bool(e.at_boundary) for e in chosen),
        "n_reml_grid": sum(e.search == "grid" for e in chosen),
        "n_reml_not_run": len(not_run),
    }


@dataclass(frozen=True)
class FitRecord:
    """One fit of one unit: a session, a recording day or an animal.

    Attributes
    ----------
    model, kind : str
        The model's name and the event kind it is fitted for.
    animal, session_date, epoch : str
        The unit's key (``fit_by``).
    likelihood : str
        ``poisson``, ``bernoulli``, ``gaussian`` or ``grouped_softmax``.
    n_rows, n_units : int
        The rows the fit saw, and its units (visits, events or units).
    n_events : float
        The events in the rows it saw, a fit kept or not: the count total
        (Poisson, Bernoulli), the events (grouped softmax), the rows
        (Gaussian).
    cohort_counts : dict
        Rows left out before the fit, by reason: ``rows_missing_values``,
        ``rows_dropped`` (level coefficient -> its rows, the support rule's
        row rule; a row shared by levels of two categories that fail in the
        same pass is counted under the first in column order), and under the
        grouped softmax
        ``events_without_response`` (events given with no response: their
        shares over all the rows given sum to zero, a missing share counted
        as zero) and ``events_emptied_by_dropped_rows`` (events given with a
        response, all of it on rows removed before the fit: rows with a
        missing value or rows of a dropped level); a caller adds its own
        cohort counts.
    coef_names : list of str
    coef : list of float
        NaN at the columns left out, and everywhere for a session without a
        fit.
    vcov : list of list of float
        ``(H + S)^-1``; NaN rows and columns as ``coef``.
    log_penalty : dict
        Term -> its entry, a dict with the fields of :class:`PenaltyEntry`
        (``set`` a :class:`PenaltySet`; :meth:`penalty` reads it typed):
        ``{"set": "fixed" or "none", "log_penalty": value or None}`` for
        every term (:meth:`.design.Design.log_penalty_record`); a term whose
        penalty REML chose in the fit (``sessions.fit_sessions``,
        ``reml_terms``) ``{"set": "reml", "log_penalty": value,
        "at_boundary": bool, "search", "warm_start", "score"}``; a held term
        ``{"set": "held from the animal's fit" or "held_log_penalties",
        "log_penalty": value}`` (held from the animal: with its
        ``at_boundary`` and ``search``).
    edf : dict
        Term -> effective degrees of freedom (an unpenalized term: its active
        columns; a term left out: 0); a level of a penalized category also by
        its coefficient name. A penalized simple coefficient's is between 0
        (the penalty decides) and 1 (the data decide). Empty for a session
        without a fit. For a penalized category, the category's entry is the
        sum of its levels' entries, so a total over all entries counts those
        levels twice: sum the model terms only (the entries that are not a
        level's coefficient name). A day copy of a per-day level
        (:mod:`.design`, "Day copies") is such a level: it has its own entry,
        by its copy's name, and the category's entry sums the copies.
    status : str
        The last fit's ``NewtonFit.status``; only "converged" is a kept fit.
        "not fitted" when no fit was tried: no rows, or no events, left to
        fit.
    newton_decrement : float
    n_iter : int
        The last fit's Newton steps.
    left_out : dict
        Coefficient name -> why it is inactive, a ``Removed`` code.
    left_out_round : dict
        Coefficient name -> the refit's round that left it out, for the
        coefficients left out for no finite maximum.
    support : dict
        Term name -> ``{"n_low", "n_high", "passes", "reason", "size"}``
        (:class:`.support.Support`; ``reason`` a ``Removed`` code or empty).
    collinearity : dict
        Term -> ``{"r2", "vif"}`` or ``{"observed", "worst", "estimate"}``;
        empty for a session without a fit.
    basis : dict
        Smooth term -> ``{"kind", "knots", "degree", "range", "constraint",
        "clamp"}``.
    standardization : dict
        Covariate -> ``{"sd", "ddof", "reference"}``.
    table_sha256 : dict
        The tables the fit read -> their hashes.
    no_fit : str
        Why the session has no kept fit, a ``NoFit`` code; empty for a kept
        fit.
    fit_by : str
        The unit of the fit: ``"session"``, ``"day"`` or ``"animal"``. At
        ``"day"`` the record's ``epoch`` is ``""``; at ``"animal"`` its
        ``session_date`` and ``epoch`` are ``""``.
    sessions : list of dict
        One entry per session in the fit, in the order of its rows:
        ``animal``, ``session_date``, ``epoch``; ``n_rows``, ``n_units`` and
        ``n_events`` the fit saw of it; ``rows_missing_values``,
        ``rows_dropped`` (a dropped level, baseline copy or day copy -> its
        rows in the session, where above zero) and, under the grouped
        softmax, ``events_emptied_by_dropped_rows`` and
        ``events_without_response``; and ``baseline``, the coefficient names
        of the session's baseline copies (empty in a fit of one session,
        where nothing is copied; a day copy is not a baseline and is not
        listed: its name carries its day). A copy left out, its support and
        its edf are in ``left_out``, ``support`` and ``edf`` by its name.
    model_settings : dict
        What the model's own code records about the model's form (for the
        rate series: the model's layer and terms, its time axis, its penalty
        rule); empty when the caller adds none. The fitting loop writes none.
    column_sums : dict
        Coefficient name -> ``{"sum", "sum_abs"}``: its design column's sum,
        and the sum of its absolute values, over the rows the fit kept
        (``stored_design.column_sums_of``), in column order. A reader checks
        a design built again for the fit against them
        (``stored_design.check_rebuilt_design``). Empty for a unit whose
        builder refused it.
    """

    model: str
    kind: str
    animal: str
    session_date: str
    epoch: str
    likelihood: str
    n_rows: int
    n_units: int
    n_events: float
    cohort_counts: dict
    coef_names: list
    coef: list
    vcov: list
    log_penalty: dict
    edf: dict
    status: str
    newton_decrement: float
    n_iter: int
    left_out: dict
    left_out_round: dict
    support: dict
    collinearity: dict
    basis: dict
    standardization: dict
    table_sha256: dict
    no_fit: str
    fit_by: str
    sessions: list
    model_settings: dict = field(default_factory=dict)
    column_sums: dict = field(default_factory=dict)

    @property
    def kept(self) -> bool:
        """Whether the fit is kept: converged, with no ``no_fit`` cause."""
        return self.status == CONVERGED and not self.no_fit

    @property
    def session_keys(self) -> list[SessionKey]:
        """The fit's sessions, ``(animal, session_date, epoch)``, in the order
        of its rows (:attr:`sessions`)."""
        return [(e["animal"], e["session_date"], e["epoch"]) for e in self.sessions]

    def penalty(self, term: str) -> PenaltyEntry | None:
        """The term's ``log_penalty`` entry, typed; None without one."""
        entry = self.log_penalty.get(term)
        return None if entry is None else PenaltyEntry.of(entry)

    @property
    def unit_key(self) -> tuple:
        """The key of the fit's unit: ``(animal, session_date, epoch)``,
        ``(animal, session_date)`` or ``(animal,)`` by ``fit_by``."""
        return unit_key((self.animal, self.session_date, self.epoch), self.fit_by)
