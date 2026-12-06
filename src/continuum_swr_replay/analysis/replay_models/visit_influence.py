"""The visit-influence check of a behavior model's fit, shared by the families.

For each unit of a fit with a kept fit, each well visit's one-step
leave-one-visit-out influence on the fit, the penalties held
(``regression.influence.group_influence``): its leverage (its share of the
fit's effective degrees of freedom; the visits' leverages sum to the fit's
``tr(A^-1 I)``), its distance ``d' A d`` and, for each term of the design,
the change of the term's coefficients in standard-error units
(``regression.influence.term_shifts``, on the record's covariance). A visit
whose removal leaves a coefficient free has no change, with its reason. The
table is long: one row per unit, visit and term (:data:`COLUMNS`); a unit not
checked has one row with its reason. The rate and the content families call
:func:`visit_influence` on their own rows and design; nothing is judged.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.design import (
    Design,
)
from continuum_swr_replay.analysis.regression.influence import (
    fit_penalty,
    group_influence,
    term_shifts,
)
from continuum_swr_replay.analysis.regression.likelihoods import Likelihood
from continuum_swr_replay.analysis.regression.record import FitRecord

from .series_form import ARRIVAL, LEAVING, UNIT

__all__ = ["COLUMNS", "VISIT_END", "not_checked", "visit_influence"]

#: The time since arrival at the visit's end (s): its arrival clock plus its
#: leaving clock on any of its rows.
VISIT_END = "time_since_arrival_at_end_s"

#: The columns after the unit's key: the visit's session (``visit_``, the
#: key's own ``session_date`` and ``epoch`` are the unit's), the visit, its
#: rows, events and seconds in the fit (NaN where the family has none), its
#: end on the arrival clock, its leverage and distance, the term, the term's
#: shift in standard errors and why there is no value (empty with one).
COLUMNS: tuple[str, ...] = (
    "visit_session_date",
    "visit_epoch",
    UNIT,
    "rows",
    "events",
    "seconds",
    VISIT_END,
    "leverage",
    "distance",
    "term",
    "shift_se",
    "reason",
)


def not_checked(key: Mapping[str, object], reason: str) -> pd.DataFrame:
    """The one row of a unit not checked: its key, ``reason``, NaN values."""
    row = dict.fromkeys(COLUMNS, np.nan) | {"reason": reason}
    return pd.DataFrame([dict(key) | row])


def visit_influence(
    lik: Likelihood,
    design: Design,
    record: FitRecord,
    X: np.ndarray,
    y: np.ndarray,
    aux: object,
    rows: pd.DataFrame,
    events: np.ndarray,
    key: Mapping[str, object],
    seconds: np.ndarray | None = None,
) -> pd.DataFrame:
    """The visit-influence table of one unit's kept fit (module docstring).

    Parameters
    ----------
    lik : Likelihood
    design : Design
        The unit's design (``fit.design_of(record)``, before the copies).
    record : FitRecord
        The unit's kept fit.
    X : np.ndarray, shape (n_rows, p)
        The fit's design on its rows (``design.for_sessions``).
    y : np.ndarray, shape (n_rows,)
    aux : object
        The family's aux on the rows, as the fit took it.
    rows : pd.DataFrame, shape (n_rows, n_columns)
        The rows, in the order of ``X``, with ``session_date``, ``epoch`` and
        the visit (``series_form.UNIT``); the arrival and leaving clocks
        where the family has them.
    events : np.ndarray, shape (n_rows,)
        Each row's events, summed over a visit (the rate's count; 1 on one
        row of each content event).
    key : mapping
        The unit's key columns, first in every row.
    seconds : np.ndarray or None, shape (n_rows,)
        Each row's seconds, summed over a visit; None for a family without.

    Returns
    -------
    pd.DataFrame
        One row per visit and term of the design (``Design.term_columns``
        with an active column; one row per visit, ``term`` empty and
        ``shift_se`` NaN, for a design without a term), the columns of
        ``key`` then :data:`COLUMNS`.
    """
    visit = pd.MultiIndex.from_frame(rows[["session_date", "epoch", UNIT]])
    code, labels = pd.factorize(visit, sort=True)
    beta = np.asarray(record.coef, dtype=float)
    result = group_influence(lik, X, y, aux, beta, fit_penalty(design, record), code)
    full = design.for_sessions(record.session_keys)
    shifts = term_shifts(
        result.change, np.asarray(record.vcov, dtype=float), full.term_columns
    )
    n = labels.size
    per_visit = {
        "visit_session_date": labels.get_level_values(0),
        "visit_epoch": labels.get_level_values(1),
        UNIT: labels.get_level_values(2),
        "rows": result.rows,
        "events": np.bincount(code, weights=events, minlength=n),
        "seconds": (
            np.full(n, np.nan)
            if seconds is None
            else np.bincount(code, weights=seconds, minlength=n)
        ),
        VISIT_END: (
            pd.Series(rows[ARRIVAL].to_numpy() + rows[LEAVING].to_numpy())
            .groupby(code)
            .max()
            .to_numpy()
            if ARRIVAL in rows and LEAVING in rows
            else np.full(n, np.nan)
        ),
        "leverage": result.leverage,
        "distance": result.distance,
    }
    if not shifts:  # a model of baselines only: the visits, without a term
        shifts = {"": np.full(n, np.nan)}
    terms = list(shifts)
    table = pd.DataFrame(
        {name: np.repeat(np.asarray(v), len(terms)) for name, v in per_visit.items()}
    )
    table["term"] = np.tile(np.asarray(terms, dtype=object), n)
    table["shift_se"] = np.column_stack([shifts[t] for t in terms]).ravel()
    table["reason"] = np.repeat(result.reason, len(terms))
    for column, value in reversed(list(key.items())):
        table.insert(0, column, value)
    return table
