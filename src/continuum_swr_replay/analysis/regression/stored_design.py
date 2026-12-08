"""The check of a design rebuilt for a stored fit against the fit's record.

A stored fit keeps its records, not its designs. A reader builds each unit's
design again from the model, the settings and the cohort rows, with the
curves' constraints read from the record (``design.build_design(...,
stored_basis=record.basis)``), and checks it before any reading
(``docs/design/2026-12-06-stored-fits-without-pickles.md``, "The check a
reader runs"; the lead's decision of 2026-12-07, B: check where the matrix
exists, not at every read). Two levels, one function each:

- :func:`check_rebuilt_terms`, at a read: the comparisons that need no matrix
  of the data's rows, the sessions in order and step 2 below, on the design
  with its copies (``Design.for_sessions``).
- :func:`check_rebuilt_design`, the full check, where the design's matrix is
  built anyway (the checks and held-out stages, the verify step): steps 1 to
  4, in this order.

1. The fit's sessions, in order, then ``left_out`` and ``support``, found
   again on the rebuilt design without a fit (``sessions.replay_unit``),
   equal the record's exactly. They decide which columns exist.
2. The coefficient names equal the record's, in order; each curve's basis
   (its kind, knots, degree, range, clamp, point and constraint) equals the
   record's exactly; the standardizations equal the record's, each SD and
   reference within a relative :data:`FLOAT_RTOL`.
3. Each column's sum over the rows the fit kept (:func:`column_sums_of`) equals
   the sum stored at the fit (``FitRecord.column_sums``): exactly for a 0/1
   column (the intercept, a level, a 0/1 slope: :data:`EXACT_KINDS`), whose
   sum is an integer; for any other within :data:`FLOAT_RTOL` times the
   column's stored sum of absolute values (``sum_abs``), so that a column of
   a curve whose sum is near zero by its constraint is compared at the scale
   of its values, not of its sum. A column whose ``sum_abs`` is 0 must sum
   to exactly 0.
4. Given the constraints computed again on the pooled rows
   (``design.pooled_constraints``), a warning names each curve whose
   recomputed constraint spans another space than the stored one
   (:func:`constraint_spans`). The reading does not depend on it: the stored
   constraint is the one used.

A refusal (:class:`RebuiltDesignMismatch`) names the fit, the unit and the
first value that differs, and says to read the fit with the code of its
commit or to fit it again.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from continuum_swr_replay.tables.session_keys import SessionKey

from .design import Design, DesignCache
from .likelihoods import Likelihood
from .record import FitRecord
from .sessions import UnitReplay, column_sums_of, replay_unit

__all__ = [
    "ADVICE",
    "EXACT_KINDS",
    "FLOAT_RTOL",
    "SPAN_ATOL",
    "RebuiltDesignMismatch",
    "check_rebuilt_design",
    "check_rebuilt_terms",
    "column_sums_of",
    "constraint_spans",
    "rebuilt_design_refusal",
]

#: The relative tolerance of a float compared across machines: a column's sum
#: that is not integer-valued (relative to the column's sum of absolute
#: values), an SD or a reference of a standardization (the lead's decision 3,
#: 2026-12-06).
FLOAT_RTOL = 1e-9

#: The design terms whose columns are 0/1, so that their sums are integers and
#: compared exactly.
EXACT_KINDS = ("intercept", "level", "binary")

#: The largest absolute difference between the projections ``Z Z'`` of a
#: stored and a recomputed constraint that counts as the same span.
SPAN_ATOL = 1e-10

#: What a refusal of a stored fit tells its reader to do.
ADVICE = "read it with the code of its commit (its provenance), or fit it again"


class RebuiltDesignMismatch(ValueError):
    """A rebuilt design is not the design a stored fit was made with."""


def constraint_spans(
    stored_basis: Mapping[str, Mapping], recomputed: Mapping[str, np.ndarray]
) -> dict[str, float]:
    """How far each recomputed constraint's span is from the stored one's:
    curve -> the largest absolute difference between ``Z Z'`` of the two
    (orthonormal ``Z``), for the curves of ``recomputed`` the stored basis
    has. Below :data:`SPAN_ATOL` the two span the same space (a rotation
    inside it does not count)."""
    out = {}
    for name, Z in recomputed.items():
        if name not in stored_basis or stored_basis[name]["constraint"] is None:
            continue
        S = np.asarray(stored_basis[name]["constraint"], dtype=float)
        if S.shape != Z.shape:
            out[name] = math.inf
            continue
        out[name] = float(np.max(np.abs(S @ S.T - Z @ Z.T), initial=0.0))
    return out


def _floats_close(a: Any, b: Any) -> bool:
    return math.isclose(float(a), float(b), rel_tol=FLOAT_RTOL, abs_tol=0.0)


def _first_key_difference(
    stored: Mapping, rebuilt: Mapping, equal: Callable[[Any, Any, Any], bool]
) -> str | None:
    """The first key, in the stored order and then the rebuilt one, whose
    values differ (``equal(key, stored value, rebuilt value)`` false) or that
    one side lacks, described; None when none does."""
    for key in [*stored, *(k for k in rebuilt if k not in stored)]:
        if key not in rebuilt:
            return f"{key!r}: stored {stored[key]!r}, not in the rebuilt design"
        if key not in stored:
            return f"{key!r}: rebuilt {rebuilt[key]!r}, not in the stored fit"
        if not equal(key, stored[key], rebuilt[key]):
            return f"{key!r}: stored {stored[key]!r}, rebuilt {rebuilt[key]!r}"
    return None


def _same(key: Any, a: Any, b: Any) -> bool:
    return a == b


def _basis_equal(key: Any, stored: Mapping, rebuilt: Mapping) -> bool:
    if set(stored) != set(rebuilt):
        return False
    for field in stored:
        a, b = stored[field], rebuilt[field]
        if field == "constraint":
            if (a is None) != (b is None):
                return False
            if a is not None and not np.array_equal(
                np.asarray(a, dtype=float), np.asarray(b, dtype=float)
            ):
                return False
        elif a != b:
            return False
    return True


def _standardization_equal(key: Any, stored: Mapping, rebuilt: Mapping) -> bool:
    """The SD within a relative :data:`FLOAT_RTOL`; the reference (a pooled
    mean) within :data:`FLOAT_RTOL` times the column's scale, the larger of
    the stored SD and the stored reference's size: the mean of a centered
    column is near 0 by its construction, and its rounding on another
    machine is at the scale of the column's values, not of the mean. The
    SD, stored in the same entry, is that scale; the column sums'
    ``sum_abs`` is not used because it is over the design's columns after
    the standardization, not over the covariate it standardizes."""
    if set(stored) != set(rebuilt):
        return False
    for f in stored:
        if f == "sd":
            same = _floats_close(stored[f], rebuilt[f])
        elif f == "reference":
            scale = max(abs(float(stored["sd"])), abs(float(stored[f])))
            same = abs(float(stored[f]) - float(rebuilt[f])) <= FLOAT_RTOL * scale
        else:
            same = stored[f] == rebuilt[f]
        if not same:
            return False
    return True


def _terms_difference(rebuilt: Design, record: FitRecord) -> str | None:
    """Step 2 (module docstring) on the design with its copies: the first
    value that differs, described; None when none does."""
    names = list(rebuilt.coef_names)
    if names != list(record.coef_names):
        first = next(
            (
                j
                for j, (a, b) in enumerate(zip(record.coef_names, names, strict=False))
                if a != b
            ),
            min(len(names), len(record.coef_names)),
        )
        stored = record.coef_names[first] if first < len(record.coef_names) else None
        again = names[first] if first < len(names) else None
        return (
            f"coefficient {first}: stored {stored!r}, rebuilt {again!r} "
            f"({len(record.coef_names)} stored, {len(names)} rebuilt)"
        )
    for name, stored_entries, rebuilt_entries, equal in (
        ("basis", record.basis, rebuilt.basis_record(), _basis_equal),
        (
            "standardization",
            record.standardization,
            rebuilt.standardization_record(),
            _standardization_equal,
        ),
    ):
        difference = _first_key_difference(stored_entries, rebuilt_entries, equal)
        if difference is not None:
            return f"{name} {difference}"
    return None


def rebuilt_design_refusal(
    fit: str, record: FitRecord, what: str, *, no_unit: str = "(all)"
) -> RebuiltDesignMismatch:
    """The refusal of a rebuilt design that is not the stored fit's: the fit,
    the unit (``no_unit`` for a fit of one unit of no key), what differs and
    :data:`ADVICE`."""
    where = f"{fit}, unit {'/'.join(record.unit_key) or no_unit}"
    return RebuiltDesignMismatch(
        f"{where}: the design rebuilt from the cohort rows is not the stored "
        f"fit's: {what}; {ADVICE}"
    )


def _sessions_difference(
    sessions: Mapping[SessionKey, pd.DataFrame], record: FitRecord
) -> str | None:
    keys = [tuple(k) for k in sessions]
    if keys != [tuple(k) for k in record.session_keys]:
        return (
            f"its sessions {['/'.join(k) for k in keys]} are not the fit's "
            f"{['/'.join(k) for k in record.session_keys]}"
        )
    return None


def check_rebuilt_terms(
    design: Design,
    record: FitRecord,
    sessions: Mapping[SessionKey, pd.DataFrame],
    *,
    fit: str,
) -> Design:
    """Refuse, at a read, a rebuilt design whose terms are not the stored
    fit's: the sessions in order, the coefficient names in order, each
    curve's basis exactly, each standardization (module docstring, step 2).
    No matrix of the rows is built: the support, the columns left out and
    the column sums are compared by :func:`check_rebuilt_design` only.

    Parameters
    ----------
    design : Design
        The unit's rebuilt design, as its builder gives it.
    record : FitRecord
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        The rows the unit's fit read, rebuilt, by session (their keys only
        are read).
    fit : str
        The stored fit's name in a refusal.

    Returns
    -------
    Design
        The design with its copies (``design.for_sessions``).

    Raises
    ------
    RebuiltDesignMismatch
        As :func:`check_rebuilt_design`, at the first value that differs.
    """
    difference = _sessions_difference(sessions, record)
    if difference is not None:
        raise rebuilt_design_refusal(fit, record, difference)
    copied = design.for_sessions(record.session_keys)
    difference = _terms_difference(copied, record)
    if difference is not None:
        raise rebuilt_design_refusal(fit, record, difference)
    return copied


def check_rebuilt_design(
    design: Design,
    record: FitRecord,
    sessions: Mapping[SessionKey, pd.DataFrame],
    lik: Likelihood,
    *,
    response: str,
    unit: str,
    fit: str,
    recomputed_constraints: Mapping[str, np.ndarray] | None = None,
    cache: DesignCache | None = None,
) -> UnitReplay:
    """Refuse a rebuilt design that is not the one a stored fit was made with
    (module docstring, steps 1 to 4).

    Parameters
    ----------
    design : Design
        The unit's rebuilt design, as its builder gives it (built with the
        record's basis, ``build_design(..., stored_basis=record.basis)``).
    record : FitRecord
        The unit's stored record.
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        The rows the unit's fit read, rebuilt, by session.
    lik : Likelihood
    response, unit : str
        The response and unit columns, as the fit read them.
    fit : str
        The stored fit's name in a refusal (its file, or model, kind and unit
        of the fit).
    recomputed_constraints : mapping of str to np.ndarray, optional
        The curves' constraints computed again on the unit's pooled rows
        (``design.pooled_constraints``): a curve whose span differs from the
        stored constraint's is named in a warning (step 4).
    cache : DesignCache, optional

    Returns
    -------
    UnitReplay
        The rebuilt design with its copies, at the rows the fit kept.

    Raises
    ------
    RebuiltDesignMismatch
        At the first step whose values differ, naming the fit, the unit and
        the first value that differs.
    """
    where = f"{fit}, unit {'/'.join(record.unit_key) or '(all)'}"

    def refuse(what: str) -> RebuiltDesignMismatch:
        return rebuilt_design_refusal(fit, record, what)

    # 1. the sessions, the columns left out and the support
    difference = _sessions_difference(sessions, record)
    if difference is not None:
        raise refuse(difference)
    replay = replay_unit(
        design, sessions, lik, record, response=response, unit=unit, cache=cache
    )
    for name, stored, rebuilt in (
        ("left_out", record.left_out, replay.left_out),
        ("support", record.support, replay.support),
    ):
        difference = _first_key_difference(stored, rebuilt, _same)
        if difference is not None:
            raise refuse(f"{name} {difference}")
    # 2. the coefficient names, the bases and the standardizations
    difference = _terms_difference(replay.design, record)
    if difference is not None:
        raise refuse(difference)
    names = list(replay.design.coef_names)
    # 3. the column sums on the rows the fit kept
    sums = column_sums_of(names, replay.X)
    exact = {
        names[j]
        for j, term in enumerate(replay.design.column_terms)
        if term.kind in EXACT_KINDS
    }

    def sum_equal(name: str, stored: Mapping, rebuilt: Mapping) -> bool:
        a, b = float(stored["sum"]), float(rebuilt["sum"])
        if name in exact:
            return a == b
        return abs(a - b) <= FLOAT_RTOL * float(stored["sum_abs"])

    difference = _first_key_difference(record.column_sums, sums, sum_equal)
    if difference is not None:
        raise refuse(f"column sum {difference}")
    # 4. the span of each recomputed constraint, at most a warning
    if recomputed_constraints is not None:
        spans = constraint_spans(record.basis, recomputed_constraints)
        apart = {c: d for c, d in spans.items() if not d < SPAN_ATOL}
        if apart:
            warnings.warn(
                f"{where}: the constraint computed again on the rows spans another "
                f"space than the stored one for {sorted(apart)} (largest difference "
                f"of the projections {max(apart.values()):.3g}); the stored one is "
                "read",
                stacklevel=2,
            )
    return replay
