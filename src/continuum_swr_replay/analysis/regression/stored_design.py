"""The check of a design rebuilt for a stored fit against the fit's record.

A stored fit keeps its records, not its designs. A reader builds each unit's
design again from the model, the settings and the cohort rows, with the
curves' constraints read from the record (``design.build_design(...,
stored_basis=record.basis)``), and runs :func:`check_rebuilt_design` before any
reading. The check refuses a design that is not the one the fit was made
with, in this order (``docs/design/2026-12-06-stored-fits-without-pickles.md``,
"The check a reader runs"):

1. The fit's sessions, in order, then ``left_out`` and ``support``, found
   again on the rebuilt design without a fit (``sessions.replay_unit``),
   equal the record's exactly. They decide which columns exist.
2. The coefficient names equal the record's, in order; each curve's basis
   (its kind, knots, degree, range, clamp, point and constraint) equals the
   record's exactly; the standardizations equal the record's, each SD and
   reference within a relative :data:`FLOAT_RTOL`.
3. Each column's sum over the rows the fit kept (:func:`column_sums_of`) equals
   the sum stored at the fit: exactly for a 0/1 column (the intercept, a
   level, a 0/1 slope: :data:`EXACT_KINDS`), within a relative
   :data:`FLOAT_RTOL` for any other.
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
from .sessions import UnitReplay, replay_unit

__all__ = [
    "EXACT_KINDS",
    "FLOAT_RTOL",
    "SPAN_ATOL",
    "RebuiltDesignMismatch",
    "check_rebuilt_design",
    "column_sums_of",
    "constraint_spans",
]

#: The relative tolerance of a float compared across machines: a column's sum
#: that is not integer-valued, an SD or a reference of a standardization (the
#: lead's decision 3, 2026-12-06).
FLOAT_RTOL = 1e-9

#: The design terms whose columns are 0/1, so that their sums are integers and
#: compared exactly.
EXACT_KINDS = ("intercept", "level", "binary")

#: The largest absolute difference between the projections ``Z Z'`` of a
#: stored and a recomputed constraint that counts as the same span.
SPAN_ATOL = 1e-10

_ADVICE = "read it with the code of its commit (its provenance), or fit it again"


class RebuiltDesignMismatch(ValueError):
    """A rebuilt design is not the design a stored fit was made with."""


def column_sums_of(coef_names: list[str] | tuple[str, ...], X: np.ndarray) -> dict:
    """Each design column's sum over the rows a fit kept: what the fit stores
    for :func:`check_rebuilt_design` to compare.

    Parameters
    ----------
    coef_names : sequence of str, length p
        The design's coefficient names (``Design.coef_names`` of the design
        with its copies, as the record names them).
    X : np.ndarray, shape (n_kept, p)
        The design at the rows the fit kept (``UnitReplay.X``).

    Returns
    -------
    dict of str to float
        Coefficient name -> its column's sum, in column order.
    """
    if X.shape[1] != len(coef_names):
        raise ValueError(f"{X.shape[1]} columns for {len(coef_names)} names")
    return dict(zip(coef_names, np.sum(X, axis=0).tolist(), strict=True))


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
    if set(stored) != set(rebuilt):
        return False
    return all(
        _floats_close(stored[f], rebuilt[f])
        if f in ("sd", "reference")
        else stored[f] == rebuilt[f]
        for f in stored
    )


def check_rebuilt_design(
    design: Design,
    record: FitRecord,
    sessions: Mapping[SessionKey, pd.DataFrame],
    lik: Likelihood,
    *,
    response: str,
    unit: str,
    column_sums: Mapping[str, float],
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
    column_sums : mapping of str to float
        The sums stored at the fit (:func:`column_sums_of` of the fit's kept
        design): coefficient name -> its column's sum.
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
        return RebuiltDesignMismatch(
            f"{where}: the design rebuilt from the cohort rows is not the stored "
            f"fit's: {what}; {_ADVICE}"
        )

    # 1. the sessions, the columns left out and the support
    keys = [tuple(k) for k in sessions]
    if keys != [tuple(k) for k in record.session_keys]:
        raise refuse(
            f"its sessions {['/'.join(k) for k in keys]} are not the fit's "
            f"{['/'.join(k) for k in record.session_keys]}"
        )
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
    names = list(replay.design.coef_names)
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
        rebuilt = names[first] if first < len(names) else None
        raise refuse(
            f"coefficient {first}: stored {stored!r}, rebuilt {rebuilt!r} "
            f"({len(record.coef_names)} stored, {len(names)} rebuilt)"
        )
    for name, stored, rebuilt, equal in (
        ("basis", record.basis, replay.design.basis_record(), _basis_equal),
        (
            "standardization",
            record.standardization,
            replay.design.standardization_record(),
            _standardization_equal,
        ),
    ):
        difference = _first_key_difference(stored, rebuilt, equal)
        if difference is not None:
            raise refuse(f"{name} {difference}")
    # 3. the column sums on the rows the fit kept
    sums = column_sums_of(names, replay.X)
    exact = {
        names[j]
        for j, term in enumerate(replay.design.column_terms)
        if term.kind in EXACT_KINDS
    }

    def sum_equal(name: str, stored: float, rebuilt: float) -> bool:
        if name in exact:
            return float(stored) == float(rebuilt)
        return _floats_close(stored, rebuilt)

    difference = _first_key_difference(column_sums, sums, sum_equal)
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
