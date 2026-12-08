"""The designs of a stored fit of the rate or content series, built again and
checked.

A stored fit's records hold each unit's coefficients in the basis its design
was built in. :func:`rebuild_units` builds every unit's design again, by the
series' own unit builder (``rate.fit.build_unit_design``,
``content.fit.build_unit_design``), from the model's entry, the settings, the
cohort rows and each record's stored constraints (``FitRecord.basis``), and
sets the penalties the unit was fitted with (its held and start penalties,
read from the record). Each series' ``rebuild_designs`` calls
:func:`rebuild_units` (``rate.fit``, ``content.fit``).

A rebuilt unit is then checked against its record at one of two levels (the
lead's decision of 2026-12-07, B: check where the matrix exists, not at every
read), each owned by one function; a caller chooses the level by the
function it calls:

- :func:`rebuilt_designs` (a read: ``rate.io.load_fit``,
  ``content.family.load_content_fit``): the terms the unit step left out and
  its constants (``model_settings``), then
  ``regression.stored_design.check_rebuilt_terms`` (names, bases,
  standardizations). No matrix of the rows is built, but building each
  design again computes every term's columns on every row of the unit
  (``regression.design.build_design``'s check of the pooled rows): a read
  costs about half the full check (simulated fits, 2026-12-08).
- :func:`checked_designs` (the full check: ``rate.io.load_checked_fit``,
  ``content.family.load_checked_content_fit``, which the checks and
  held-out stages and the verify step read with): the same, then
  ``regression.stored_design.check_rebuilt_design`` (the support, the
  columns left out and the column sums, on the matrix of the rows the fit
  kept).

:func:`load_stored_fit` is the one loader of both series: a stored fit read
by ``series_io.load_fit``, each unit's design built again by the series'
``rebuild_designs`` and checked at the level asked for (``full``), with one
``DesignCache`` for the load (the rebuild and the full check compute each
term's columns once).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.design import Design, DesignCache
from continuum_swr_replay.analysis.regression.likelihoods import Likelihood
from continuum_swr_replay.analysis.regression.record import FitRecord, PenaltySet
from continuum_swr_replay.analysis.regression.sessions import (
    UnitDesign,
    UnitNotFitted,
    UnitReplay,
)
from continuum_swr_replay.analysis.regression.stored_design import (
    ADVICE,
    FLOAT_RTOL,
    RebuiltDesignMismatch,
    check_rebuilt_design,
    check_rebuilt_terms,
    rebuilt_design_refusal,
)
from continuum_swr_replay.tables.session_keys import SessionKey, unit_key

from . import series_io

__all__ = [
    "RebuiltUnit",
    "UnitBuilder",
    "check_unit",
    "check_unit_terms",
    "checked_designs",
    "load_stored_fit",
    "rebuilt_designs",
    "rebuild_units",
    "unit_penalties",
]


class RebuiltUnit(NamedTuple):
    """One unit's design built again for its stored record.

    Attributes
    ----------
    design : Design
        The unit's design at the penalties it was fitted with (as
        ``sessions.UnitFit.design``, the design a stored fit holds).
    sessions : dict of (animal, session_date, epoch) to pd.DataFrame
        The rows the unit's fit read, by session.
    left : dict of str to str
        The terms the unit's design leaves out, with why
        (``series_form.unit_keys``).
    covariate_scale : dict
        The unit step's constants (``model_settings["covariate_scale"]``).
    """

    design: Design
    sessions: dict[SessionKey, pd.DataFrame]
    left: dict
    covariate_scale: dict


#: A series' unit builder for a rebuild: (the unit's rows by session, the
#: stored basis) -> the builder's ``UnitDesign``, the terms left out and the
#: unit step's ``covariate_scale``. It raises ``sessions.UnitNotFitted`` as the
#: fit's builder does.
UnitBuilder = Callable[
    [Mapping[SessionKey, pd.DataFrame], Mapping[str, Mapping]],
    tuple[UnitDesign, dict, dict],
]


def unit_penalties(record: FitRecord) -> dict[str, float]:
    """The log penalties a unit's design was set at before its fit
    (``sessions.fit_units``: the start penalties and the held ones): each
    curve's start value (``model_settings["start_log_penalties"]``) and each
    held curve's value (an entry ``held_log_penalties`` or ``held from the
    animal's fit`` of the record's ``log_penalty``)."""
    held = {
        name: float(entry["log_penalty"])
        for name, entry in record.log_penalty.items()
        if entry["set"] in (PenaltySet.HELD, PenaltySet.HELD_FROM_ANIMAL)
    }
    start = {
        name: float(value)
        for name, value in record.model_settings.get("start_log_penalties", {}).items()
    }
    return start | held


def _refusal(fit: str, record: FitRecord, what: str) -> RebuiltDesignMismatch:
    # a unit of no key is named by nothing here (``regression`` names it "(all)")
    return rebuilt_design_refusal(fit, record, what, no_unit="")


def rebuild_units(
    sessions: Mapping[SessionKey, pd.DataFrame],
    records: Sequence[FitRecord],
    build: UnitBuilder,
    *,
    fit_by: str,
    fit: str,
) -> dict[tuple, RebuiltUnit | None]:
    """Every unit's design built again for a stored fit's records.

    The sessions are grouped into units as the fit grouped them
    (``sessions.fit_units``: by ``unit_key``, the units in the order of their
    first session), each unit's design is built by ``build`` with the
    record's basis, and its penalties are set as the fit set them
    (:func:`unit_penalties`).

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        Each session's rows as the fit was given them (a series' model rows).
    records : sequence of FitRecord
        The stored fit's records, one per unit.
    build : UnitBuilder
        The series' unit builder.
    fit_by : str
        The unit of the fit.
    fit : str
        The stored fit's name in a refusal.

    Returns
    -------
    dict of tuple to RebuiltUnit or None
        Unit key -> its rebuilt design; None for a unit the builder refuses,
        as the fit's builder refused it.

    Raises
    ------
    RebuiltDesignMismatch
        If the units are not the records' units, or the builder refuses a
        unit the record has a fit of (or the other way, or with another
        message).
    """
    units: dict[tuple, list[SessionKey]] = {}
    for key in sessions:
        units.setdefault(unit_key(key, fit_by), []).append(key)
    by_unit = {record.unit_key: record for record in records}
    if list(units) != list(by_unit):
        raise RebuiltDesignMismatch(
            f"{fit}: the cohort's units {['/'.join(u) for u in units]} are not the "
            f"stored records' {['/'.join(u) for u in by_unit]}; {ADVICE}"
        )
    out: dict[tuple, RebuiltUnit | None] = {}
    for unit, keys in units.items():
        record = by_unit[unit]
        own = {key: sessions[key] for key in keys}
        try:
            given, left, scale = build(own, record.basis)
        except UnitNotFitted as error:
            if record.coef_names or record.no_fit != str(error):
                raise _refusal(
                    fit, record, f"the unit step refuses it ({error}), the fit did not"
                ) from error
            out[unit] = None
            continue
        if not record.coef_names:
            raise _refusal(
                fit, record, f"the fit's unit step refused it ({record.no_fit})"
            )
        design = given.design.with_log_penalties(unit_penalties(record))
        out[unit] = RebuiltUnit(design, dict(given.sessions), left, scale)
    return out


def _scale_equal(stored: Any, rebuilt: Any) -> bool:
    """The unit step's constants: dicts by key, floats within
    :data:`FLOAT_RTOL`, the rest exactly."""
    if isinstance(stored, Mapping) and isinstance(rebuilt, Mapping):
        return set(stored) == set(rebuilt) and all(
            _scale_equal(stored[k], rebuilt[k]) for k in stored
        )
    if isinstance(stored, float) and isinstance(rebuilt, float):
        return math.isclose(stored, rebuilt, rel_tol=FLOAT_RTOL, abs_tol=0.0)
    return type(stored) is type(rebuilt) and stored == rebuilt


def check_unit(
    rebuilt: RebuiltUnit,
    record: FitRecord,
    *,
    lik: Likelihood,
    response: str,
    unit: str,
    fit: str,
    recomputed_constraints: Mapping[str, np.ndarray] | None = None,
    cache: DesignCache | None = None,
) -> UnitReplay:
    """Refuse a rebuilt unit design that is not the stored fit's: the terms
    the unit's design leaves out (exactly) and the unit step's constants
    (floats within a relative ``FLOAT_RTOL``) against the record's
    ``model_settings``, then ``stored_design.check_rebuilt_design``.

    Parameters
    ----------
    rebuilt : RebuiltUnit
    record : FitRecord
        The unit's stored record, with the column sums stored at the fit
        (``FitRecord.column_sums``).
    lik : Likelihood
    response, unit : str
        The fit's response and unit columns.
    fit : str
        The stored fit's name in a refusal.
    recomputed_constraints : mapping, optional
        As ``check_rebuilt_design``.
    cache : DesignCache, optional
        As ``check_rebuilt_design``.

    Returns
    -------
    UnitReplay

    Raises
    ------
    RebuiltDesignMismatch
    """
    _check_unit_step(rebuilt, record, fit)
    return check_rebuilt_design(
        rebuilt.design,
        record,
        rebuilt.sessions,
        lik,
        response=response,
        unit=unit,
        fit=fit,
        recomputed_constraints=recomputed_constraints,
        cache=cache,
    )


def _check_unit_step(rebuilt: RebuiltUnit, record: FitRecord, fit: str) -> None:
    """The terms the unit's design leaves out (exactly) and the unit step's
    constants (floats within a relative ``FLOAT_RTOL``) against the record's
    ``model_settings``."""
    settings = record.model_settings
    if dict(rebuilt.left) != dict(settings.get("terms_left_out", {})):
        raise _refusal(
            fit,
            record,
            f"terms_left_out: stored {settings.get('terms_left_out')!r}, rebuilt "
            f"{rebuilt.left!r}",
        )
    stored_scale = settings.get("covariate_scale", {})
    for name in [
        *stored_scale,
        *(k for k in rebuilt.covariate_scale if k not in stored_scale),
    ]:
        a, b = stored_scale.get(name), rebuilt.covariate_scale.get(name)
        if not _scale_equal(a, b):
            raise _refusal(
                fit, record, f"covariate_scale {name!r}: stored {a!r}, rebuilt {b!r}"
            )


def check_unit_terms(rebuilt: RebuiltUnit, record: FitRecord, *, fit: str) -> None:
    """Refuse, at a read, a rebuilt unit design whose terms are not the
    stored fit's: the unit step's part (as :func:`check_unit`), then
    ``stored_design.check_rebuilt_terms``. No matrix of the rows is built.

    Raises
    ------
    RebuiltDesignMismatch
    """
    _check_unit_step(rebuilt, record, fit)
    check_rebuilt_terms(rebuilt.design, record, rebuilt.sessions, fit=fit)


def rebuilt_designs(
    rebuilt: Mapping[tuple, RebuiltUnit | None],
    records: Sequence[FitRecord],
    *,
    fit: str,
) -> dict[tuple, Design | None]:
    """Each unit's rebuilt design, its terms checked against its record
    (:func:`check_unit_terms`): what a stored fit's ``designs`` hold at a
    read. The support, the columns left out and the column sums are not
    compared here (:func:`checked_designs` does).

    Parameters
    ----------
    rebuilt : mapping of tuple to RebuiltUnit or None
        A series' ``rebuild_designs`` of the fit.
    records : sequence of FitRecord
    fit : str
        The stored fit's name in a refusal.

    Returns
    -------
    dict of tuple to Design or None

    Raises
    ------
    RebuiltDesignMismatch
        At the first unit whose rebuilt terms are not the fit's.
    """
    out: dict[tuple, Design | None] = {}
    for record in records:
        again = rebuilt[record.unit_key]
        if again is not None:
            check_unit_terms(again, record, fit=fit)
        out[record.unit_key] = None if again is None else again.design
    return out


def checked_designs(
    rebuilt: Mapping[tuple, RebuiltUnit | None],
    records: Sequence[FitRecord],
    *,
    lik: Likelihood,
    response: str,
    unit: str,
    fit: str,
    cache: DesignCache | None = None,
) -> dict[tuple, Design | None]:
    """Each unit's rebuilt design, fully checked against its record
    (:func:`check_unit`: the matrix of the rows the fit kept is built): what
    a stored fit's ``designs`` hold where the full check runs.

    Parameters
    ----------
    rebuilt : mapping of tuple to RebuiltUnit or None
        A series' ``rebuild_designs`` of the fit.
    records : sequence of FitRecord
        The stored fit's records.
    lik : Likelihood
    response, unit : str
        The fit's response and unit columns.
    fit : str
        The stored fit's name in a refusal.
    cache : DesignCache, optional
        As ``check_rebuilt_design``.

    Returns
    -------
    dict of tuple to Design or None
        Unit key -> its design at the penalties it was fitted with; None for
        a unit not fitted.

    Raises
    ------
    RebuiltDesignMismatch
        At the first unit whose rebuilt design is not the fit's.
    """
    out: dict[tuple, Design | None] = {}
    for record in records:
        again = rebuilt[record.unit_key]
        if again is not None:
            check_unit(
                again,
                record,
                lik=lik,
                response=response,
                unit=unit,
                fit=fit,
                cache=cache,
            )
        out[record.unit_key] = None if again is None else again.design
    return out


def load_stored_fit(
    path: Path,
    cohort: Mapping,
    *,
    family: series_io.FitFamily,
    model_type: type,
    rebuild: Callable[..., Mapping[tuple, RebuiltUnit | None]],
    make_fit: Callable[..., Any],
    lik: Likelihood,
    response: str,
    unit: str,
    full: bool,
    memo: dict | None = None,
) -> Any:
    """A stored fit of the rate or content series (``series_io.load_fit``),
    each unit's design built again and checked: at a read
    (:func:`rebuilt_designs`, ``full`` False) or fully
    (:func:`checked_designs`).

    Parameters
    ----------
    path : Path
        The fit's header file.
    cohort : mapping
        The stored cohort rows of the fit's kind.
    family : series_io.FitFamily
        The family the fit must be of.
    model_type : type
        The series' model class (``series_io.model_from_entry``).
    rebuild : callable
        ``(cohort, *, spec, kind, settings, records, fit, cache)`` -> every
        unit's rebuilt design (the series' ``rebuild_designs``).
    make_fit : callable
        ``(spec, kind, settings, designs, records, animal_fit)`` -> the fit.
    lik : Likelihood
    response, unit : str
        The fit's response and unit columns (the full check's).
    full : bool
        Whether each design is fully checked.
    memo : dict, optional
        The fits loaded before at the same level with the same cohort
        (``series_io.load_fit``).

    Raises
    ------
    ValueError
        As ``series_io.load_fit``.
    RebuiltDesignMismatch
        If a design built again is not the fit's.
    """
    cache = DesignCache()

    def make(stored: series_io.StoredFit, cohort: Mapping, animal_fit: Any) -> Any:
        spec = series_io.model_from_entry(model_type, stored.header["model"])
        settings = series_io.settings_from_entry(stored.header["settings"])
        kind = stored.header["kind"]
        name = str(stored.path)
        rebuilt = rebuild(
            cohort,
            spec=spec,
            kind=kind,
            settings=settings,
            records=stored.records,
            fit=name,
            cache=cache,
        )
        if full:
            designs = checked_designs(
                rebuilt,
                stored.records,
                lik=lik,
                response=response,
                unit=unit,
                fit=name,
                cache=cache,
            )
        else:
            designs = rebuilt_designs(rebuilt, stored.records, fit=name)
        return make_fit(spec, kind, settings, designs, stored.records, animal_fit)

    return series_io.load_fit(path, family, cohort, make, memo)
