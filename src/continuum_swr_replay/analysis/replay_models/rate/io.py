"""What a runner of the visit rate series needs beside the models: a fit and a
cohort on disk, and the rows of the kind model from the two kinds' cohort rows.

A fit (``fit.VisitRateFit``) is stored by the store every series shares
(``replay_models.series_io``): its records, coefficients and covariances, the
model's entry, the kind and the settings, without pickles (:func:`save_fit`).
Its header names the fit's family (``fit.RATE_FAMILY``,
``event_kind_model.KIND_FAMILY``) and the digest of its definition
(:func:`family_digest`; :func:`rate_fit_family`). :func:`load_fit` reads it
back with the cohort rows it was made from: the family is the module's own
object (readers test it by identity), read only when the code's definition of
that family has the digest the header recorded, and each unit's design is
built again with the stored constraints and its terms checked against its
record (``fit.rebuild_designs``, ``stored_designs.rebuilt_designs``) before
any reading. :func:`load_checked_fit` checks each design fully
(``stored_designs.checked_designs``): the reader of the checks and held-out
stages and of the verify step, which build the matrix of the rows anyway.

A cohort (the cohort stage's dict of one kind: ``cohort``, and for a rate
kind ``rooms`` and ``durations``) is stored by :func:`save_cohort` and read by
:func:`read_cohort` (``series_io.save_cohort``: the rows, design rows and
rooms as parquet, the durations in netCDF, the counts in JSON).

The kind model's rows from the two kinds' cohort rows already made
(``event_kind_model.kind_cohort_from``) are read from here too, by the runner.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from .. import series_io as store
from .. import stored_designs as sd
from .. import visit_cohort as vc
from ..series_form import UNIT
from ..series_io import FitFamily, StoredCohort, StoredFit
from . import event_kind_model as ekm
from . import fit as rate_fit
from .event_kind_model import kind_cohort_from
from .models import SeriesModel

__all__ = [
    "family_digest",
    "kind_cohort_from",
    "load_checked_fit",
    "load_fit",
    "rate_fit_family",
    "read_cohort",
    "save_cohort",
    "save_fit",
]


def _qualified(value: object) -> str | None:
    """A class's or function's module and name, as the code defines it now."""
    if value is None:
        return None
    return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', '')}"


def family_digest(family: rate_fit.SeriesFamily) -> str:
    """A digest of what defines a family of the series: its name, likelihood,
    response, offset, kinds, the functions that count and check its rows, its
    measures and the terms and parent of each of its models."""
    defined = (
        family.name,
        _qualified(type(family.likelihood)),
        family.response,
        family.offset,
        tuple(family.kinds),
        _qualified(family.axis_counts),
        tuple(family.axis_measures),
        tuple(family.history_measures),
        tuple(sorted(family.past_kind.items())),
        family.event_count,
        _qualified(family.check_unit),
        tuple(
            (name, tuple(spec.terms), spec.parent)
            for name, spec in sorted(family.models.items())
        ),
    )
    return hashlib.sha256(repr(defined).encode()).hexdigest()


def rate_fit_family(family: rate_fit.SeriesFamily) -> FitFamily:
    """A family of the rate series as the store's header names it: its name
    and :func:`family_digest`."""
    return FitFamily(family.name, family_digest(family))


def save_fit(fit: rate_fit.VisitRateFit, path: Path, cohort: Mapping) -> Path:
    """Store a fit (``series_io.save_fit`` with the fit's own family,
    ``fit.family``, and the visit rules of ``cohort``, the cohort rows it was
    made from); a day fit's animal fit is stored first, beside it.

    Returns
    -------
    Path
        The header file, ``path``.
    """
    return store.save_fit(fit, path, rate_fit_family(fit.family), cohort)


#: The families of the series, by name: a fit read back takes these objects.
_FAMILIES = {family.name: family for family in (rate_fit.RATE_FAMILY, ekm.KIND_FAMILY)}


def _load(path: Path, cohort: Mapping, full: bool) -> rate_fit.VisitRateFit:
    """:func:`load_fit` (``full`` False) or :func:`load_checked_fit`."""
    header = store.fit_header(path)
    family = _FAMILIES.get(header.get("family"))
    if family is None:
        raise ValueError(f"{path}: a fit of an unknown family {header.get('family')!r}")

    def make(stored: StoredFit, cohort: Mapping, animal_fit) -> rate_fit.VisitRateFit:
        spec = store.model_from_entry(SeriesModel, stored.header["model"])
        settings = store.settings_from_entry(stored.header["settings"])
        kind = stored.header["kind"]
        name = str(stored.path)
        rebuilt = rate_fit.rebuild_designs(
            cohort,
            spec=spec,
            kind=kind,
            settings=settings,
            records=stored.records,
            family=family,
            fit=name,
        )
        if full:
            designs = sd.checked_designs(
                rebuilt,
                stored.records,
                lik=family.likelihood,
                response=family.response,
                unit=UNIT,
                fit=name,
            )
        else:
            designs = sd.rebuilt_designs(rebuilt, stored.records, fit=name)
        return rate_fit.VisitRateFit(
            spec, kind, settings, designs, stored.records, animal_fit, family
        )

    return store.load_fit(path, rate_fit_family(family), cohort, make)


def load_fit(path: Path, cohort: Mapping) -> rate_fit.VisitRateFit:
    """A fit stored by :func:`save_fit`, of a family of the rate series, as a
    read takes it: each unit's design built again on ``cohort`` with the
    stored constraints, its terms checked against its record
    (``stored_designs.rebuilt_designs``: names, bases, standardizations, the
    unit step's terms and constants; no matrix of the rows); a day fit with
    its animal fit. The full check is :func:`load_checked_fit`.

    Parameters
    ----------
    path : Path
        The fit's header file.
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        The stored cohort rows of the fit's kind (:func:`read_cohort`'s
        ``cohort``).

    Raises
    ------
    ValueError
        If the file is not a stored fit of ``series_io.FIT_FORMAT``, its
        family is unknown or defined otherwise than in the code now
        (:func:`family_digest`), or a part has changed since it was written.
    RebuiltDesignMismatch
        If a unit's rebuilt terms are not the fit's.
    """
    return _load(path, cohort, full=False)


def load_checked_fit(path: Path, cohort: Mapping) -> rate_fit.VisitRateFit:
    """As :func:`load_fit`, each unit's design fully checked
    (``stored_designs.checked_designs``: also the support, the columns left
    out and the column sums, on the matrix of the rows the fit kept): the
    reader of the checks and held-out stages and of the verify step.

    Raises
    ------
    ValueError
        As :func:`load_fit`.
    RebuiltDesignMismatch
        If a unit's rebuilt design is not the fit's.
    """
    return _load(path, cohort, full=True)


def save_cohort(
    path: Path,
    cohort: Mapping[tuple, vc.CohortRows],
    rooms: Mapping[tuple, pd.DataFrame] | None = None,
    durations: Mapping[tuple, np.ndarray] | None = None,
) -> Path:
    """Store one kind's cohort (``series_io.save_cohort``): the rows (and the
    kind model's design rows, ``visit_cohort.cohort_rows_tables``), and for
    a rate kind the bins' rooms and the events' durations.

    Returns
    -------
    Path
        The header file, ``path``.
    """
    tables, fields = vc.cohort_rows_tables(cohort)
    arrays = {}
    if rooms is not None:
        tables["rooms"] = dict(rooms)
    if durations is not None:
        arrays["durations"] = {
            key: np.asarray(value, dtype=np.float64) for key, value in durations.items()
        }
    return store.save_cohort(path, StoredCohort(tables, arrays, fields))


def read_cohort(path: Path) -> dict:
    """A cohort stored by :func:`save_cohort`: ``cohort`` (session key ->
    CohortRows, a ``series_io.StoredRows`` with the cohort's visit rules,
    which :func:`load_fit` checks against the fit's), and where stored
    ``rooms`` and ``durations`` (session key -> each)."""
    stored = store.load_cohort(path)
    out: dict = {
        "cohort": store.StoredRows(
            vc.cohort_rows_from_tables(stored.tables, stored.fields),
            stored.visit_rules or {},
        )
    }
    if "rooms" in stored.tables:
        out["rooms"] = stored.tables["rooms"]
    if "durations" in stored.arrays:
        out["durations"] = stored.arrays["durations"]
    return out
