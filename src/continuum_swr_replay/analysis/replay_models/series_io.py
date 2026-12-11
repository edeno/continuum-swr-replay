"""The store of the rate and content series: a cohort and a fit, each a JSON
header and parts in open formats (:func:`save_cohort`, :func:`load_cohort`,
:func:`save_fit`, :func:`read_fit`, :func:`load_fit`).

No file names a Python class
(``docs/design/2026-12-06-stored-fits-without-pickles.md``). Tables are
parquet (``tables.io.write_table``), numeric arrays one netCDF file
(``h5netcdf``, compressed, float64), and everything else JSON. Each part is
written atomically and then the header, which holds the format and the sha256
of each part; a reader checks both before it reads a part. The parts sit
beside the header under names made from its stem
(``runs.series_pieces.part_path``).

A cohort (:class:`StoredCohort`): tables of rows by session, ragged 1-D arrays
by session (stored padded with NaN, with each session's length) and JSON
fields. Each series says how its cohort dict maps to one
(``rate.io.stored_cohort``, ``content.family.stored_content_cohort``).
Its header also holds the record of the rules it was made under (``rules``,
``event_definition.analysis_rules``: the run's selection included).

A fit (:data:`FIT_FORMAT`): ``<stem>.fit.json`` (the family's name and the
digest of its definition, the model's entry, the kind, the settings (every
field of ``VisitRateSettings``: a header without one is refused,
:func:`settings_from_entry`), its cohort's record of the rules (``rules``,
whose selection must agree with the settings, :func:`check_rules_selection`), a day
fit's animal fit by its header file and sha256, and the parts' digests),
``<stem>.units.parquet`` (the scalar fields of each ``FitRecord``),
``<stem>.records.jsonl`` (every other field but ``coef`` and ``vcov``, one
line per unit) and ``<stem>.arrays.nc`` (``coef(unit, column)``,
``vcov(unit, column, column_2)``, padded with NaN to the largest unit,
``coef_name(unit, column)``, empty in the padding, and ``n_coef(unit)``). The
designs are not stored: a reader builds each unit's design again from the
model's entry, the settings, the stored cohort rows and the record's stored
constraints, and checks it against the record before any reading
(:func:`load_fit`, with a series' ``make``; ``stored_designs``).

Every JSON part is standard JSON, and the header, the parts and the arrays are
those of any stored piece (``runs.stored_pieces``).

Each family gives its :class:`FitFamily`: what the header names and
:func:`read_fit` checks. The rate series' (``rate.io``) is the family named in
the fit, with the digest of its definition; the content series'
(``content.family``) names the family and the digest of its table of models
(:func:`models_digest`).
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import xarray as xr

from continuum_swr_replay import pinned_runs, session_cache
from continuum_swr_replay.analysis.event_definition import analysis_exclusions
from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    RULES,
    analysis_rules,
    rules_staleness,
    selection_disagreement,
)
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.runs.series_pieces import (
    COHORT_HEADER,
    FIT_HEADER,
    animal_fit_path,
    part_path,
)
from continuum_swr_replay.runs.stored_pieces import (
    ADVICE,
    check_part,
    dumps_standard_json,
    loads_standard_json,
    part_entry,
    read_netcdf,
    read_stored_header,
    write_netcdf,
    write_text_atomically,
)
from continuum_swr_replay.tables.io import read_table, write_table
from continuum_swr_replay.tables.session_keys import SessionKey

from .series_form import BaseSeriesModel, VisitRateSettings

__all__ = [
    "COHORT_FORMAT",
    "FIT_FORMAT",
    "UNIT_FIELDS",
    "VISIT_RULES",
    "FitFamily",
    "StoredCohort",
    "StoredFit",
    "StoredRows",
    "check_rules_selection",
    "cohort_rules",
    "require_current_rules",
    "require_current_visit_rules",
    "check_visit_rules",
    "cohort_visit_rules",
    "fit_header",
    "load_cohort",
    "load_fit",
    "model_entry",
    "model_from_entry",
    "models_digest",
    "read_fit",
    "save_cohort",
    "save_fit",
    "settings_entry",
    "settings_from_entry",
    "visit_rules_entry",
]

# removed with the mPFC call sites (step 6): VISIT_RULES, visit_rules_entry,
# check_visit_rules, cohort_visit_rules and require_current_visit_rules, which
# only the mPFC store calls; the rate and content stores record ``rules``.
VISIT_RULES = "visit_rules"

#: The format of a stored fit; :func:`read_fit` refuses another.
FIT_FORMAT = 3

#: The format of a stored cohort; :func:`load_cohort` refuses another.
COHORT_FORMAT = 1

#: The scalar fields of a ``FitRecord``, one column each of ``units.parquet``.
UNIT_FIELDS = (
    "model",
    "kind",
    "animal",
    "session_date",
    "epoch",
    "likelihood",
    "n_rows",
    "n_units",
    "n_events",
    "status",
    "newton_decrement",
    "n_iter",
    "no_fit",
    "fit_by",
)

#: The fields of a ``FitRecord`` stored as arrays (``arrays.nc``).
_ARRAY_FIELDS = ("coef", "vcov")


class FitFamily(NamedTuple):
    """The family a stored fit belongs to: what its header names and
    :func:`read_fit` checks.

    Attributes
    ----------
    name : str
        The header's ``family``.
    digest : str
        The digest of the family's definition in the code now
        (:func:`models_digest`, or the rate series' ``family_digest``).
    """

    name: str
    digest: str


class StoredCohort(NamedTuple):
    """A cohort piece's content in the store's three kinds.

    Attributes
    ----------
    tables : dict of str to dict of (animal, session_date, epoch) to pd.DataFrame
        Each table's rows by session, each with a default index (``0..n-1``)
        and no ``attrs``; a table need not have every session, and a table
        of no session is not written (it reads back absent). Its file is
        ``<stem>.<name>.parquet``, a part of
        a part of the header.
    arrays : dict of str to dict of (animal, session_date, epoch) to np.ndarray
        Each array's float64 values by session, 1-D, of any length.
    fields : dict
        JSON: every other field of the cohort.
    rules : dict or None
        The record of the rules the cohort was made under, as read back
        (``rules``); None for a cohort to be written (:func:`save_cohort` is
        given it) or one stored before the rules were recorded.
    """

    tables: dict[str, dict[SessionKey, pd.DataFrame]]
    arrays: dict[str, dict[SessionKey, np.ndarray]]
    fields: dict
    rules: dict | None = None


class StoredFit(NamedTuple):
    """A stored fit as :func:`read_fit` reads it, before its designs are
    built again.

    Attributes
    ----------
    path : Path
        Its header file.
    header : dict
        The header (module docstring).
    records : list of FitRecord
        One per unit, in the fit's order.
    animal_fit : Path or None
        The header file of the animal fit a day or session fit holds its
        penalties from (checked against its sha256); None for an animal fit.
    """

    path: Path
    header: dict
    records: list[FitRecord]
    animal_fit: Path | None


def models_digest(name: str, models: Mapping) -> str:
    """A digest of a family defined by its name and its table of models (each
    model's terms and parent; ``series_form.BaseSeriesModel``)."""
    defined = (
        name,
        tuple(
            (model, tuple(spec.terms), spec.parent)
            for model, spec in sorted(models.items())
        ),
    )
    return hashlib.sha256(repr(defined).encode()).hexdigest()


def model_entry(spec: BaseSeriesModel) -> dict:
    """A model's entry as a header stores it: its fields, ``terms`` a list."""
    entry = dataclasses.asdict(spec)
    entry["terms"] = list(entry["terms"])
    return entry


def model_from_entry(model_type: type, entry: Mapping) -> Any:
    """The model of a stored entry, of the family's model class."""
    return model_type(**{**entry, "terms": tuple(entry["terms"])})


def settings_entry(settings: VisitRateSettings) -> dict:
    """The settings as a header stores them: each field as the fit used it,
    never a pointer to a default that can move. A mapping is a dict; the
    active analysis exclusions are always the resolved list of reasons in
    ``analysis_exclusions.REASONS``' order (``active_reasons``: the default set
    resolved now, ``[]`` for none), never null; the cap on the time since
    arrival (``visit_time_cap_s``) is null only for no cap, which is a value,
    not a default; the arrival range is always a number."""
    out = {}
    for f in dataclasses.fields(settings):
        value = getattr(settings, f.name)
        if f.name == "analysis_exclusions":
            value = list(analysis_exclusions.active_reasons(value))
        elif isinstance(value, Mapping):
            value = dict(value)
        out[f.name] = value
    return out


def settings_from_entry(entry: Mapping) -> VisitRateSettings:
    """The settings of a stored entry, every field as stored.

    Raises
    ------
    ValueError
        If the entry lacks a field the settings have now (it was stored
        before the field existed, so its fit was made with other rows or
        another basis): naming the missing fields, not taking the class
        default. If its analysis exclusions are null (a pointer to the
        default set, not the set the fit used).
    """
    missing = sorted(
        {f.name for f in dataclasses.fields(VisitRateSettings)} - set(entry)
    )
    if missing:
        raise ValueError(
            f"stored series settings lack the settings {missing}: they were "
            f"written before these existed; {ADVICE}"
        )
    if entry["analysis_exclusions"] is None:
        raise ValueError(
            "stored series settings name the default analysis exclusions (null), "
            f"not the reasons the fit used; {ADVICE}"
        )
    return VisitRateSettings(**entry)


def check_rules_selection(header: Mapping, path: Path) -> None:
    """Refuse a stored header whose record of the rules does not say what its
    own settings say: the header holds the cap, the arrival range and the
    active exclusions twice, in ``settings`` and in ``rules.selection``
    (``analysis_rules.selection_disagreement``). The rate, content and mPFC
    stores call it on every header that holds both.

    Raises
    ------
    ValueError
        If the header records no rules, or their selection disagrees with its
        settings, naming each differing leaf.
    """
    if not isinstance(header.get(RULES), Mapping):
        raise ValueError(f"{path} was made before the rules were recorded; {ADVICE}")
    differ = selection_disagreement(header[RULES], header["settings"])
    if differ:
        raise ValueError(
            f"{path}: its record of the rules does not agree with its settings: "
            + "; ".join(differ)
        )


def cohort_rules(cohort: Mapping, settings: Any = None) -> dict | None:
    """The record of the rules a cohort was made under: a stored cohort's
    (:class:`StoredRows`; None when it records none), else that of the code
    now for ``settings`` (a cohort made in this process)."""
    if isinstance(cohort, StoredRows):
        return cohort.rules
    return analysis_rules(settings)


def require_current_rules(cohort: Mapping, path: Path, run_settings: Any) -> None:
    """Refuse to fit or hold out a cohort made under other rules than its
    run's now: a run is not continued under other rules than its own
    (``analysis_rules.rules_staleness`` in CONTINUE mode).

    Parameters
    ----------
    cohort : the series' cohort rows (a stored cohort's, :class:`StoredRows`)
    path : Path
        The cohort's file, for the message.
    run_settings : mapping or VisitRateSettings
        The run's settings (the plan's).

    Raises
    ------
    ValueError
        If the cohort records no rules, or others than the run's.
    """
    note = rules_staleness(
        cohort_rules(cohort, run_settings),
        f"{path}: the cohort",
        run_settings=run_settings,
        advice="a run is not continued under other rules than its own; make the "
        "cohort again (a new run)",
    )
    if note is not None:
        raise ValueError(note)


# removed with the mPFC call sites (step 6)
def visit_rules_entry() -> dict:
    """The rules of the visits a cohort or a fit was made under, as its header
    stores them (:data:`VISIT_RULES`): ``visit_end`` (``session_cache.VISIT_END``,
    read now) and ``analysis_exclusions_run`` (the pinned run of analysis
    exclusions, ``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``, read now; None:
    none pinned, so no exclusion applied whatever the settings name)."""
    return {
        "visit_end": session_cache.VISIT_END,
        "analysis_exclusions_run": pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN,
    }


# removed with the mPFC call sites (step 6)
def check_visit_rules(header: Mapping, path: Path) -> dict:
    """A stored header's :data:`VISIT_RULES` entry, each of its fields there.

    Raises
    ------
    ValueError
        If the header has no entry, or the entry lacks a field: it was stored
        before the field existed.
    """
    entry = header.get(VISIT_RULES)
    missing = (
        sorted(visit_rules_entry())
        if not isinstance(entry, Mapping)
        else sorted(set(visit_rules_entry()) - set(entry))
    )
    if missing:
        raise ValueError(
            f"{path}: the stored visit rules lack {missing}: written before "
            f"these were stored; {ADVICE}"
        )
    return dict(entry)


class StoredRows(dict):
    """A stored cohort's rows of one kind (session key -> rows), as a series'
    reader of cohorts gives them to a reader of fits, with the record of the
    rules the cohort was made under (``rules``; None: it records none)."""

    def __init__(self, rows: Mapping, rules: Mapping | None) -> None:
        super().__init__(rows)
        self.rules = None if rules is None else dict(rules)


# removed with the mPFC call sites (step 6)
def cohort_visit_rules(cohort: Mapping) -> dict:
    """The visit rules a cohort was made under: a stored cohort's
    (:class:`StoredRows`), else those of the code now (a cohort made in this
    process)."""
    rules = getattr(cohort, "visit_rules", None)
    return visit_rules_entry() if rules is None else dict(rules)


# removed with the mPFC call sites (step 6)
def require_current_visit_rules(cohort: Mapping, path: Path) -> None:
    """Refuse to fit a cohort made under other visit rules than the code's
    now: a run is not continued under other rules than its cohort's.

    Parameters
    ----------
    cohort : the series' cohort rows (a stored cohort's, :class:`StoredRows`)
    path : Path
        The cohort's file, for the message.

    Raises
    ------
    ValueError
        If :func:`cohort_visit_rules` is not :func:`visit_rules_entry`.
    """
    made, now = cohort_visit_rules(cohort), visit_rules_entry()
    if made != now:
        raise ValueError(
            f"{path}: the cohort was made under the visit rules {made}, the code's "
            f"are {now}: a run is not continued under other rules than its "
            "cohort's; make the cohort again (a new run)"
        )


def _padded(values: Sequence[np.ndarray], width: int) -> np.ndarray:
    out = np.full((len(values), width), np.nan)
    for i, value in enumerate(values):
        out[i, : len(value)] = value
    return out


# --- Cohorts ----------------------------------------------------------------------


def _key(key: SessionKey) -> list[str]:
    return [str(part) for part in key]


def save_cohort(path: Path, cohort: StoredCohort, rules: Mapping) -> Path:
    """Store a cohort: each table as one parquet file of its sessions' rows,
    the arrays in one netCDF file, and the header ``path``
    (``<stem>.cohort.json``) with the fields, each table's and array's
    sessions and lengths, and under ``parts`` each file's name and sha256
    (``<table>.parquet``, ``arrays.nc``).

    Parameters
    ----------
    path : Path
        The header file (``runs.series_pieces.cohort_path``); its folder is
        made.
    cohort : StoredCohort
    rules : mapping
        The record of the rules it was made under
        (``analysis_rules.analysis_rules`` of the run's settings).

    Returns
    -------
    Path
        ``path``.

    Raises
    ------
    ValueError
        If a table's frame has another index than ``0..n-1``, or ``attrs``;
        an array is not 1-D float64; or ``path`` is not a cohort header.
    """
    path = Path(path)
    if not path.name.endswith(COHORT_HEADER):
        raise ValueError(f"{path}: a cohort's header ends in {COHORT_HEADER}")
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {
        "format": COHORT_FORMAT,
        "tables": {},
        "arrays": None,
        "fields": cohort.fields,
        RULES: dict(rules),
        "parts": {},
    }
    for name, frames in cohort.tables.items():
        if not frames:
            continue  # a table with no session is not written
        for key, frame in frames.items():
            if not frame.index.equals(pd.RangeIndex(len(frame))):
                raise ValueError(
                    f"table {name!r} of {'/'.join(key)}: the store keeps a default "
                    "index (0..n-1) only"
                )
            if frame.attrs:
                raise ValueError(
                    f"table {name!r} of {'/'.join(key)}: the store keeps no attrs"
                )
        file = part_path(path, f"{name}.parquet")
        write_table(pd.concat(list(frames.values()), ignore_index=True), file)
        header["tables"][name] = {
            "sessions": [_key(key) for key in frames],
            "n_rows": [len(frame) for frame in frames.values()],
        }
        header["parts"][f"{name}.parquet"] = part_entry(file)
    if cohort.arrays:
        variables, names = {}, {}
        for name, by_session in cohort.arrays.items():
            for key, value in by_session.items():
                if value.ndim != 1 or value.dtype != np.float64:
                    raise ValueError(
                        f"array {name!r} of {'/'.join(key)}: the store keeps 1-D "
                        f"float64 arrays, not {value.dtype} of shape {value.shape}"
                    )
            values = list(by_session.values())
            width = max((len(v) for v in values), default=0)
            dims = (f"{name}_session", f"{name}_value")
            variables[name] = (dims, _padded(values, width))
            names[name] = {
                "sessions": [_key(key) for key in by_session],
                "n_values": [len(v) for v in values],
            }
        file = part_path(path, "arrays.nc")
        write_netcdf(file, xr.Dataset(variables))
        header["arrays"] = {"names": names}
        header["parts"]["arrays.nc"] = part_entry(file)
    write_text_atomically(path, dumps_standard_json(header, indent=1) + "\n")
    return path


def load_cohort(path: Path) -> StoredCohort:
    """A cohort stored by :func:`save_cohort`, each part's sha256 checked.

    Raises
    ------
    ValueError
        If the header is not of :data:`COHORT_FORMAT`, or a part is missing or
        has changed since it was written.
    """
    path = Path(path)
    header = read_stored_header(path, COHORT_FORMAT, "cohort")
    tables: dict[str, dict[SessionKey, pd.DataFrame]] = {}
    for name, entry in header["tables"].items():
        rows = read_table(check_part(path, header["parts"][f"{name}.parquet"]))
        rows.attrs = {}
        bounds = np.concatenate([[0], np.cumsum(entry["n_rows"], dtype=np.int64)])
        if bounds[-1] != len(rows):
            raise ValueError(
                f"{path}: table {name!r} has {len(rows)} rows, not {bounds[-1]}"
            )
        tables[name] = {
            tuple(key): rows.iloc[int(start) : int(end)].reset_index(drop=True)
            for key, start, end in zip(
                entry["sessions"], bounds[:-1], bounds[1:], strict=True
            )
        }
    arrays: dict[str, dict[SessionKey, np.ndarray]] = {}
    if header["arrays"] is not None:
        dataset = read_netcdf(check_part(path, header["parts"]["arrays.nc"]))
        for name, entry in header["arrays"]["names"].items():
            values = dataset[name].values
            arrays[name] = {
                tuple(key): values[i, :n].copy()
                for i, (key, n) in enumerate(
                    zip(entry["sessions"], entry["n_values"], strict=True)
                )
            }
    return StoredCohort(tables, arrays, header["fields"], header.get(RULES))


# --- Fits -------------------------------------------------------------------------


def save_fit(fit: Any, path: Path, family: FitFamily, cohort: Any) -> Path:
    """Store a fit: its records' scalar fields, the other fields, the
    coefficients and covariances, and the header ``path``
    (``<stem>.fit.json``; module docstring).

    Parameters
    ----------
    fit : a fit of the rate or content series
        With ``spec``, ``kind``, ``settings``, ``records`` (``FitRecord``) and
        ``animal_fit``.
    path : Path
        The header file (``runs.series_pieces.fit_path``); its folder must
        exist. A day or session fit's animal fit must be stored first, at
        ``runs.series_pieces.animal_fit_path(path, fit_by)``: the header names
        that file and its sha256, and does not copy it.
    family : FitFamily
        The family the header names.
    cohort : the series' cohort rows the fit was made from
        Its record of the rules (:func:`cohort_rules`) is the header's
        ``rules``: a fit records the rules of its cohort, not the code's; its
        selection must agree with the fit's settings
        (:func:`check_rules_selection`).

    Returns
    -------
    Path
        ``path``.

    Raises
    ------
    ValueError
        If ``path`` is not a fit header, or a day or session fit's animal fit
        is not stored at its path as that fit (its family, model, kind and
        settings); or the cohort's rules do not agree with the fit's settings.
    """
    path = Path(path)
    if not path.name.endswith(FIT_HEADER):
        raise ValueError(f"{path}: a fit's header ends in {FIT_HEADER}")
    animal = None
    if fit.animal_fit is not None:
        animal_path = animal_fit_path(path, fit.settings.fit_by)
        stored = fit_header(animal_path) if animal_path.exists() else {}
        expected = {
            "family": family.name,
            "model": model_entry(fit.animal_fit.spec),
            "kind": fit.animal_fit.kind,
            "settings": settings_entry(fit.animal_fit.settings),
        }
        if any(stored.get(k) != v for k, v in expected.items()):
            raise ValueError(
                f"{path}: a {fit.settings.fit_by} fit's animal fit must be stored "
                f"first, at {animal_path}"
            )
        animal = part_entry(animal_path)
    records = fit.records
    units = pd.DataFrame(
        {name: [getattr(r, name) for r in records] for name in UNIT_FIELDS}
    )
    units_file = part_path(path, "units.parquet")
    write_table(units, units_file)
    skipped = {*UNIT_FIELDS, *_ARRAY_FIELDS}
    text = "".join(
        dumps_standard_json(
            {
                f.name: getattr(record, f.name)
                for f in dataclasses.fields(record)
                if f.name not in skipped
            }
        )
        + "\n"
        for record in records
    )
    records_file = part_path(path, "records.jsonl")
    write_text_atomically(records_file, text)
    widths = [len(r.coef_names) for r in records]
    p = max(widths, default=0)
    vcov = np.full((len(records), p, p), np.nan)
    names = np.full((len(records), p), "", dtype=object)
    for i, (record, n) in enumerate(zip(records, widths, strict=True)):
        vcov[i, :n, :n] = np.asarray(record.vcov, dtype=np.float64).reshape(n, n)
        names[i, :n] = record.coef_names
    arrays = xr.Dataset(
        {
            "coef": (
                ("unit", "column"),
                _padded([np.asarray(r.coef, dtype=np.float64) for r in records], p),
            ),
            "vcov": (("unit", "column", "column_2"), vcov),
            "coef_name": (("unit", "column"), names),
            "n_coef": (("unit",), np.asarray(widths, dtype=np.int64)),
        }
    )
    arrays_file = part_path(path, "arrays.nc")
    write_netcdf(arrays_file, arrays)
    header = {
        "format": FIT_FORMAT,
        "family": family.name,
        "family_digest": family.digest,
        "model": model_entry(fit.spec),
        "kind": fit.kind,
        "settings": settings_entry(fit.settings),
        RULES: cohort_rules(cohort, fit.settings),
        "animal_fit": animal,
        "n_units": len(records),
        "parts": {
            "units": part_entry(units_file),
            "records": part_entry(records_file),
            "arrays": part_entry(arrays_file),
        },
    }
    check_rules_selection(header, path)
    write_text_atomically(path, dumps_standard_json(header, indent=1) + "\n")
    return path


def fit_header(path: Path) -> dict:
    """The header of a fit stored by :func:`save_fit`, its parts not read.

    Raises
    ------
    ValueError
        If the file is not a stored fit of :data:`FIT_FORMAT`.
    """
    return read_stored_header(path, FIT_FORMAT, "fit")


def read_fit(path: Path, family: FitFamily) -> StoredFit:
    """A fit's header and records, each part's sha256 checked, the designs
    not built (:func:`load_fit` builds them).

    Parameters
    ----------
    path : Path
        The header file.
    family : FitFamily
        The family the fit must be of.

    Raises
    ------
    ValueError
        If the file is not a stored fit of :data:`FIT_FORMAT`, its family is
        not ``family`` or is defined otherwise than in the code now (its
        digest differs), a part or the animal fit's header is missing or has
        changed since the header was written, or the coefficient names of
        the arrays are not the records'; or it records no rules, or their
        selection disagrees with its settings (:func:`check_rules_selection`).
    """
    path = Path(path)
    header = fit_header(path)
    if header.get("family") != family.name:
        raise ValueError(
            f"{path}: a fit of the family {header.get('family')!r}, not {family.name!r}"
        )
    if header.get("family_digest") != family.digest:
        raise ValueError(
            f"{path}: the fit's family {family.name!r} is defined otherwise in the "
            f"code now (its digest differs); {ADVICE}"
        )
    check_rules_selection(header, path)
    parts = header["parts"]
    units = read_table(check_part(path, parts["units"]))
    lines = check_part(path, parts["records"]).read_text().splitlines()
    arrays = read_netcdf(check_part(path, parts["arrays"]))
    animal = (
        None if header["animal_fit"] is None else check_part(path, header["animal_fit"])
    )
    if not (len(units) == len(lines) == arrays.sizes["unit"] == header["n_units"]):
        raise ValueError(
            f"{path}: its parts hold {len(units)}, {len(lines)} and "
            f"{arrays.sizes['unit']} units, the header {header['n_units']}"
        )
    n_coef = arrays["n_coef"].values
    coef, vcov = arrays["coef"].values, arrays["vcov"].values
    coef_name = arrays["coef_name"].values
    records = []
    for i, (scalars, line) in enumerate(
        zip(units.to_dict("records"), lines, strict=True)
    ):
        n = int(n_coef[i])
        fields = {**scalars, **loads_standard_json(line)}
        names = [str(name) for name in coef_name[i, :n]]
        if names != list(fields["coef_names"]):
            raise ValueError(
                f"{path}: unit {i}'s coefficient names in its arrays are not its "
                "record's"
            )
        fields["coef"] = coef[i, :n].tolist()
        fields["vcov"] = vcov[i, :n, :n].tolist()
        records.append(FitRecord(**fields))
    return StoredFit(path, header, records, animal)


def load_fit(
    path: Path,
    family: FitFamily,
    cohort: Any,
    make: Callable[[StoredFit, Any, Any], Any],
    memo: dict | None = None,
) -> Any:
    """A stored fit with each unit's design built again and checked: its
    animal fit first (a day or session fit), then the fit, each by ``make``.

    Parameters
    ----------
    path : Path
        The header file.
    family : FitFamily
    cohort : the series' cohort rows of the fit's kind
        As the fit was given them (the stored cohort's ``cohort``).
    make : callable
        ``(stored fit, cohort, animal fit or None) -> the fit``: builds each
        unit's design again and checks it against its record, at a read
        (``stored_designs.rebuilt_designs``) or fully
        (``stored_designs.checked_designs``).
    memo : dict, optional
        The fits loaded before by the same ``make`` with the same ``cohort``,
        by (header file, its sha256), and the fits loaded here are added: an
        animal fit found there (by the file and sha256 the day fit's header
        names, which :func:`read_fit` checks) is not built and checked again
        (``series_runner.verify_fits`` keeps one per animal and kind).

    Raises
    ------
    ValueError
        As :func:`read_fit`; or if the fit's record of the rules is not the
        cohort's (:func:`cohort_rules`): a fit and a cohort of two runs.
    RebuiltDesignMismatch
        If a design built again is not the fit's.
    """
    stored = read_fit(path, family)
    note = rules_staleness(
        stored.header[RULES],
        f"{path}: the fit",
        against=cohort_rules(cohort, stored.header["settings"]),
        against_what="the cohort it is read with",
        advice="they are not one run's",
    )
    if note is not None:
        raise ValueError(note)
    animal = None
    if stored.animal_fit is not None:
        key = (stored.animal_fit.resolve(), stored.header["animal_fit"]["sha256"])
        animal = None if memo is None else memo.get(key)
        if animal is None:
            animal = load_fit(stored.animal_fit, family, cohort, make, memo)
    fit = make(stored, cohort, animal)
    if memo is not None:
        memo[Path(path).resolve(), sha256_file(path)] = fit
    return fit
