"""What a runner of the visit rate series needs beside the models: a fit on
disk, and the rows of the kind model from the two kinds' cohort rows.

A fit (``visit_rate.VisitRateFit``: the model, the kind, the settings, each
unit's design and record, and at a day the animal fit whose penalties it
holds) is stored whole, so that every reading of
``visit_rate_statistics`` runs on a stored fit without a new fit
(:func:`save_fit`, :func:`load_fit`). The file is a pickle: it holds the
designs, whose bases and constants the readings need. The file is a header
(plain types: the format, the family's name and a digest of its definition)
and then the fit. A pickle names the classes by their modules, so a file
written before a class moves to another module cannot be read after the
move: :func:`load_fit` then refuses it with a message (it does not half-load
it); the records are also written as JSON lines (:func:`save_fit`), which any
later code can read. The family of a fit (``visit_rate.RATE_FAMILY``,
``event_kind_model.KIND_FAMILY``) is read back as the module's own object,
since readers test it by identity, and only when the code's definition of
that family has the digest the header recorded (:func:`family_digest`).
A fit of another series (the content series' ``ContentSeriesFit``) is stored
and read by the same two functions with its :class:`FitFamily`: the header
names that family and the digest of its table of models
(:func:`models_digest`), and the fit read back must be of its class.

The kind model's rows (``event_kind_model.kind_cohort_rows``) are built from
the stop, event and port tables, by the cohort step of each kind.
:func:`kind_cohort_from` builds the same rows from the two kinds' cohort rows
already made (``visit_rate.cohort_rows``), so that a runner makes each
kind's cohort rows once and reads the kind model's rows from them; with the
rows of the cohort step it gives exactly what ``kind_cohort_rows`` gives.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import numpy as np

from continuum_swr_replay.runs.io import json_ready
from continuum_swr_replay.tables.io import write_atomically

from . import event_kind_model as ekm
from . import visit_rate as vr

__all__ = [
    "FIT_FORMAT",
    "FitFamily",
    "family_digest",
    "kind_cohort_from",
    "load_fit",
    "models_digest",
    "records_path",
    "save_fit",
]

#: The format of a stored fit; :func:`load_fit` refuses another.
FIT_FORMAT = 2


def _qualified(value: object) -> str | None:
    if value is None:
        return None
    return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', '')}"


def family_digest(family: vr.SeriesFamily) -> str:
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


class FitFamily(NamedTuple):
    """The family a stored fit of another series than the rate series'
    belongs to: what its header names and :func:`load_fit` checks.

    Attributes
    ----------
    name : str
        The header's ``family``.
    digest : str
        The digest of the family's definition in the code now
        (:func:`models_digest`).
    fit_type : type
        The class of its fits.
    """

    name: str
    digest: str
    fit_type: type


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


def records_path(path: Path) -> Path:
    """The records' file of a fit stored at ``path`` (:func:`save_fit`):
    ``<path stem>.records.jsonl`` beside it."""
    path = Path(path)
    return path.with_name(f"{path.stem}.records.jsonl")


def save_fit(fit, path: Path, family: FitFamily | None = None) -> Path:
    """Store a fit whole, and its records as JSON lines beside it.

    Parameters
    ----------
    fit : VisitRateFit, or a fit of ``family``
        A fit with ``records`` (``FitRecord``).
    path : Path
        The fit's file (``.pkl``); its folder must exist.
    family : FitFamily, optional
        The family of a fit that is not a ``VisitRateFit``; None for a
        ``VisitRateFit``, whose header names its own family (``fit.family``).

    Returns
    -------
    Path
        The records' file, ``<path stem>.records.jsonl``: one JSON object per
        record (``FitRecord``'s fields, NaN as null), in the fit's order.
    """
    path = Path(path)
    header = {
        "format": FIT_FORMAT,
        "family": fit.family.name if family is None else family.name,
        "family_digest": family_digest(fit.family) if family is None else family.digest,
    }
    body = pickle.dumps(header, protocol=pickle.HIGHEST_PROTOCOL) + pickle.dumps(
        fit, protocol=pickle.HIGHEST_PROTOCOL
    )
    write_atomically(path, lambda temporary: temporary.write_bytes(body))
    records = records_path(path)
    text = "".join(
        json.dumps(json_ready(dataclasses.asdict(record)), allow_nan=False) + "\n"
        for record in fit.records
    )
    write_atomically(records, lambda temporary: temporary.write_text(text))
    return records


def load_fit(path: Path, family: FitFamily | None = None):
    """A fit stored by :func:`save_fit`.

    Parameters
    ----------
    path : Path
    family : FitFamily, optional
        The family the fit must be of, for a fit that is not a
        ``VisitRateFit``; None for a ``VisitRateFit`` (of a family of the rate
        series, read back as the module's own family object).

    Raises
    ------
    ValueError
        If the file is not a stored fit of :data:`FIT_FORMAT` (a file written
        without the header, as the content series' fits were before they
        shared it, among them), its family is unknown, not ``family``, or
        defined otherwise than in the code now (:func:`family_digest`,
        :func:`models_digest`), or a class it names has moved or is gone.
    """
    with open(path, "rb") as handle:
        header = pickle.load(handle)
        if not (isinstance(header, dict) and header.get("format") == FIT_FORMAT):
            raise ValueError(f"{path} is not a stored fit of format {FIT_FORMAT}")
        if family is None:
            known = _FAMILIES.get(header.get("family"))
            if known is None:
                raise ValueError(
                    f"{path}: a fit of an unknown family {header.get('family')!r}"
                )
            name, digest = known.name, family_digest(known)
        elif header.get("family") != family.name:
            raise ValueError(
                f"{path}: a fit of the family {header.get('family')!r}, not "
                f"{family.name!r}"
            )
        else:
            name, digest = family.name, family.digest
        if header.get("family_digest") != digest:
            raise ValueError(
                f"{path}: the fit's family {name!r} is defined otherwise in "
                "the code now (its digest differs); read it with the code of its "
                "commit (its provenance), or fit it again"
            )
        try:
            fit = pickle.load(handle)
        except (ImportError, AttributeError) as error:
            raise ValueError(
                f"{path}: a class the fit names has moved or is gone ({error}); read "
                "it with the code of its commit (its provenance), or fit it again"
            ) from error
    if not isinstance(fit, vr.VisitRateFit if family is None else family.fit_type):
        raise ValueError(f"{path} is not a stored fit of format {FIT_FORMAT}")
    return _with_module_family(fit) if family is None else fit


#: The families of the series, by name: a fit read back takes these objects.
_FAMILIES = {family.name: family for family in (vr.RATE_FAMILY, ekm.KIND_FAMILY)}


def _with_module_family(fit: vr.VisitRateFit) -> vr.VisitRateFit:
    """The fit (and its animal fit) with the module's family object of the
    same name in place of the copy the pickle made."""
    if fit.family.name not in _FAMILIES:
        raise ValueError(f"a fit of an unknown family: {fit.family.name!r}")
    animal_fit = None if fit.animal_fit is None else _with_module_family(fit.animal_fit)
    return fit._replace(family=_FAMILIES[fit.family.name], animal_fit=animal_fit)


def kind_cohort_from(swr: vr.CohortRows, no_swr: vr.CohortRows) -> vr.CohortRows:
    """One session's rows of the kind model, from its two kinds' cohort rows.

    The rule of ``event_kind_model.kind_cohort_rows``: the two kinds' rows
    are the same bins (checked); each bin gives one row for each of its SWR
    starts (``is_swr`` 1) and one for each of its No SWR starts (``is_swr``
    0), in the bins' order, with every column of the SWR rows but the count;
    the design rows are the SWR rows.

    Parameters
    ----------
    swr, no_swr : CohortRows
        One session's cohort rows of SWR and of No SWR
        (``visit_rate.cohort_rows``, the same bins). The visit covariates are
        read from the SWR rows.

    Returns
    -------
    CohortRows
        As ``kind_cohort_rows`` returns it: ``rows`` of shape
        ``(n_starts, n_columns)``, ``design_rows`` the SWR rows, ``counts``
        with ``SWR``, ``No SWR``, ``rows``, ``starts_swr``, ``starts_no_swr``
        and, where the SWR rows have them, ``visit_covariates``.

    Raises
    ------
    ValueError
        If the rows are not of SWR and No SWR, the two kinds' bins differ, a
        count is not a whole number, or the starts are not the kinds'
        ``events_selected``.
    """
    if (swr.kind, no_swr.kind) != ("SWR", "No SWR"):
        raise ValueError(f"rows of SWR and No SWR, not {swr.kind!r}, {no_swr.kind!r}")
    a, b = swr.rows, no_swr.rows
    same = ("bin_start_s", vr.UNIT, vr.EXPOSURE)
    if len(a) != len(b) or not all(
        np.array_equal(a[c].to_numpy(), b[c].to_numpy()) for c in same
    ):
        raise ValueError("the SWR and No SWR cohort rows are not the same bins")
    n_swr = a[vr.RESPONSE].to_numpy(dtype=float)
    n_no_swr = b[vr.RESPONSE].to_numpy(dtype=float)
    if not all(
        np.array_equal(n, np.round(n)) and (n >= 0).all() for n in (n_swr, n_no_swr)
    ):
        raise ValueError("a bin's count of starts is not a whole number")
    n_swr, n_no_swr = n_swr.astype(np.int64), n_no_swr.astype(np.int64)
    position = np.arange(len(a))
    bin_of = np.concatenate([np.repeat(position, n_swr), np.repeat(position, n_no_swr)])
    is_swr = np.concatenate([np.ones(n_swr.sum()), np.zeros(n_no_swr.sum())])
    order = np.lexsort((-is_swr, bin_of))
    rows = a.iloc[bin_of[order]].reset_index(drop=True)
    rows = rows.drop(columns=[vr.RESPONSE])
    rows[ekm.KIND_RESPONSE] = is_swr[order]
    counts = {
        "SWR": swr.counts,
        "No SWR": no_swr.counts,
        "rows": len(rows),
        "starts_swr": int(n_swr.sum()),
        "starts_no_swr": int(n_no_swr.sum()),
    }
    if counts["starts_swr"] != swr.counts["events_selected"] or (
        counts["starts_no_swr"] != no_swr.counts["events_selected"]
    ):
        raise ValueError("the rows are not the two kinds' counted starts")
    if "visit_covariates" in swr.counts:
        counts["visit_covariates"] = swr.counts["visit_covariates"]
    return vr.CohortRows(ekm.KIND, rows, counts, design_rows=a)
