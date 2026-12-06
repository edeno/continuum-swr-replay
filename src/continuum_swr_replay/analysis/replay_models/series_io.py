"""A stored fit of a model series, whatever its family: one file, a header
and the fit (:func:`save_fit`, :func:`load_fit`).

A fit is stored whole, so that every reading of it runs on a stored fit
without a new fit. The file is a pickle: it holds the designs, whose bases and
constants the readings need. The file is a header (plain types: the format,
the family's name and a digest of its definition) and then the fit. A pickle
names the classes by their modules, so a file written before a class moves to
another module is read only through the move's entry in
``runs.stored_objects.MOVED`` (:func:`load_fit` reads with
``runs.stored_objects.load``); without one, :func:`load_fit` refuses it with a
message (it does not half-load it). The records are also written as JSON lines
(:func:`save_fit`), which any later code can read.

Each family gives its :class:`FitFamily`: what the header names and
:func:`load_fit` checks. The rate series' (``rate.series_io``) is the family
named in the fit, with the digest of its definition; the content series'
(``content.content_series_family``) names the family and the digest of its
table of models (:func:`models_digest`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

from continuum_swr_replay.runs import stored_objects
from continuum_swr_replay.runs.io import json_ready
from continuum_swr_replay.runs.series_pieces import records_path
from continuum_swr_replay.tables.io import write_atomically

__all__ = [
    "FIT_FORMAT",
    "FitFamily",
    "fit_header",
    "load_fit",
    "models_digest",
    "save_fit",
]

#: The format of a stored fit; :func:`load_fit` refuses another.
FIT_FORMAT = 2


class FitFamily(NamedTuple):
    """The family a stored fit belongs to: what its header names and
    :func:`load_fit` checks.

    Attributes
    ----------
    name : str
        The header's ``family``.
    digest : str
        The digest of the family's definition in the code now
        (:func:`models_digest`, or the rate series' ``family_digest``).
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


def save_fit(fit, path: Path, family: FitFamily) -> Path:
    """Store a fit whole, and its records as JSON lines beside it.

    Parameters
    ----------
    fit : a fit of ``family``
        A fit with ``records`` (``FitRecord``).
    path : Path
        The fit's file (``.pkl``); its folder must exist.
    family : FitFamily
        The family the header names.

    Returns
    -------
    Path
        The records' file, ``<path stem>.records.jsonl``: one JSON object per
        record (``FitRecord``'s fields, NaN as null), in the fit's order.
    """
    path = Path(path)
    header = {
        "format": FIT_FORMAT,
        "family": family.name,
        "family_digest": family.digest,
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


def _read_header(handle, path: Path) -> dict:
    header = stored_objects.load(handle)
    if not (isinstance(header, dict) and header.get("format") == FIT_FORMAT):
        raise ValueError(f"{path} is not a stored fit of format {FIT_FORMAT}")
    return header


def fit_header(path: Path) -> dict:
    """The header of a fit stored by :func:`save_fit` (the format, the
    family's name and digest), the fit not read.

    Raises
    ------
    ValueError
        If the file is not a stored fit of :data:`FIT_FORMAT`.
    """
    with open(path, "rb") as handle:
        return _read_header(handle, path)


def load_fit(path: Path, family: FitFamily):
    """A fit stored by :func:`save_fit`.

    Parameters
    ----------
    path : Path
    family : FitFamily
        The family the fit must be of.

    Raises
    ------
    ValueError
        If the file is not a stored fit of :data:`FIT_FORMAT` (a file written
        without the header, as the content series' fits were before they
        shared it, among them), its family is not ``family``, or is defined
        otherwise than in the code now (its digest differs), or a class it
        names has moved (with no entry in ``runs.stored_objects.MOVED``) or is
        gone.
    """
    with open(path, "rb") as handle:
        header = _read_header(handle, path)
        if header.get("family") != family.name:
            raise ValueError(
                f"{path}: a fit of the family {header.get('family')!r}, not "
                f"{family.name!r}"
            )
        if header.get("family_digest") != family.digest:
            raise ValueError(
                f"{path}: the fit's family {family.name!r} is defined otherwise in "
                "the code now (its digest differs); read it with the code of its "
                "commit (its provenance), or fit it again"
            )
        try:
            fit = stored_objects.load(handle)
        except (ImportError, AttributeError) as error:
            raise ValueError(
                f"{path}: a class the fit names has moved or is gone ({error}); read "
                "it with the code of its commit (its provenance), or fit it again"
            ) from error
    if not isinstance(fit, family.fit_type):
        raise ValueError(f"{path} is not a stored fit of format {FIT_FORMAT}")
    return fit
