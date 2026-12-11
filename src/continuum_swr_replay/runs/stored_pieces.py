"""The standard JSON, the header and the parts, and the netCDF arrays of any
stored piece: what the rate and content series' store
(``analysis/replay_models/series_io.py``) and the mPFC series'
(``analysis/replay_models/mpfc/io.py``, ``family.py``) share, and that knows no
model, setting, cohort or fit.

Every JSON part is standard JSON (no ``NaN`` or ``Infinity`` token): a float
that is not finite is written as the string ``"NaN"``, ``"Infinity"`` or
``"-Infinity"`` (:data:`NON_FINITE`), as the regression references write it,
and read back as that float. So that the strings are not ambiguous, a stored
field may not hold one of these three strings as a string: the writer refuses
it.

A stored piece is a JSON header and parts written beside it: the header holds
each part's file name and sha256 (:func:`part_entry`), and a reader checks both
before it reads a part (:func:`read_stored_header`, :func:`check_part`).
Numeric arrays are one compressed netCDF file (:func:`write_netcdf`,
:func:`read_netcdf`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from continuum_swr_replay.paths import HDF5_WITHOUT_LOCKING
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.tables.io import write_atomically

__all__ = [
    "ADVICE",
    "NON_FINITE",
    "check_part",
    "dumps_standard_json",
    "loads_standard_json",
    "part_entry",
    "read_netcdf",
    "read_stored_header",
    "write_netcdf",
    "write_text_atomically",
]

#: How a JSON part writes a float that is not finite: the string -> the float.
NON_FINITE = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}

#: The zlib level of every compressed netCDF variable.
_COMPLEVEL = 4

#: What a message of a stored piece that cannot be read now advises.
ADVICE = "read it with the code of its commit (its provenance), or fit it again"


# --- JSON -------------------------------------------------------------------------


def _encoded(value: Any, path: str = "") -> Any:
    """``value`` with each float that is not finite as its string of
    :data:`NON_FINITE` and each numpy scalar as its Python value; ``path``
    names where ``value`` sits in the whole (``['fits'][0]``).

    Raises
    ------
    ValueError
        If a string of the value is one of :data:`NON_FINITE`'s.
    TypeError
        If a dict of the value has a key that is not a str: ``json.dumps``
        would write an int, bool or None key as a string that reads back as
        another key, and refuse a numpy key without saying where.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return (
            "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
        )
    if isinstance(value, str):
        if value in NON_FINITE:
            raise ValueError(
                f"a stored field holds the string {value!r}, which the store reads "
                "as a float"
            )
        return value
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                raise TypeError(
                    f"a stored dict at {path or 'the top'} has the key {key!r} of "
                    f"type {type(key).__name__}; a stored key must be a str"
                )
        return {key: _encoded(item, f"{path}[{key!r}]") for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_encoded(item, f"{path}[{i}]") for i, item in enumerate(value)]
    return value


def _decoded(value: Any) -> Any:
    """The inverse of :func:`_encoded`: each string of :data:`NON_FINITE` as
    its float."""
    if isinstance(value, str):
        return NON_FINITE.get(value, value)
    if isinstance(value, dict):
        return {key: _decoded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decoded(item) for item in value]
    return value


def _refused(value: Any) -> Any:
    """``json.dumps``' ``default``: a type JSON cannot hold is refused."""
    raise TypeError(f"a stored field holds a {type(value).__name__}: {value!r}")


def dumps_standard_json(value: Any, **kw: Any) -> str:
    """Standard JSON text of ``value`` (module docstring): a float that is not
    finite is written as one of the strings of :data:`NON_FINITE`, and
    ``allow_nan=False`` holds.

    Parameters
    ----------
    value : object
        Built of dicts, lists, tuples, strings, numbers, booleans, None and
        numpy scalars.
    **kw
        Passed to ``json.dumps`` (for example ``indent``).

    Returns
    -------
    str

    Raises
    ------
    ValueError
        If a string in ``value`` is one of :data:`NON_FINITE`'s.
    TypeError
        If ``value`` holds another type (an array, a path, a class), or a
        dict key that is not a str (named, with the path to it).
    """
    return json.dumps(_encoded(value), default=_refused, allow_nan=False, **kw)


def loads_standard_json(text: str) -> Any:
    """The value of JSON text written by :func:`dumps_standard_json`: each
    string of :data:`NON_FINITE` is read back as its float.

    Parameters
    ----------
    text : str

    Returns
    -------
    object
        What ``json.loads`` gives, with those strings as floats.

    Raises
    ------
    ValueError
        If ``text`` is not JSON.
    """
    return _decoded(json.loads(text))


def write_text_atomically(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically: the file is complete or is not
    there (``tables.io.write_atomically``).

    Parameters
    ----------
    path : Path
        The file; its folder must exist.
    text : str
    """
    write_atomically(path, lambda temporary: temporary.write_text(text))


def read_stored_header(path: Path, format_: int, what: str) -> dict:
    """The header of a stored piece: a JSON file (:func:`loads_standard_json`)
    that holds a dict with ``format`` equal to ``format_``. Its parts are
    not read.

    Parameters
    ----------
    path : Path
        The header file.
    format_ : int
        The format the reader knows.
    what : str
        What the file should be, for the message (``"fit"``, ``"cohort"``).

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        If the file cannot be read or is not JSON, is not a dict, or is of
        another format.
    """
    path = Path(path)
    try:
        header = loads_standard_json(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} is not a stored {what} ({error})") from error
    if not (isinstance(header, dict) and header.get("format") == format_):
        raise ValueError(f"{path} is not a stored {what} of format {format_}")
    return header


def check_part(header_path: Path, part: Mapping) -> Path:
    """A part's file, its sha256 checked against the header's entry.

    Parameters
    ----------
    header_path : Path
        The header file; the part sits beside it.
    part : mapping
        The header's entry of the part, as :func:`part_entry` makes it: the
        ``file`` name and its ``sha256``.

    Returns
    -------
    Path
        The part's file.

    Raises
    ------
    ValueError
        If the file is missing, or its sha256 is not the entry's (it has
        changed since the header was written).
    """
    path = Path(header_path).with_name(part["file"])
    if not path.exists():
        raise ValueError(f"{header_path}: its part {part['file']} is missing")
    found = sha256_file(path)
    if found != part["sha256"]:
        raise ValueError(
            f"{header_path}: its part {part['file']} has changed since it was "
            f"written (sha256 {found}, the header records {part['sha256']}); "
            f"{ADVICE}"
        )
    return path


def part_entry(path: Path) -> dict:
    """The header's entry for a part written beside it.

    Parameters
    ----------
    path : Path
        The part's file, which exists.

    Returns
    -------
    dict
        ``{"file": <file name>, "sha256": <digest of its content>}``.
    """
    return {"file": path.name, "sha256": sha256_file(path)}


# --- Arrays -----------------------------------------------------------------------


def write_netcdf(
    path: Path,
    dataset: xr.Dataset,
    chunks: Mapping[str, Sequence[int]] | None = None,
) -> None:
    """Write a dataset as one compressed netCDF file (``h5netcdf``),
    atomically.

    Every non-empty variable of a numeric dtype (float or integer; bool
    included) is compressed (zlib, level 4); a float or an integer dtype is
    stored as it is, so that a read gives the same dtype and values. A
    3-D float variable is stored with one chunk for each index of its first
    dimension (one unit's covariance), unless ``chunks`` names it.

    Parameters
    ----------
    path : Path
        The file; its folder must exist.
    dataset : xr.Dataset
    chunks : mapping of str to sequence of int, optional
        A variable's name -> its chunk shape, one size per dimension (for
        example ``counts(row, cell)`` stored as ``(n_row, 1)``, to read one
        cell at a time). A variable not named has the default above.

    Raises
    ------
    ValueError
        If ``chunks`` names a variable the dataset does not hold, or a
        chunk shape of another length than the variable's dimensions or
        larger than its shape.
    """
    chunks = {} if chunks is None else chunks
    for name, shape in chunks.items():
        if name not in dataset.data_vars:
            raise ValueError(f"chunks names {name!r}, which the dataset does not hold")
        variable = dataset[name]
        if len(shape) != variable.ndim or any(
            not 0 < c <= n for c, n in zip(shape, variable.shape, strict=True)
        ):
            raise ValueError(
                f"chunks of {name!r}: {tuple(shape)} does not fit its shape "
                f"{variable.shape}"
            )
    encoding: dict[str, dict] = {}
    for name, variable in dataset.data_vars.items():
        if variable.dtype.kind in "fiub" and variable.size:
            entry: dict[str, Any] = {"zlib": True, "complevel": _COMPLEVEL}
            if name in chunks:
                entry["chunksizes"] = tuple(int(c) for c in chunks[name])
            elif variable.ndim == 3 and variable.dtype.kind == "f":
                # one unit's covariance is one chunk
                entry["chunksizes"] = (1, *variable.shape[1:])
            encoding[str(name)] = entry
    write_atomically(
        path,
        lambda temporary: dataset.to_netcdf(
            temporary, engine="h5netcdf", encoding=encoding
        ),
    )


def read_netcdf(path: Path) -> xr.Dataset:
    """A netCDF file (:func:`write_netcdf`) read into memory.

    Parameters
    ----------
    path : Path

    Returns
    -------
    xr.Dataset
        Loaded, the file closed; dtypes as written.
    """
    with xr.open_dataset(
        path, engine="h5netcdf", driver_kwds=HDF5_WITHOUT_LOCKING
    ) as dataset:
        return dataset.load()
