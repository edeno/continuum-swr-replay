"""What a runner of the visit rate series needs beside the models: a fit on
disk, and the rows of the kind model from the two kinds' cohort rows.

A fit (``fit.VisitRateFit``: the model, the kind, the settings, each
unit's design and record, and at a day the animal fit whose penalties it
holds) is stored whole by the store every series shares
(``replay_models.series_io``), so that every reading of
``visit_rate_statistics`` runs on a stored fit without a new fit
(:func:`save_fit`, :func:`load_fit`). Its header names the fit's family
(``fit.RATE_FAMILY``, ``event_kind_model.KIND_FAMILY``) and the digest
of its definition (:func:`family_digest`; :func:`rate_fit_family`). The family
is read back as the module's own object, since readers test it by identity,
and only when the code's definition of that family has the digest the header
recorded.

The kind model's rows from the two kinds' cohort rows already made
(``event_kind_model.kind_cohort_from``) are read from here too, by the runner.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from continuum_swr_replay.runs.stored_objects import stored_address

from .. import series_io as store
from ..series_io import FitFamily
from . import event_kind_model as ekm
from . import fit as rate_fit
from .event_kind_model import kind_cohort_from

__all__ = [
    "family_digest",
    "kind_cohort_from",
    "load_fit",
    "rate_fit_family",
    "save_fit",
]


def _qualified(value: object) -> str | None:
    """The address of a class or function as the stored files know it
    (``runs.stored_objects.stored_address``): a fit's header digest was
    written with the addresses of the run's commit, so a move entered in
    ``stored_objects.MOVED`` leaves the digest unchanged."""
    if value is None:
        return None
    module, name = stored_address(
        getattr(value, "__module__", ""), getattr(value, "__qualname__", "")
    )
    return f"{module}.{name}"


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
    """A family of the rate series as the store's header names it: its name,
    :func:`family_digest`, ``VisitRateFit``."""
    return FitFamily(family.name, family_digest(family), rate_fit.VisitRateFit)


def save_fit(fit: rate_fit.VisitRateFit, path: Path) -> Path:
    """Store a fit whole, and its records as JSON lines beside it
    (``series_io.save_fit`` with the fit's own family, ``fit.family``).

    Returns
    -------
    Path
        The records' file, ``<path stem>.records.jsonl``.
    """
    return store.save_fit(fit, path, rate_fit_family(fit.family))


def load_fit(path: Path) -> rate_fit.VisitRateFit:
    """A fit stored by :func:`save_fit`, of a family of the rate series, read
    back as the module's own family object (``series_io.load_fit``).

    Raises
    ------
    ValueError
        If the file is not a stored fit of ``series_io.FIT_FORMAT``, its
        family is unknown or defined otherwise than in the code now
        (:func:`family_digest`), or a class it names has moved or is gone.
    """
    header = store.fit_header(path)
    known = _FAMILIES.get(header.get("family"))
    if known is None:
        raise ValueError(f"{path}: a fit of an unknown family {header.get('family')!r}")
    return _with_module_family(store.load_fit(path, rate_fit_family(known)))


#: The families of the series, by name: a fit read back takes these objects.
_FAMILIES = {family.name: family for family in (rate_fit.RATE_FAMILY, ekm.KIND_FAMILY)}


def _with_module_family(fit: rate_fit.VisitRateFit) -> rate_fit.VisitRateFit:
    """The fit (and its animal fit) with the module's family object of the
    same name in place of the copy the pickle made."""
    if fit.family.name not in _FAMILIES:
        raise ValueError(f"a fit of an unknown family: {fit.family.name!r}")
    animal_fit = None if fit.animal_fit is None else _with_module_family(fit.animal_fit)
    return fit._replace(family=_FAMILIES[fit.family.name], animal_fit=animal_fit)
