"""The one loader of the model series' stored objects, and the table of the
classes that moved since they were stored.

The rate, content and mPFC series store their cohorts and fits as pickles
under ``Processed-Data/replay_content/models_{rate,content,mpfc}_series/<run>/``.
A pickle does not hold a class: it holds the class's address (its module and
its name) and the object's data, and loading imports that module and asks it
for that name. So a class whose instances are stored cannot change module
unless the loader is told where it went. Every reader of a series' stored
object reads it with :func:`load`, which looks each stored address up in two
tables before it imports it:

- :data:`MOVED`, one class (or function): ``(old module, old name) -> (new
  module, new name)``;
- :data:`MOVED_MODULES`, a module that moved whole (every name in it):
  ``old module -> new module``.

A class entry is looked up first, then a module entry. An entry is added in
the same commit that moves a class (``tests/runs/test_stored_addresses.py``
fails on a stored address that no longer resolves). Both tables are deleted
at the next refit of the series, whose files will name the classes where they
are then.

:func:`package_addresses` lists the addresses of this package that a pickle
file names, without loading it (``scripts/checks/list_stored_classes.py``).
"""

from __future__ import annotations

import pickle
import pickletools
from pathlib import Path
from typing import BinaryIO

__all__ = [
    "MOVED",
    "MOVED_MODULES",
    "PACKAGE",
    "StoredClassError",
    "load",
    "package_addresses",
    "resolve",
    "stored_address",
]

#: The package whose stored addresses the tables move.
PACKAGE = "continuum_swr_replay"

#: A class (or function) moved since it was stored: ``(old module, old name)``
#: -> ``(new module, new name)``.
MOVED: dict[tuple[str, str], tuple[str, str]] = {
    # the rate series' visit_rate split into models, fit and readings
    # (2026-12-06); axis_counts is named by the rate family's digest
    **{
        ("continuum_swr_replay.analysis.replay_models.rate.visit_rate", name): (
            f"continuum_swr_replay.analysis.replay_models.rate.{module}",
            name,
        )
        for name, module in (
            ("SeriesModel", "models"),
            ("SeriesFamily", "fit"),
            ("VisitRateFit", "fit"),
            ("axis_counts", "fit"),
        )
    },
    # stored when it was defined in visit_rate; its home is the shared cohort step
    (
        "continuum_swr_replay.analysis.replay_models.rate.visit_rate",
        "CohortRows",
    ): ("continuum_swr_replay.analysis.replay_models.visit_cohort", "CohortRows"),
    # content_series split into models, design and fit (2026-12-06)
    (
        "continuum_swr_replay.analysis.replay_models.content.content_series",
        "ContentModel",
    ): ("continuum_swr_replay.analysis.replay_models.content.models", "ContentModel"),
    (
        "continuum_swr_replay.analysis.replay_models.content.content_series",
        "ContentSeriesFit",
    ): ("continuum_swr_replay.analysis.replay_models.content.fit", "ContentSeriesFit"),
    # the shared fitter's terms split into the term specifications (terms) and
    # the design they build (design) (2026-12-06)
    **{
        ("continuum_swr_replay.analysis.regression.terms", name): (
            "continuum_swr_replay.analysis.regression.design",
            name,
        )
        for name in ("Design", "DesignTerm", "Standardization", "_Built")
    },
    # the mPFC series' mpfc_series.py split into models, design, fit and
    # readings (2026-12-06)
    ("continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series", "MpfcModel"): (
        "continuum_swr_replay.analysis.replay_models.mpfc.models",
        "MpfcModel",
    ),
    ("continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series", "DayDesign"): (
        "continuum_swr_replay.analysis.replay_models.mpfc.design",
        "DayDesign",
    ),
    ("continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series", "DaySearch"): (
        "continuum_swr_replay.analysis.replay_models.mpfc.fit",
        "DaySearch",
    ),
    ("continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series", "DayFit"): (
        "continuum_swr_replay.analysis.replay_models.mpfc.fit",
        "DayFit",
    ),
}

#: A module moved whole since it was stored: ``old module`` -> ``new module``,
#: every name kept.
MOVED_MODULES: dict[str, str] = {
    # the mPFC series' modules take the role names (2026-12-06)
    "continuum_swr_replay.analysis.replay_models.mpfc.mpfc_rows": "continuum_swr_replay.analysis.replay_models.mpfc.rows",
    "continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series_family": "continuum_swr_replay.analysis.replay_models.mpfc.family",
    "continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series_stages": "continuum_swr_replay.analysis.replay_models.mpfc.stages",
    "continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series_comparison": "continuum_swr_replay.analysis.replay_models.mpfc.comparison",
    "continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series_checks": "continuum_swr_replay.analysis.replay_models.mpfc.checks",
    "continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series_simulation": "continuum_swr_replay.analysis.replay_models.mpfc.simulation",
    "continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series_io": "continuum_swr_replay.analysis.replay_models.mpfc.io",
    "continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series_statistics": (
        "continuum_swr_replay.analysis.replay_models.mpfc.summaries"
    ),
    "continuum_swr_replay.analysis.replay_models.mpfc.synthetic_days": "continuum_swr_replay.analysis.replay_models.mpfc.validation.synthetic_days",
}


class StoredClassError(ImportError):
    """A stored address names a class that is not where the tables say."""


def resolve(module: str, name: str) -> tuple[str, str]:
    """Where a stored address is now: its :data:`MOVED` entry, else its
    module's :data:`MOVED_MODULES` entry with the same name, else itself."""
    if (module, name) in MOVED:
        return MOVED[(module, name)]
    if module in MOVED_MODULES:
        return MOVED_MODULES[module], name
    return module, name


def stored_address(module: str, name: str) -> tuple[str, str]:
    """The address the stored files know an object by: the inverse of
    :data:`MOVED`. An object entered there as moved is known by its old
    address (a chain of moves followed to the oldest); any other by its own.

    A digest stored with a run (``rate.io.family_digest``) names objects by
    the addresses of the run's commit; it is computed from these addresses so
    that a move entered in :data:`MOVED` does not change it.

    Raises
    ------
    ValueError
        If two old addresses of :data:`MOVED` map to one new address (the
        inverse would be ambiguous).
    """
    inverse: dict[tuple[str, str], tuple[str, str]] = {}
    for old, new in MOVED.items():
        if new in inverse:
            raise ValueError(
                f"MOVED maps {inverse[new][0]}.{inverse[new][1]} and "
                f"{old[0]}.{old[1]} to one address, {new[0]}.{new[1]}: the "
                "address a stored file knows it by is ambiguous"
            )
        inverse[new] = old
    address = (module, name)
    seen = {address}
    while address in inverse:
        address = inverse[address]
        if address in seen:
            raise ValueError(f"MOVED holds a cycle through {address[0]}.{address[1]}")
        seen.add(address)
    return address


class _Unpickler(pickle.Unpickler):
    """``pickle.Unpickler`` that finds each class at :func:`resolve`'s
    address."""

    def __init__(self, file: BinaryIO, source: str) -> None:
        super().__init__(file)
        self._source = source

    def find_class(self, module: str, name: str):
        new_module, new_name = resolve(module, name)
        try:
            return super().find_class(new_module, new_name)
        except (ImportError, AttributeError) as error:
            moved = (
                ""
                if (new_module, new_name) == (module, name)
                else f" (looked up at {new_module}.{new_name})"
            )
            raise StoredClassError(
                f"{self._source}: the stored address {module}.{name}{moved} does "
                f"not resolve ({error}); if the class moved, add an entry to "
                "MOVED (or MOVED_MODULES) in continuum_swr_replay.runs.stored_objects"
            ) from error


def load(file: str | Path | BinaryIO):
    """One stored object, as ``pickle.load`` reads it, each class found at
    :func:`resolve`'s address.

    Reads the pandas objects that ``pandas.to_pickle`` wrote as
    ``pandas.read_pickle`` does: pandas reads with ``pickle.load`` and uses
    its own compatibility unpickler only for files of older pandas versions,
    which the series do not store.

    Parameters
    ----------
    file : str, Path or binary file
        A path (its one pickle is read), or an open binary file (its next
        pickle is read: a stored fit is a header, then the fit).

    Raises
    ------
    StoredClassError
        If a stored address does not resolve; the message names the file and
        the address.
    """
    if hasattr(file, "read"):
        return _Unpickler(file, str(getattr(file, "name", file))).load()
    with open(file, "rb") as handle:
        return _Unpickler(handle, str(file)).load()


_STRING_OPS = frozenset(
    {
        "SHORT_BINUNICODE",
        "BINUNICODE",
        "BINUNICODE8",
        "UNICODE",
        "SHORT_BINSTRING",
        "BINSTRING",
        "STRING",
    }
)
_GET_OPS = frozenset({"GET", "BINGET", "LONG_BINGET"})
_PUT_OPS = frozenset({"PUT", "BINPUT", "LONG_BINPUT"})


def _addresses(handle: BinaryIO) -> set[tuple[str, str]]:
    """Every ``(module, name)`` the next pickle of ``handle`` names, read
    from its opcodes (nothing is imported or built). A ``STACK_GLOBAL`` takes
    the two strings pushed just before it, each written out or fetched from
    the memo."""
    found: set[tuple[str, str]] = set()
    memo: dict[int, str | None] = {}
    last: tuple[str | None, str | None] = (None, None)
    for opcode, arg, position in pickletools.genops(handle):
        name = opcode.name
        if name == "MEMOIZE":
            memo[len(memo)] = last[1]
            continue
        if name in _PUT_OPS:
            memo[arg] = last[1]
            continue
        if name == "FRAME":
            continue
        value = None
        if name in _STRING_OPS:
            value = arg
        elif name in _GET_OPS:
            value = memo[arg]
        elif name in ("GLOBAL", "INST"):
            found.add(tuple(arg.split(" ", 1)))
        elif name == "STACK_GLOBAL":
            if not all(isinstance(text, str) for text in last):
                raise ValueError(
                    f"a STACK_GLOBAL at byte {position} not after two strings"
                )
            found.add(last)
        last = (last[1], value)
    return found


def package_addresses(path: str | Path) -> set[tuple[str, str]]:
    """Every ``(module, name)`` of :data:`PACKAGE` that the pickles of a file
    name (a file may hold several pickles one after another), read without
    loading it."""
    found: set[tuple[str, str]] = set()
    size = Path(path).stat().st_size
    with open(path, "rb") as handle:
        while handle.tell() < size:
            found |= _addresses(handle)
    return {
        (module, name)
        for module, name in found
        if module == PACKAGE or module.startswith(PACKAGE + ".")
    }
