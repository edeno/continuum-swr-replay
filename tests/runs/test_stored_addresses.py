"""Every class address the pinned series runs' pickles name resolves today.

``data/stored_addresses.json`` is the list of the (module, name) addresses of
this package that the pickles of the three pinned runs name (``paths``'s
``RATE_SERIES_RUN``, ``CONTENT_SERIES_RUN`` and ``MPFC_SERIES_RUN``; the file
records which). It is written by the scanner,
``scripts/checks/list_stored_classes.py --output
tests/runs/data/stored_addresses.json``, and is regenerated when a pinned run
changes. Each address must resolve through the loader's lookup
(``runs.stored_objects.resolve``): its module imports and holds the name. So a
commit that moves or renames a stored class without an entry in
``runs.stored_objects.MOVED`` (or ``MOVED_MODULES``) fails here, without the
data.
"""

from __future__ import annotations

import functools
import importlib
import json
from pathlib import Path

import pytest

from continuum_swr_replay.runs import stored_objects

ADDRESSES = json.loads(
    (Path(__file__).parent / "data" / "stored_addresses.json").read_text()
)["addresses"]


def test_the_list_is_not_empty():
    assert len(ADDRESSES) > 0


@pytest.mark.parametrize(
    ("module", "name"), ADDRESSES, ids=[f"{m}.{n}" for m, n in ADDRESSES]
)
def test_a_stored_address_resolves(module, name):
    new_module, new_name = stored_objects.resolve(module, name)
    found = functools.reduce(
        getattr, new_name.split("."), importlib.import_module(new_module)
    )
    assert found is not None
