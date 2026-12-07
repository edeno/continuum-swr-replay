"""Every committed figure record has the one schema and names no absolute path.

Each publication figure saves ``<figure>.provenance.json`` beside itself,
made by ``figure_utilities.figure_record`` (``docs/figure-pipeline.md``). A
committed record holds no path of the machine that drew it: an input is
named relative to the repository or, after ``$CSR_PROCESSED_DATA_DIR``, to the
data root (``runs.io.rel``), and so is a path in a stale input's reason.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from continuum_swr_replay.visualization.figure_utilities import RECORD_KEYS

REPO = Path(__file__).resolve().parents[2]
RECORDS = sorted((REPO / "paper" / "figures").glob("*/*.provenance.json"))


def _strings(value: object) -> Iterator[str]:
    """Every string in a JSON value, keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def test_every_figure_folder_has_its_record():
    folders = sorted(p for p in (REPO / "paper" / "figures").iterdir() if p.is_dir())
    assert [p.parent for p in RECORDS] == folders
    assert len(RECORDS) == 12


@pytest.mark.parametrize("path", RECORDS, ids=lambda p: p.parent.name)
def test_a_record_has_the_schema_s_keys(path):
    record = json.loads(path.read_text())
    keys = [key for key in record if key != "stale"]
    assert keys == list(RECORD_KEYS)
    assert record["figure"] == path.parent.name
    assert record["produced_by"].startswith("scripts/figures/")
    assert isinstance(record["draft"], bool)
    assert ("stale" in record) == record["draft"]
    for entry in record["inputs"]:
        assert "path" in entry
        assert {"sha256", "manifest_sha256"} & set(entry), entry


@pytest.mark.parametrize("path", RECORDS, ids=lambda p: p.parent.name)
def test_a_record_names_no_absolute_path(path):
    record = json.loads(path.read_text())
    for text in _strings(record):
        assert not text.startswith("/"), text
        for root in ("/cumulus/", "/home/", "/stelmo/", "/tmp/", "/Users/"):
            assert root not in text, text
