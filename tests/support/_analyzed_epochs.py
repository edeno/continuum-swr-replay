"""A register that analyzes a test's epochs, wherever the code reads it, and
the register's keys of a test's epochs.

``epoch_register.analyzed_epoch_ids`` is imported by name into the modules that
read the cohort; :func:`analyze` points every one of them at the test's epochs.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable

import pytest

from continuum_swr_replay.data_loaders import epoch_register
from continuum_swr_replay.decoding.identifiers import parse_epoch_identifier


def analyze(monkeypatch: pytest.MonkeyPatch, epoch_ids: Iterable[str]) -> None:
    """Make the register analyze ``epoch_ids`` (sorted), in every module that
    holds ``analyzed_epoch_ids``."""
    epoch_ids = sorted(epoch_ids)
    original = epoch_register.analyzed_epoch_ids
    for module in list(sys.modules.values()):
        if vars(module).get("analyzed_epoch_ids") is original:
            monkeypatch.setattr(module, "analyzed_epoch_ids", lambda: list(epoch_ids))


def analyzed_keys(*epoch_ids: str) -> list[tuple[str, str]]:
    """The register's (nwb_file_name, epoch) keys of these canonical epochs."""
    return [
        (key.nwb_file_name, key.epoch_name)
        for key in map(parse_epoch_identifier, epoch_ids)
    ]
