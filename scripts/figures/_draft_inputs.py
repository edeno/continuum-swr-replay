"""The event inputs of a figure, and of a marked draft render (a figure
script's ``--draft``).

The per-epoch event inputs (``event_speed/``, ``content_mass_along_arms/``)
were made before the canonical tables' rebuild and hold 242 epochs, while the
epoch register analyzes 238; a figure that reads them refuses them. With
``--draft`` (the lead, 2026-12-05: the renders are committed as marked drafts
until the rebuild) the script reads the register's analyzed epochs only: the
events of those epochs (:func:`figure_events`) and those epochs' files
(``epoch_register.analyzed_epoch_files`` with ``draft``), and the figure
carries the mark ``publication_style.draw_draft_mark`` draws with
:func:`draft_record`'s note, which its provenance records. A stored input
that is stale (the events summary's checks, ``reported.inputs.output_staleness``)
is refused without ``--draft`` and recorded with it (:func:`refuse_stale`).
What a figure records of each input it read is :func:`stored_input`'s.
Nothing is written.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_visit_context,
)
from continuum_swr_replay.analysis.event_definition.swr_source import (
    event_epoch_ids,
    event_table_epochs,
)
from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_ids
from continuum_swr_replay.paths import processed_data_dir
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.visualization.publication_style import draft_note

DRAFT_HELP = (
    "Render a marked draft from the event inputs made before the table "
    "rebuild, read over the epoch register's analyzed epochs only; without "
    "it the script refuses inputs that do not hold the register's epochs."
)
"""The ``--draft`` option's help, the same in every script that has it."""


def events_in_epochs(events: pd.DataFrame, epoch_ids: Sequence[str]) -> pd.DataFrame:
    """The events of ``events`` in the epochs ``epoch_ids``."""
    return events[event_epoch_ids(events).isin(set(epoch_ids)).to_numpy()]


def figure_events(table: pd.DataFrame, source: str, draft: bool) -> pd.DataFrame:
    """The events a figure draws: those of the event table ``table`` that start
    inside a well visit (``cohort_selection.select_visit_context``).

    Without ``draft`` the table must hold the analyzed epochs
    (``swr_source.event_table_epochs``; ``source`` names it); with it, the
    events of the analyzed epochs are kept.
    """
    if draft:
        return events_in_epochs(select_visit_context(table), analyzed_epoch_ids())
    event_table_epochs(table, source)
    return select_visit_context(table)


def refuse_stale(reasons: Sequence[str | None], draft: bool) -> list[str]:
    """The reasons a figure's stored inputs are stale
    (``reported.inputs.output_staleness``, the events summary's checks):
    refused without ``draft``; with it, returned for the draft's record.

    Raises
    ------
    ValueError
        If a reason is not None and ``draft`` is not set.
    """
    stale = [reason for reason in reasons if reason is not None]
    if stale and not draft:
        raise ValueError("; ".join(stale) + " (or render a marked draft: --draft)")
    return stale


def draft_record(epoch_ids: Sequence[str], stale: Sequence[str] = ()) -> dict:
    """What a draft render records beside it: the mark's sentence
    (``publication_style.draft_note``), the epochs read and why its stored
    inputs are stale (:func:`refuse_stale`; empty when none is)."""
    return {
        "draft": draft_note(len(epoch_ids)),
        "epochs_read": sorted(epoch_ids),
        "stale": list(stale),
    }


def stored_input(path: Path) -> dict:
    """What a figure records of an input it read: its path under the data
    root (``paths.processed_data_dir``; its name when it is elsewhere) and the
    sha256 of the file, or of the folder's ``manifest.json`` (None when it has
    none)."""
    path = Path(path)
    root = processed_data_dir()
    shown = str(path.relative_to(root)) if path.is_relative_to(root) else path.name
    if path.is_file():
        return {"path": shown, "sha256": sha256_file(path)}
    manifest = path / "manifest.json"
    return {
        "path": shown,
        "manifest_sha256": sha256_file(manifest) if manifest.is_file() else None,
    }
