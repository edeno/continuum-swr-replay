"""The event inputs of a marked draft render (a figure script's ``--draft``).

The per-epoch event inputs (``event_speed/``, ``content_mass_along_arms/``)
were made before the canonical tables' rebuild and hold 242 epochs, while the
epoch register analyzes 238; a figure that reads them refuses them. With
``--draft`` (the lead, 2026-12-05: the renders are committed as marked drafts
until the rebuild) the script reads the register's analyzed epochs only: the
events of those epochs (:func:`events_in_epochs`) and those epochs' files
(:func:`epoch_files`), and the figure carries the mark
``publication_style.draw_draft_mark`` draws with :func:`draft_record`'s note,
which its provenance records. Nothing is written.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from continuum_swr_replay.decoding.identifiers import (
    format_epoch_identifier,
    nwb_file_name,
)
from continuum_swr_replay.visualization.publication_style import draft_note

DRAFT_HELP = (
    "Render a marked draft from the event inputs made before the table "
    "rebuild, read over the epoch register's analyzed epochs only; without "
    "it the script refuses inputs that do not hold the register's epochs."
)
"""The ``--draft`` option's help, the same in every script that has it."""


def event_epoch_ids(events: pd.DataFrame) -> pd.Series:
    """Each event's epoch identifier (``chimi20200212_02_r1_HPC``), from its
    ``animal``, ``session_date`` and ``epoch``."""
    return pd.Series(
        [
            format_epoch_identifier(nwb_file_name(animal, date), epoch, "HPC")
            for animal, date, epoch in zip(
                events["animal"], events["session_date"], events["epoch"], strict=True
            )
        ],
        index=events.index,
    )


def events_in_epochs(events: pd.DataFrame, epoch_ids: Sequence[str]) -> pd.DataFrame:
    """The events of ``events`` in the epochs ``epoch_ids``."""
    return events[event_epoch_ids(events).isin(set(epoch_ids)).to_numpy()]


@contextmanager
def epoch_files(folder: Path, epoch_ids: Sequence[str]) -> Iterator[Path]:
    """A temporary folder holding a link to each of ``folder``'s files of the
    epochs ``epoch_ids`` (``<epoch id>.parquet``) and to nothing else, for a
    reader that reads every file of a folder.

    Raises
    ------
    FileNotFoundError
        If an epoch of ``epoch_ids`` has no file in ``folder``.
    """
    missing = [e for e in epoch_ids if not (folder / f"{e}.parquet").is_file()]
    if missing:
        raise FileNotFoundError(f"{folder} has no file for the epochs {missing}")
    with tempfile.TemporaryDirectory(prefix="draft_inputs_") as temporary:
        linked = Path(temporary)
        for epoch_id in epoch_ids:
            (linked / f"{epoch_id}.parquet").symlink_to(
                (folder / f"{epoch_id}.parquet").resolve()
            )
        yield linked


def draft_record(epoch_ids: Sequence[str], cohort: int) -> dict:
    """What a draft render records beside it: the mark's sentence
    (``publication_style.draft_note``) and the epochs read."""
    return {
        "draft": draft_note(len(epoch_ids), cohort),
        "epochs_read": sorted(epoch_ids),
    }
