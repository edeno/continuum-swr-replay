"""The reading of a figure's stored inputs, in full or as a marked draft (a
figure script's ``--draft``).

The per-epoch event inputs (``event_speed/``, ``content_mass_along_arms/``)
were made before the canonical tables' rebuild and hold 242 epochs, while the
epoch register analyzes 238; a figure that reads them refuses them. With
``--draft`` (the lead, 2026-12-05: the renders are committed as marked drafts
until the rebuild) the script reads the register's analyzed epochs only: the
events of those epochs (:meth:`DraftReading.rows`) and those epochs' files
(:meth:`DraftReading.files`), and the figure carries the mark
``publication_style.draw_draft_mark`` draws with ``publication_style.draft_note``,
which its provenance records (:meth:`DraftReading.finish`). A stored input
that is stale (the events summary's checks, ``cohort_selection.output_staleness``)
is refused without ``--draft`` and recorded with it (:meth:`DraftReading.stale`).
What a figure records of each input it read is :func:`stored_input`'s, and
why a panel is not drawn is :func:`panel_refusal`'s sentence.
Nothing is written.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from continuum_swr_replay.analysis.event_definition.swr_source import (
    event_epoch_ids,
    event_table_epochs,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    analyzed_epoch_files,
    analyzed_epoch_ids,
)
from continuum_swr_replay.paths import processed_data_dir
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.visualization.publication_style import (
    draft_note,
    draw_draft_mark,
)

DRAFT_HELP = (
    "Render a marked draft from the event inputs made before the table "
    "rebuild, read over the epoch register's analyzed epochs only; without "
    "it the script refuses inputs that do not hold the register's epochs."
)
"""The ``--draft`` option's help, the same in every script that has it."""


def events_in_epochs(events: pd.DataFrame, epoch_ids: Sequence[str]) -> pd.DataFrame:
    """The events of ``events`` in the epochs ``epoch_ids``."""
    return events[event_epoch_ids(events).isin(set(epoch_ids)).to_numpy()]


class DraftReading:
    """A figure's reading of its stored inputs: in full, or with ``draft``
    (``--draft``) the epoch register's analyzed epochs' part of each, and the
    reasons its stored inputs are stale, for the draft's mark and record.

    Parameters
    ----------
    draft : bool, optional
        The draft reading.
    """

    def __init__(self, draft: bool = False) -> None:
        self.draft = draft
        self.stale_reasons: list[str] = []

    def rows(self, table: pd.DataFrame) -> pd.DataFrame:
        """The rows of the event table ``table`` a figure reads: with the draft
        reading, those of the analyzed epochs; in full, every row."""
        return events_in_epochs(table, analyzed_epoch_ids()) if self.draft else table

    def events(self, table: pd.DataFrame, source: str) -> pd.DataFrame:
        """:meth:`rows`, the table checked first in full: it must hold the
        analyzed epochs (``swr_source.event_table_epochs``; ``source`` names
        it). A figure that checks the table's epochs later itself (Figure 2)
        takes :meth:`rows`."""
        if not self.draft:
            event_table_epochs(table, source)
        return self.rows(table)

    def files(self, folder: Path, pattern: str = "*.parquet") -> list[Path]:
        """The analyzed epochs' files of a per-epoch output
        (``epoch_register.analyzed_epoch_files``; with the draft reading, the
        files of other epochs left out instead of refused)."""
        return analyzed_epoch_files(folder, pattern, draft=self.draft)

    def stale(self, *reasons: str | None) -> None:
        """Why the figure's stored inputs are stale
        (``cohort_selection.output_staleness``, the events summary's checks; a
        None is no reason): refused without the draft reading, kept for the
        draft's record with it.

        Raises
        ------
        ValueError
            If a reason is not None and the reading is not a draft.
        """
        stale = [reason for reason in reasons if reason is not None]
        if stale and not self.draft:
            raise ValueError("; ".join(stale) + " (or render a marked draft: --draft)")
        self.stale_reasons += stale

    def finish(self, fig: Figure, record: dict) -> None:
        """For a draft, draw its mark under everything ``fig`` draws
        (``publication_style.draw_draft_mark``, last) and add to ``record``
        the mark's sentence (``"draft"``), the epochs read (``"epochs_read"``)
        and why its stored inputs are stale (``"stale"``, empty when none is)."""
        if not self.draft:
            return
        epoch_ids = analyzed_epoch_ids()
        draw_draft_mark(fig, draft_note(len(epoch_ids)))
        record |= {
            "draft": draft_note(len(epoch_ids)),
            "epochs_read": epoch_ids,
            "stale": self.stale_reasons,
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


def panel_refusal(figure: str, letter: str, cause: str, rerun: str) -> str:
    """Why a figure's panel is not drawn: ``"<figure>: panel <letter> is not
    drawn: <cause>. Rerun <rerun>."``"""
    return f"{figure}: panel {letter} is not drawn: {cause}. Rerun {rerun}."
