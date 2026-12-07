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
which its record holds (``figure_utilities.figure_record``, from
:meth:`DraftReading.details`). A stored input
that is stale (the events summary's checks, ``cohort_selection.output_staleness``)
is refused without ``--draft`` and recorded with it (:meth:`DraftReading.stale`;
:func:`refuse_stale_panel` refuses it as a panel, Supplementary Figure S2's
readers). A per-epoch table is read over the analyzed epochs with
:func:`analyzed_rows`.
What a figure records of each input it read is
``figure_utilities.input_record``'s, and why a panel is not drawn is
:func:`panel_refusal`'s sentence.
Nothing is written.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    output_staleness,
)
from continuum_swr_replay.analysis.event_definition.swr_source import (
    event_epoch_ids,
    event_table_epochs,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    analyzed_epoch_files,
    analyzed_epoch_ids,
)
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

    def finish(self, fig: Figure) -> None:
        """For a draft, draw its mark under everything ``fig`` draws
        (``publication_style.draw_draft_mark``): call it last. The record
        (``figure_utilities.figure_record``) takes the draft, its
        :attr:`stale_reasons` and its :meth:`details` from this reading."""
        if self.draft:
            draw_draft_mark(fig, draft_note(len(analyzed_epoch_ids())))

    def details(self) -> dict:
        """What a draft's record holds of the draft in its ``details``: the
        mark's sentence (``"draft_note"``) and the epochs read
        (``"epochs_read"``)."""
        epoch_ids = analyzed_epoch_ids()
        return {"draft_note": draft_note(len(epoch_ids)), "epochs_read": epoch_ids}


def panel_refusal(figure: str, letter: str, cause: str, rerun: str) -> str:
    """Why a figure's panel is not drawn: ``"<figure>: panel <letter> is not
    drawn: <cause>. Rerun <rerun>."``"""
    return f"{figure}: panel {letter} is not drawn: {cause}. Rerun {rerun}."


def analyzed_rows(table: pd.DataFrame, reading: DraftReading) -> pd.DataFrame:
    """The rows of a per-epoch table (``epoch_id``) the figure reads: with the
    draft reading, those of the analyzed epochs; in full, every row."""
    if not reading.draft:
        return table
    return table[table["epoch_id"].isin(analyzed_epoch_ids())]


def refuse_stale_panel(
    reading: DraftReading,
    folder: Path,
    figure: str,
    letter: str,
    rerun: str,
    *,
    event_table: Path | None = None,
    epoch_ids: Iterable[str] | None = None,
) -> None:
    """Refuse an output the events summary marks pending
    (``cohort_selection.output_staleness``): not made from the current event
    table (when ``event_table`` is given), not over the analyses' subset, or,
    for a time-masked output (``epoch_ids`` given), not from the current well
    visits; the refusal names the figure ``figure`` and its panel's letter
    ``letter`` (:func:`panel_refusal`). A draft keeps the reason for its
    record instead (``DraftReading.stale``)."""
    reason = output_staleness(
        folder,
        event_table_sha256=None if event_table is None else sha256_file(event_table),
        event_table=event_table,
        epoch_ids=epoch_ids,
    )
    if reason is None:
        return
    if not reading.draft:
        raise ValueError(panel_refusal(figure, letter, reason, rerun))
    reading.stale(reason)
