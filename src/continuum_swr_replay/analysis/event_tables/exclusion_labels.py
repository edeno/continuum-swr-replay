"""The analysis-exclusion labels of the event, event x arm, event x patch and stop
tables (``event_definition.analysis_exclusions``).

Each row carries, in ``analysis_exclusions`` (:data:`LABEL_COLUMN`), the reasons
whose widened intervals its window touches: an event's ``[event_start_s,
event_end_s]``, a stop's ``[stop_start, stop_end]``; an event's arm and patch
rows carry their event's label. No row is dropped: the selection
(``cohort_selection.select_analyzed_events``) leaves out the active reasons.

With no run pinned (``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN`` None) the
builders write no label column, so a table built then is the table built
without this module; with a run pinned they write it, and the contract
(:func:`require_exclusion_labels`) requires it.
"""

from __future__ import annotations

import pandas as pd

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.event_definition import analysis_exclusions
from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    LABEL_COLUMN,
)
from continuum_swr_replay.analysis.event_definition.swr_source import event_epoch_ids

__all__ = [
    "LABEL_COLUMN",
    "attach_exclusion_labels",
    "exclusion_label_columns",
    "require_exclusion_labels",
]


def exclusion_label_columns() -> tuple[str, ...]:
    """The label column a table built now carries: :data:`LABEL_COLUMN` while a
    run is pinned, none otherwise. Read when called."""
    return () if pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN is None else (LABEL_COLUMN,)


def attach_exclusion_labels(
    table: pd.DataFrame, start_column: str, end_column: str
) -> pd.DataFrame:
    """`table` with each row's label for its window, while a run is pinned.

    Parameters
    ----------
    table : pd.DataFrame
        Rows of one or more epochs, with ``animal``, ``session_date``,
        ``epoch`` and the window's columns (s).
    start_column, end_column : str

    Returns
    -------
    pd.DataFrame
        With no run pinned, `table` itself; otherwise a copy with
        :data:`LABEL_COLUMN` (``analysis_exclusions.with_exclusion_labels``).

    Raises
    ------
    AnalysisOnlyRunError
        If the pinned run cannot serve an epoch of the table.
    """
    if not exclusion_label_columns():
        return table
    if table.empty:
        return table.assign(**{LABEL_COLUMN: pd.Series(dtype=object)})
    epochs = event_epoch_ids(table)
    exclusions = {
        epoch_id: analysis_exclusions.epoch_exclusions(epoch_id)
        for epoch_id in pd.unique(epochs)
    }
    return analysis_exclusions.with_exclusion_labels(
        table, start_column, end_column, exclusions, epochs
    )


def require_exclusion_labels(frame: pd.DataFrame, table_name: str) -> None:
    """The table's labels, checked (``analysis_exclusions.require_labels_when_pinned``):
    required while a run is pinned, and every label one the rule writes."""
    analysis_exclusions.require_labels_when_pinned(frame, table_name)
