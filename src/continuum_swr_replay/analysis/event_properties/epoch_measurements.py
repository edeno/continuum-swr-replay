"""The readers of the per-epoch measurements checked against the decodes: the
brain-state reference, the counts by signal, and the windows around event
starts and No-Spike starts (``scripts/event_properties/measure_trigger_windows.py``,
``measure_gamma_trigger_windows.py``).

A measurement is read only when it was made over the time inside the well
visits, from the current session cache's visits and from the decodes the event
features run records for every analyzed epoch (:func:`checked_reference`); a
figure's ``--draft`` reads its analyzed epochs' rows only. The events summary
and the figures read them here.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    time_mask_staleness,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    analyzed_epoch_ids,
    require_analyzed_epochs,
)
from continuum_swr_replay.paths import event_features_root
from continuum_swr_replay.runs.io import read_manifest
from continuum_swr_replay.runs.staleness import read_output_manifest


def checked_reference(
    reference: pd.DataFrame,
    folder: Path,
    name: str,
    *,
    one_each: bool = True,
    draft: bool = False,
) -> pd.DataFrame:
    """A per-epoch measurement (the brain-state reference, the counts by signal
    of Figure 2i and its supplement), if it was made over the time inside the well visits, from the
    current session cache's visits and from the decodes the event features run
    records for every analyzed epoch.

    Parameters
    ----------
    reference : pd.DataFrame
        The measurement, with each row's ``epoch_id`` and ``decode_sha256``.
    folder : Path
        Its folder, whose ``manifest.json`` records the subset it is over and
        the session-cache entries it read the visits from.
    name : str
        What it is, for the error.
    one_each : bool, optional
        It holds one row of each epoch (a reference); a counts table holds
        many (False).
    draft : bool, optional
        The draft reading: the rows of epochs outside the cohort are left out
        instead of refused (a figure's ``--draft``).

    Returns
    -------
    pd.DataFrame
        ``reference``, with the draft reading its analyzed epochs' rows only.

    Raises
    ------
    ValueError
        If it was not made over the analyses' subset or from the current
        session cache (``visit_intervals.time_mask_staleness``), it does not hold
        each analyzed epoch and no other (one row of each, with ``one_each``;
        ``epoch_register.require_analyzed_epochs``), or its decode hash
        differs.
    """
    what = f"the {name} ({folder})"
    # how the output was made: over every epoch it holds
    note = time_mask_staleness(
        read_output_manifest(folder), reference["epoch_id"], what
    )
    if note is not None:
        raise ValueError(note)
    analyzed = analyzed_epoch_ids()
    if draft:
        reference = reference[reference["epoch_id"].isin(analyzed)]
    require_analyzed_epochs(reference["epoch_id"], what, one_each=one_each)
    manifest = read_manifest(event_features_root() / pinned_runs.EVENT_FEATURES_RUN)
    expected = {
        epoch_id: manifest["epochs"][epoch_id]["decode"]["sha256"]
        for epoch_id in analyzed
    }
    recorded = dict(zip(reference["epoch_id"], reference["decode_sha256"], strict=True))
    if recorded != expected:
        differ = sorted(
            epoch_id
            for epoch_id in expected.keys() | recorded.keys()
            if expected.get(epoch_id) != recorded.get(epoch_id)
        )
        raise ValueError(
            f"the {name} was not made from the decodes of event "
            f"features run {pinned_runs.EVENT_FEATURES_RUN}: {len(differ)} epochs differ, "
            f"e.g. {differ[:3]}"
        )
    return reference


def read_checked(
    folder: Path,
    name: str,
    file: str = "counts.parquet",
    *,
    one_each: bool = False,
    draft: bool = False,
) -> pd.DataFrame:
    """A per-epoch measurement's table (``file`` in ``folder``), refused as
    :func:`checked_reference` refuses it (``name`` says what it is): a counts
    table of many rows per epoch, or with ``one_each`` a reference of one; with
    ``draft``, its analyzed epochs' rows only."""
    return checked_reference(
        pd.read_parquet(folder / file), folder, name, one_each=one_each, draft=draft
    )


def read_trigger_windows(
    folder: Path, *, draft: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The stored windows around event starts and No-Spike starts
    (``scripts/event_properties/measure_trigger_windows.py``), and one row per
    epoch of its record.

    Parameters
    ----------
    folder : Path
        The run's folder, with ``windows.parquet`` and ``manifest.json``.
    draft : bool, optional
        The draft reading (a figure's ``--draft``): the analyzed epochs'
        windows and rows only, an epoch outside the cohort left out instead of
        refused.

    Returns
    -------
    windows : pd.DataFrame
        One row per window and signal
        (``triggered_analysis.epoch_trigger_windows``), with ``epoch_id``,
        ``animal``, ``session_date`` and ``epoch``.
    epochs : pd.DataFrame
        One row per epoch: ``epoch_id``, ``animal``, ``decode_sha256``,
        ``no_spike_level``, and ``n_swr``, ``n_non_swr`` and ``n_events``, the
        frame's events by SWR overlap.

    Raises
    ------
    ValueError
        As :func:`checked_reference` refuses a per-epoch measurement: not made
        over the analyses' subset from the current well visits, an analyzed
        epoch missing or (unless ``draft``) extra, or another decode than the
        event features run's.
    """
    windows = pd.read_parquet(folder / "windows.parquet")
    records = read_output_manifest(folder)["epochs"]
    epochs = (
        windows.groupby("epoch_id", sort=False)[["animal", "decode_sha256"]]
        .first()
        .reset_index()
    )
    epochs = epochs.assign(
        no_spike_level=[records[e]["no_spike_level"] for e in epochs["epoch_id"]],
        n_swr=[records[e]["n_events"]["swr"] for e in epochs["epoch_id"]],
        n_non_swr=[records[e]["n_events"]["non_swr"] for e in epochs["epoch_id"]],
        n_events=[records[e]["n_events"]["total"] for e in epochs["epoch_id"]],
    )
    epochs = checked_reference(epochs, folder, "trigger windows", draft=draft)
    if draft:
        windows = windows[windows["epoch_id"].isin(epochs["epoch_id"])]
    return windows, epochs


def read_gamma_trigger_windows(folder: Path, *, draft: bool = False) -> pd.DataFrame:
    """The stored gamma windows around event starts
    (``scripts/event_properties/measure_gamma_trigger_windows.py``): one row
    per window and band (``triggered_analysis.event_start_windows``), with
    ``epoch_id``, ``animal``, ``session_date`` and ``epoch``; with ``draft``,
    the analyzed epochs' windows only.

    Raises
    ------
    ValueError
        As :func:`checked_reference` refuses a per-epoch measurement: not made
        over the analyses' subset from the current well visits, an analyzed
        epoch missing or (unless ``draft``) extra, or another decode than the
        event features run's.
    """
    windows = pd.read_parquet(folder / "windows.parquet")
    epochs = windows.groupby("epoch_id", sort=False)["decode_sha256"].first()
    kept = checked_reference(
        epochs.reset_index(), folder, "gamma trigger windows", draft=draft
    )
    if not draft:
        return windows
    return windows[windows["epoch_id"].isin(kept["epoch_id"])]
