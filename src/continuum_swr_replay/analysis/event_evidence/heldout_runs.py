"""The checks of the stored held-out runs, and the readers of the held-out
tetrode run and the held-out event run.

A held-out run (the held-out tetrode run, the restriction runs) records its
fold design in its settings; the values and figures describe folds of whole
trials, so a run of another design is refused (:func:`require_trial_folds`).
The held-out tetrode run is read only through :func:`read_tetrode_holdout`,
which refuses a run off trial folds and a table without every column the
runner writes (``tetrode_holdout.RUN_COLUMNS``).

The restriction run is the fold fit on folds of whole trials
(:func:`require_fold_fit`) and is made from the current decodes and SWR source
(:func:`restriction_inputs_note`). The held-out event run, detected from its
decode, is read with the reasons a value read from it is pending
(:func:`read_heldout_restriction`, :class:`HeldoutRestriction`), and a figure
refuses it for the first of them (:func:`read_figure_restriction`,
:func:`heldout_restriction_refusal`). The events summary and the figures read
both runs here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pandas as pd

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.event_definition import swr_source
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_events_in,
)
from continuum_swr_replay.analysis.event_evidence.epoch_folds import TRIAL_DESIGN
from continuum_swr_replay.analysis.event_evidence.restriction_contrasts import FIT
from continuum_swr_replay.analysis.event_evidence.tetrode_holdout import (
    require_run_columns,
)
from continuum_swr_replay.paths import (
    HELDOUT_EVENTS_NAME,
    HELDOUT_TIME_SUMS_NAME,
    TETRODE_HOLDOUT_NAME,
    EventsInputs,
    event_features_root,
)
from continuum_swr_replay.runs.io import (
    ok_epochs,
    read_complete_run,
    read_manifest,
    rel,
    sha256_file,
)
from continuum_swr_replay.runs.staleness import (
    event_table_staleness,
    read_output_manifest,
    run_staleness,
)
from continuum_swr_replay.session_cache import session_cache_staleness


def require_trial_folds(manifest: dict, what: str, rerun: str) -> None:
    """Refuse a held-out run whose folds are not whole trials.

    A held-out run records its fold design in its settings (``fold_design``).
    A run of an older design (contiguous blocks of time, or no design recorded)
    cannot give values that describe folds of whole trials.

    Raises
    ------
    ValueError
        If ``manifest``'s settings do not record ``"fold_design": "trials"``;
        the message ends with ``rerun``, what to run instead.
    """
    design = manifest.get("settings", {}).get("fold_design")
    if design != TRIAL_DESIGN:
        raise ValueError(
            f"{what} is not held out in folds of whole trials (its settings "
            f"record fold_design {design!r}, not {TRIAL_DESIGN!r}). {rerun}"
        )


def require_tetrode_holdout_folds(manifest: dict, what: str) -> None:
    """Refuse a held-out tetrode run whose folds are not whole trials
    (:func:`require_trial_folds`).

    Raises
    ------
    ValueError
        If ``manifest``'s settings do not record ``"fold_design": "trials"``.
    """
    require_trial_folds(
        manifest,
        what,
        "Put the held-out tetrode run on folds of whole trials "
        "(scripts/event_evidence/score_tetrode_holdout.py) in this folder, then "
        "rerun scripts/event_evidence/sum_nonlocal_restriction_windows.py on it.",
    )


def read_tetrode_holdout(
    folder: Path,
    epoch_ids: Iterable[str],
    selected: object,
    what: str,
    *,
    draft: bool = False,
) -> pd.DataFrame:
    """The held-out tetrode run's per-event table over the selected events: the
    run refused when its folds are not whole trials
    (:func:`require_tetrode_holdout_folds`), read over ``epoch_ids``
    (``read_complete_run``; with ``draft``, its other epochs left out) and
    selected by ``cohort_selection.select_events_in`` with ``selected``;
    refused without every column of the run
    (``tetrode_holdout.require_run_columns``). ``what`` names the folder in the
    messages."""
    require_tetrode_holdout_folds(read_output_manifest(folder), what)
    # the draft's reading of the run (the call without it is the summary's)
    read_run = partial(read_complete_run, draft=True) if draft else read_complete_run
    table = select_events_in(
        read_run(folder, TETRODE_HOLDOUT_NAME, epoch_ids), selected
    )
    require_run_columns(table, what)
    return table


def require_fold_fit(manifest: dict, what: str) -> None:
    """Refuse a restriction run that is not the fold fit on folds of whole trials.

    The values describe scores under a decoder fit on the other folds, five
    folds of whole trials balanced by destination well; the fold-fit run's
    settings record ``"fit": "folds"`` and ``"fold_design": "trials"``. A run of
    the earlier design, which held out only the encodings and ran the models
    with the transitions fit on the whole epoch, records no ``fit``; a run of
    another fold design is refused by :func:`require_trial_folds`. Neither can
    give these values.

    Raises
    ------
    ValueError
        If ``manifest``'s settings do not record ``"fit": "folds"`` and
        ``"fold_design": "trials"``.
    """
    fit = manifest.get("settings", {}).get("fit")
    rerun = (
        "Put the fold-fit run (scripts/event_evidence/score_nonlocal_restriction.py) "
        "in this folder, then rerun scripts/event_evidence/measure_bin_facts.py, "
        "scripts/event_evidence/detect_heldout_events.py and "
        "scripts/event_evidence/sum_nonlocal_restriction_windows.py on it."
    )
    if fit != FIT:
        raise ValueError(
            f"{what} is not the fold fit (its settings record fit {fit!r}, not "
            f"{FIT!r}): it is the earlier design, which held out only the "
            f"encodings. {rerun}"
        )
    require_trial_folds(manifest, what, rerun)


@dataclass(frozen=True)
class HeldoutRestriction:
    """The held-out event run's inputs to the restriction values and Figure 2k
    (:func:`read_heldout_restriction`), and why a value read from them is
    pending (each None when it is not)."""

    events: pd.DataFrame
    """The events detected from the held-out decode that start inside a well
    visit (``starts_in_well_visit``)."""
    time_sums: pd.DataFrame
    """The time sums of every epoch (``restriction_totals.restriction_time_sums``)."""
    bin_s: pd.Series
    """Each epoch's decode time step (s), indexed by ``epoch_id``, as the run read
    it from the decode frame's time (checked there against the per-bin table's)."""
    restriction_run: str | None
    """The run was not made from the current restriction run."""
    bin_facts_run: str | None
    """The run was not made from the current per-bin facts run."""
    session_cache: str | None
    """The per-bin facts, which give the time sums, the events' start and the
    windows' bins their well-visit flag, were not made from the current
    session cache."""
    event_table: str | None
    """The run was not made from the current event table."""


def restriction_inputs_note(
    restriction_dir: Path,
    epochs: Iterable[str],
    label: str | None = None,
    features_manifest: dict | None = None,
) -> str | None:
    """Why the restriction run in ``restriction_dir`` was not made from the
    current decode frames and SWR source, or None: :func:`restriction_input_staleness`
    with the decode frames the event features run records for each epoch
    (``features_manifest``, read from the canonical run when None). ``label``
    names the run in the note (by default ``the restriction run (<folder>)``).
    The figures that draw the restriction run refuse it then
    (:func:`heldout_restriction_refusal`)."""
    if features_manifest is None:
        features_manifest = read_manifest(
            event_features_root() / pinned_runs.EVENT_FEATURES_RUN
        )
    return restriction_input_staleness(
        read_output_manifest(restriction_dir),
        {
            epoch_id: record.get("decode", {}).get("sha256")
            for epoch_id, record in features_manifest["epochs"].items()
        },
        epochs,
        f"the restriction run ({restriction_dir})" if label is None else label,
    )


def restriction_input_staleness(
    manifest: dict,
    decode_sha256: Mapping[str, str],
    epoch_ids: Iterable[str],
    what: str,
) -> str | None:
    """Why the restriction run was not made from the current decode frames and
    SWR source, or None.

    The run's settings record the SWR source by name (``swr_source``, which
    names the SWR inventory run and the artifact run) and each epoch's record
    the SHA-256 of the decode frame it read (``epoch_inputs.data_over_time``).
    The current source is ``swr_source.swr_source_name()``. The current decode
    frames are the ones the event features run records (``decode_sha256``),
    which the figures also take as the decodes (``epoch_measurements.checked_reference``); no decode frame is hashed here, so a decode remade
    without a new event features run is not seen.

    Parameters
    ----------
    manifest : dict
        The restriction run's manifest.
    decode_sha256 : Mapping of str to str
        Each epoch's decode frame's SHA-256, as the event features run records it.
    epoch_ids : iterable of str
        The epochs read; one the run has no record of, or the features run no
        digest of, counts as another decode.
    what : str
        The restriction run, for the note.
    """
    notes = []
    recorded = manifest.get("settings", {}).get("swr_source")
    current = swr_source.swr_source_name()
    if recorded != current:
        notes.append(
            f"its settings record the SWR source {recorded!r}, not the current "
            f"{current!r}"
        )
    records = manifest.get("epochs", {})

    def recorded_decode(epoch_id: str) -> str | None:
        inputs = records.get(epoch_id, {}).get("epoch_inputs", {})
        return inputs.get("data_over_time", {}).get("sha256")

    differ = sorted(
        epoch_id
        for epoch_id in epoch_ids
        if recorded_decode(epoch_id) is None
        or recorded_decode(epoch_id) != decode_sha256.get(epoch_id)
    )
    if differ:
        notes.append(
            f"{len(differ)} of its epochs record another decode frame than the "
            f"one event features run {pinned_runs.EVENT_FEATURES_RUN} records (e.g. "
            f"{differ[:3]})"
        )
    if not notes:
        return None
    return (
        f"{what} was not made from the current decodes and SWR source "
        f"({'; '.join(notes)}); rerun scripts/event_evidence/"
        "score_nonlocal_restriction.py and the runs made from it before citing"
    )


HELDOUT_EVENTS_RERUN = "scripts/event_evidence/detect_heldout_events.py"


HELDOUT_RESTRICTION_RERUN = {
    "restriction_inputs": "scripts/event_evidence/score_nonlocal_restriction.py "
    "and the runs made from it",
    "restriction_run": HELDOUT_EVENTS_RERUN,
    "bin_facts_run": HELDOUT_EVENTS_RERUN,
    "session_cache": "scripts/event_evidence/measure_bin_facts.py, then "
    + HELDOUT_EVENTS_RERUN,
}
"""The runners to make again when a figure refuses the held-out event run, by
what is not current (:func:`heldout_restriction_refusal`)."""


def heldout_restriction_refusal(
    heldout: HeldoutRestriction, restriction_inputs: str | None
) -> tuple[str, str] | None:
    """Why a figure drawing the held-out event run refuses it, or None.

    Parameters
    ----------
    heldout : HeldoutRestriction
        The run's inputs and reasons (:func:`read_heldout_restriction`); its
        event-table reason is the summary's alone.
    restriction_inputs : str or None
        Why the restriction run was not made from the current decodes and SWR
        source (:func:`restriction_inputs_note`).

    Returns
    -------
    tuple of (str, str) or None
        The first reason that is not None, without its closing advice to rerun
        before citing, and the runners to make again
        (:data:`HELDOUT_RESTRICTION_RERUN`).
    """
    for name, reason in (
        ("restriction_inputs", restriction_inputs),
        ("restriction_run", heldout.restriction_run),
        ("bin_facts_run", heldout.bin_facts_run),
        ("session_cache", heldout.session_cache),
    ):
        if reason is not None:
            return reason.split("; rerun ")[0], HELDOUT_RESTRICTION_RERUN[name]
    return None


def read_heldout_restriction(
    heldout_dir: Path,
    restriction_dir: Path,
    bin_facts_dir: Path,
    epoch_ids: Iterable[str],
    event_table_sha256: str,
    *,
    draft: bool = False,
) -> HeldoutRestriction:
    """The held-out event run's events, time sums and time steps, with the
    reasons a value read from them is pending.

    Parameters
    ----------
    heldout_dir, restriction_dir, bin_facts_dir : Path
        The held-out event run, the restriction run and the per-bin facts run.
    epoch_ids : iterable of str
        The epochs read (every analyzed epoch with an event).
    event_table_sha256 : str
        The current event table's SHA-256.
    draft : bool, optional
        The draft reading (a figure's ``--draft``): the run's epochs outside
        ``epoch_ids`` are left out instead of refused (``read_complete_run``).

    Raises
    ------
    ValueError
        If the restriction run is not the fold fit on folds of whole trials
        (:func:`require_fold_fit`).
    """
    require_fold_fit(read_output_manifest(restriction_dir), rel(restriction_dir))
    epoch_ids = list(epoch_ids)
    manifest = read_output_manifest(heldout_dir)
    # the draft's reading of the run (the call without it is the summary's)
    read_run = partial(read_complete_run, draft=True) if draft else read_complete_run
    events = read_run(heldout_dir, HELDOUT_EVENTS_NAME, epoch_ids)
    facts_manifest = read_output_manifest(bin_facts_dir)
    return HeldoutRestriction(
        events=events[events["starts_in_well_visit"].astype(bool)],
        time_sums=read_run(heldout_dir, HELDOUT_TIME_SUMS_NAME, epoch_ids),
        bin_s=pd.Series(
            {
                epoch_id: record["bin_s"]
                for epoch_id, record in manifest["epochs"].items()
            }
        ),
        restriction_run=run_staleness(
            manifest, heldout_dir, "nonlocal_restriction", restriction_dir
        ),
        bin_facts_run=run_staleness(manifest, heldout_dir, "bin_facts", bin_facts_dir),
        session_cache=session_cache_staleness(
            facts_manifest, ok_epochs(facts_manifest), rel(bin_facts_dir)
        ),
        event_table=event_table_staleness(
            manifest, event_table_sha256, rel(heldout_dir)
        ),
    )


def read_figure_restriction(
    inputs: EventsInputs, epoch_ids: Iterable[str], *, draft: bool = False
) -> tuple[HeldoutRestriction, tuple[str, str] | None]:
    """The held-out event run as a figure reads it, with why the figure
    refuses it (:func:`heldout_restriction_refusal`), or None.

    Parameters
    ----------
    inputs : EventsInputs
    epoch_ids : iterable of str
        The epochs read (every analyzed epoch with an event).
    draft : bool, optional
        The draft reading (a figure's ``--draft``,
        :func:`read_heldout_restriction`).
    """
    epoch_ids = list(epoch_ids)
    read = (
        partial(read_heldout_restriction, draft=True)
        if draft
        else read_heldout_restriction
    )
    heldout = read(
        inputs.nonlocal_restriction_heldout_events,
        inputs.nonlocal_restriction,
        inputs.bin_facts,
        epoch_ids,
        sha256_file(inputs.event_table),
    )
    return heldout, heldout_restriction_refusal(
        heldout, restriction_inputs_note(inputs.nonlocal_restriction, epoch_ids)
    )
