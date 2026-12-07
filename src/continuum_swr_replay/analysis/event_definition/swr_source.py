"""The paper's one SWR source: the direct ripple_detection 2.0 Kay inventory.

The project lead decided on 2026-10-05 that every SWR label of the paper
(``is_swr``, ``SWR_event``, ``is_swr_stop`` and every SWR-aligned analysis)
comes from the Kay inventory that the SWR runner
(``scripts/detection/run_swr_detection.py``) writes, not from Spyglass's stored ``RippleTimesV1``. The
2.0 rule is the published Kay et al. (2016) definition: at least 15 ms
continuously above z = 2. Design note: ``docs/design/2026-10-09-swr-source.md``.

This module reads the inventory. The read point that holds a decode frame to
the one analyzed-time rule is ``analyzed_time``, which imports this module,
never the reverse.

What this module fixes
----------------------
- **Which inventory**: ``pinned_runs.SWR_INVENTORY_RUN``, the run folder, under
  ``paths.swr_inventory_root()``, and :data:`SWR_DETECTOR`, the detector. They
  are the only place either is written; rerunning the SWR runner is a change of
  ``pinned_runs.SWR_INVENTORY_RUN`` and nothing else.
- **Which artifacts**: ``pinned_runs.ARTIFACT_INTERVALS_RUN`` under
  ``paths.artifact_intervals_root()``, the artifact detector's run
  (``scripts/detection/run_artifact_detection.py``). It is set (the pinned
  run of 2026-10-10); None would mean no artifact is masked. Every function here resolves an
  epoch's artifact intervals itself (:func:`artifact_intervals`), so no caller
  passes them and every caller gets the same ones: the one artifact mask, the
  detector's cores padded by ``artifact_masks.PADDING_S``. The SWR runner, MUA
  detection, the decoders and the ripple-power covariate
  (:func:`ripple_power_inputs`) use the mask itself; every analysis consumer
  uses *excluded time*, the mask widened by ``eligibility.ARTIFACT_REACH_S``
  (``analyzed_time.excluded_intervals``).
- **Which analysis-only intervals**: ``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``
  under ``paths.analysis_only_intervals_root()`` (:func:`analysis_only_intervals`;
  ``event_definition.analysis_only_intervals``), unset until a run is made.
  They join excluded time and nothing else: the inventory, the artifact mask,
  :func:`ripple_power_inputs` and a decoder's own frame
  (``epoch_source(..., analysis_only=False)``) never read them.
- **The source's name** (:func:`swr_source_name`): the detector, the inventory
  run and the artifact run, ``kay@<inventory run>+artifacts@<artifact run>``
  (the pinned runs' name is in ``pinned_runs.SWR_INVENTORY_RUN``). Every table built
  from these labels is stamped with it, and with the analysis-only run when
  one is pinned (:func:`analyzed_source_name`,
  ``analyzed_time.stamp_swr_source``), and a reader that combines a table's SWR
  columns with this source's live labels refuses a table stamped with another
  name (``analyzed_time.require_swr_source``).
- **Which epochs it serves**: one whose manifest status is ``ok``, or
  ``partial`` with the Kay inventory written. Anything else raises
  :class:`SwrSourceError`. The event and observed files are checked against
  the sha256 the manifest recorded for them.
- **Which events count** (:func:`swr_events`): the project's one
  analyzed-time rule (``eligibility``): the whole-event immobility rule
  (every speed sample in the closed interval finite and strictly below 4 cm/s,
  ``immobility``), the rule of the non-local and MUA cohorts, on the
  head speed of the decode grid, and no time shared with excluded time. Every
  dropped event keeps its row and a ``DropReason``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.event_definition.analysis_only_intervals import (
    AnalysisOnlyRunError,
    epoch_analysis_only_intervals,
)
from continuum_swr_replay.analysis.event_definition.artifact_intervals import (
    ArtifactRunError,
    epoch_artifact_intervals,
)
from continuum_swr_replay.analysis.event_definition.eligibility import (
    event_drop_reasons,
    excluded_time,
)
from continuum_swr_replay.data_loaders.epoch_register import require_analyzed_epochs
from continuum_swr_replay.decoding.identifiers import (
    format_epoch_identifier,
    nwb_file_name,
)
from continuum_swr_replay.intervals import subtract_intervals
from continuum_swr_replay.parameters import DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC
from continuum_swr_replay.paths import (
    analysis_only_intervals_root,
    artifact_intervals_root,
    swr_inventory_root,
)
from continuum_swr_replay.runs.io import read_manifest, recorded_output
from continuum_swr_replay.tables.io import (
    SWR_SOURCE_ATTR,
    SWR_SOURCE_TABLES,
    read_attrs,
    release_files,
)

__all__ = [
    "SWR_DETECTOR",
    "SWR_LABEL_COLUMN",
    "EpochSource",
    "SwrSourceError",
    "analysis_only_intervals",
    "analysis_only_intervals_dir",
    "analyzed_source_name",
    "artifact_intervals",
    "artifact_intervals_dir",
    "classify",
    "epoch_source",
    "inventory_manifest",
    "read_observed",
    "read_swr_inventory",
    "require_one_swr_source",
    "ripple_power_inputs",
    "swr_epoch_id",
    "swr_epoch_id_of_session",
    "swr_events",
    "swr_inventory_dir",
    "swr_inventory_paths",
    "swr_inventory_record",
    "swr_source_files",
    "swr_source_name",
]


SWR_DETECTOR = "kay"
"""The detector whose inventory is the paper's SWRs: ripple_detection 2.0's
``Kay_ripple_detector``, at least 15 ms continuously above z = 2 (Kay et al.
2016), with the runner's pinned ``DETECTOR_SETTINGS["kay"]``."""


SWR_LABEL_COLUMN = "SWR_event"
"""The per-bin SWR label column of an analysis frame (and of the decode's own
``data_over_time``, where it holds the stored ripples' labels)."""


OBSERVED_SCOPE = "stored_band"
"""The ``swr_observed`` scope of the band Kay reads."""


USABLE_STATUSES = ("ok", "partial")
"""Manifest statuses this source serves, given a Kay inventory."""


class SwrSourceError(ValueError):
    """The SWR source cannot serve an epoch (it is not in the inventory, its
    run did not produce a Kay inventory, a file does not match the manifest,
    or its artifact intervals are missing), or a table was built from another
    SWR source."""


_LEGACY_ROOTS = {
    "SWR_INVENTORY_ROOT": swr_inventory_root,
    "ARTIFACT_INTERVALS_DIR": artifact_intervals_root,
}
"""The roots this module once bound at import, by the ``paths`` function now
behind each. Kept for notebooks and research scripts: resolved at each read
(``from ... import`` binds the value at that import). Library code and the
supported scripts call ``paths``; ``tests/test_paths.py`` keeps them out."""


def __getattr__(name: str) -> Path:
    if name in _LEGACY_ROOTS:
        return _LEGACY_ROOTS[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def swr_inventory_dir() -> Path:
    """The run folder of ``pinned_runs.SWR_INVENTORY_RUN`` under
    ``paths.swr_inventory_root()``, both read when called."""
    return swr_inventory_root() / pinned_runs.SWR_INVENTORY_RUN


def artifact_intervals_dir() -> Path | None:
    """The artifact run folder, or None while ``pinned_runs.ARTIFACT_INTERVALS_RUN``
    is unset.

    The folder is ``pinned_runs.ARTIFACT_INTERVALS_RUN`` under
    ``paths.artifact_intervals_root()``, both read when called, so a patch on
    ``pinned_runs.ARTIFACT_INTERVALS_RUN`` reaches every reader."""
    if pinned_runs.ARTIFACT_INTERVALS_RUN is None:
        return None
    return artifact_intervals_root() / pinned_runs.ARTIFACT_INTERVALS_RUN


def analysis_only_intervals_dir() -> Path | None:
    """The run folder of analysis-only intervals, or None while
    ``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN`` is unset; read when called."""
    if pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN is None:
        return None
    return analysis_only_intervals_root() / pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN


def swr_source_name() -> str:
    """The source as one string, the stamp of every table built from it.

    ``<detector>@<inventory run id>+artifacts@<artifact run id or none>``; the
    pinned runs give the name in ``pinned_runs.SWR_INVENTORY_RUN``. Read when called.
    """
    artifacts = pinned_runs.ARTIFACT_INTERVALS_RUN or "none"
    return f"{SWR_DETECTOR}@{pinned_runs.SWR_INVENTORY_RUN}+artifacts@{artifacts}"


def analyzed_source_name() -> str:
    """The stamp of every table built from this source's analysis read:
    :func:`swr_source_name`, then ``+analysis_only@<run id>`` when
    ``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN`` is set. With no run pinned it is
    :func:`swr_source_name`. Read when called."""
    run = pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN
    name = swr_source_name()
    return name if run is None else f"{name}+analysis_only@{run}"


def require_one_swr_source(roots: Mapping[str, Path]) -> str:
    """Every SWR-bearing candidate table carries the configured SWR source's stamp.

    Every parquet release table under `roots` (``tables.io.release_files``) whose
    covariate-schema table is one of
    ``tables.io.SWR_SOURCE_TABLES`` must be stamped ``analyzed_source_name()``:
    a release mixing SWR sources, or built from an earlier one, is refused.

    Returns
    -------
    str
        The source the release records.

    Raises
    ------
    ValueError
        If a table is unstamped or carries another source's stamp.
    """
    expected = analyzed_source_name()
    wrong = {
        str(path): attrs.get(SWR_SOURCE_ATTR)
        for root in roots.values()
        for path in release_files(root, "*.parquet")
        if (attrs := read_attrs(path)).get("covariate_schema_table")
        in SWR_SOURCE_TABLES
        and attrs.get(SWR_SOURCE_ATTR) != expected
    }
    if wrong:
        raise ValueError(
            f"{len(wrong)} candidate table(s) were not built from the configured "
            f"SWR source {expected!r}: {dict(list(wrong.items())[:10])}"
        )
    return expected


def swr_epoch_id(nwb_file_name: str, epoch_name: str) -> str:
    """The inventory's epoch id, such as ``chimi20200225_02_r1_HPC``.

    SWRs are detected on CA1's LFP, so the id is the HPC one whatever area an
    analysis decodes.
    """
    return format_epoch_identifier(nwb_file_name, epoch_name, "HPC")


def swr_inventory_paths(
    epoch_id: str, run_dir: Path, detectors: Iterable[str]
) -> dict[str, Path]:
    """The SWR runner's inventory files for one epoch, in a run folder.

    The one spelling of them: the runner writes these files
    (``run_swr_detection.output_paths``), and this module and the inventory
    comparison read them.

    Parameters
    ----------
    epoch_id : str
        Such as ``"chimi20200225_02_r1_HPC"``.
    run_dir : Path
        The run folder.
    detectors : iterable of str
        The detectors whose event files to name, in order.

    Returns
    -------
    dict[str, Path]
        ``{detector: {epoch_id}_{detector}_events.parquet}`` for each detector,
        then ``"swr_observed"``: ``{epoch_id}_swr_observed.parquet``; the keys
        are the manifest's output names.
    """
    files = {
        detector: run_dir / f"{epoch_id}_{detector}_events.parquet"
        for detector in detectors
    }
    files["swr_observed"] = run_dir / f"{epoch_id}_swr_observed.parquet"
    return files


def inventory_manifest() -> dict[str, Any]:
    """The SWR inventory run's manifest, checked to name its folder
    (``runs.io.read_manifest``).

    Raises
    ------
    SwrSourceError
        If the run folder has no readable manifest, or it names another run.
    """
    try:
        return read_manifest(swr_inventory_dir(), names_folder=True)
    except ValueError as error:
        raise SwrSourceError(f"SWR inventory: {error}") from error


def swr_epoch_id_of_session(animal: str, day: object, epoch: object) -> str:
    """:func:`swr_epoch_id` of a table's session key (animal, session date, epoch).

    ``swr_epoch_id_of_session("chimi", 20200225, "02_r1")`` is
    ``"chimi20200225_02_r1_HPC"``.
    """
    return swr_epoch_id(nwb_file_name(animal, day), str(epoch))


def event_epoch_ids(events: pd.DataFrame) -> pd.Series:
    """Each row's :func:`swr_epoch_id_of_session`, from its ``animal``,
    ``session_date`` and ``epoch``; indexed as ``events``."""
    keys = list(events[["animal", "session_date", "epoch"]].itertuples(index=False))
    ids = {key: swr_epoch_id_of_session(*key) for key in set(keys)}
    return pd.Series([ids[key] for key in keys], index=events.index, dtype=object)


def event_table_epochs(events: pd.DataFrame, source: str) -> list[str]:
    """The epochs of ``events``, sorted: the analyzed epochs, which every
    per-epoch run made from the event table holds.

    Parameters
    ----------
    events : pd.DataFrame
        An event table's rows (``animal``, ``session_date``, ``epoch``).
    source : str
        The table, for the message.

    Raises
    ------
    ValueError
        If its epochs are not the analyzed ones: an analyzed epoch with no
        event, or an event of an epoch outside the cohort
        (``epoch_register.require_analyzed_epochs``).
    """
    epochs = event_epoch_ids(events)
    require_analyzed_epochs(epochs, source)
    return sorted(set(epochs))


def swr_source_files(epoch_id: str) -> dict[str, dict[str, str]]:
    """The epoch's Kay events and observed stretches, checked against the manifest.

    Parameters
    ----------
    epoch_id : str
        Such as ``"chimi20200225_02_r1_HPC"``.

    Returns
    -------
    dict
        ``{"events": {"path", "sha256"}, "observed": {"path", "sha256"}}``.

    Raises
    ------
    SwrSourceError
        If the run folder's manifest names another run, does not hold the
        epoch, holds it with a status other than ``ok`` or ``partial``, or
        without a Kay inventory; or if a file is missing or its sha256 is not
        the one the manifest recorded.
    """
    return _checked_inventory(epoch_id)[0]


def swr_inventory_record(epoch_id: str) -> dict[str, Any]:
    """The epoch's manifest record, once :func:`swr_source_files`' checks pass.

    Raises
    ------
    SwrSourceError
        As :func:`swr_source_files`.
    """
    return _checked_inventory(epoch_id)[1]


def _checked_inventory(
    epoch_id: str,
) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    """:func:`swr_source_files`' files and the record they were checked against,
    from one read of the manifest."""
    directory = swr_inventory_dir()
    record = inventory_manifest().get("epochs", {}).get(epoch_id)
    if record is None:
        raise SwrSourceError(
            f"{epoch_id} is not in the SWR inventory {directory}; run the SWR "
            "runner for it"
        )
    status = record.get("status")
    if status not in USABLE_STATUSES:
        why = record.get("error") or record.get("reason") or "no reason recorded"
        raise SwrSourceError(
            f"{epoch_id} is {status!r} in the SWR inventory {directory.name} "
            f"({str(why)[:200]}); it has no SWRs until the SWR runner reruns it"
        )
    if record.get("detectors", {}).get(SWR_DETECTOR) != "ok":
        raise SwrSourceError(
            f"{epoch_id} is {status!r} in the SWR inventory {directory.name} "
            f"without a {SWR_DETECTOR} inventory: "
            f"{record.get('detectors', {}).get(SWR_DETECTOR)!r}"
        )
    inventory = swr_inventory_paths(epoch_id, directory, (SWR_DETECTOR,))
    files = {}
    for name, key in (("events", SWR_DETECTOR), ("observed", "swr_observed")):
        path = inventory[key]
        try:
            sha = recorded_output(path, record, key)
        except ValueError as error:
            raise SwrSourceError(f"{epoch_id}: {error}") from error
        files[name] = {"path": str(path), "sha256": sha}
    return files, record


def ripple_power_inputs(epoch_id: str) -> dict[str, Any]:
    """What ``load_data`` needs to make the ripple-power covariate this source's.

    ``SWR_zscore`` in a decode's ``data_over_time`` (``ripple_power_z`` in the
    analyses) is then the consensus the Kay detector thresholded for this
    inventory: over the tetrodes rule R-T kept, z-scored with the artifact mask
    left out and no value inside it (``data_loaders.lfp.with_ripple_power``).
    An inventory made before rule R-T read every band tetrode.

    Parameters
    ----------
    epoch_id : str

    Returns
    -------
    dict
        ``band_electrode_ids`` (the band the runner read, in column order),
        ``kept_electrode_ids`` (the tetrodes it detected on), the band's
        nominal ``sampling_frequency`` (Hz), the ``position_span_s`` it cut the
        band to and normalized over, and ``artifact_intervals``
        (:func:`artifact_intervals`; the covariate is an input, so it reads the
        mask itself, not excluded time).

    Raises
    ------
    SwrSourceError
        As :func:`swr_source_files` and :func:`artifact_intervals`.
    """
    # the epoch is served, and its files unchanged
    record = swr_inventory_record(epoch_id)
    kept = [int(electrode) for electrode in record["electrode_ids"]]
    selection = record.get("tetrode_selection")
    band = (
        kept
        if selection is None
        else [int(electrode) for electrode in selection["electrode_ids"]]
    )
    return {
        "band_electrode_ids": band,
        "kept_electrode_ids": kept,
        "sampling_frequency": float(record["sampling"]["nominal"]),
        "position_span_s": tuple(float(t) for t in record["position_span_s"]),
        "artifact_intervals": artifact_intervals(epoch_id),
    }


def _read_events(epoch_id: str, path: str) -> pd.DataFrame:
    events = pd.read_parquet(path)
    numbers = events.index.to_numpy()
    if events.index.name != "event_number" or not np.array_equal(
        numbers, np.arange(1, len(events) + 1)
    ):
        raise SwrSourceError(
            f"{epoch_id}: Kay events are not indexed by event_number 1..n"
        )
    starts = events["start_time"].to_numpy(dtype=float)
    ends = events["end_time"].to_numpy(dtype=float)
    if not (np.isfinite(starts).all() and np.isfinite(ends).all()):
        raise SwrSourceError(f"{epoch_id}: a Kay event bound is not finite")
    if (ends < starts).any() or (np.diff(starts) <= 0).any():
        raise SwrSourceError(
            f"{epoch_id}: Kay events are not ordered intervals in time order"
        )
    events = events.reset_index().rename(columns={"event_number": SWR_LABEL_COLUMN})
    events.attrs = {}
    return events


def read_observed(path: str) -> NDArray[np.float64]:
    observed = pd.read_parquet(path)
    band = observed.loc[observed["scope"] == OBSERVED_SCOPE, ["start_s", "end_s"]]
    stretches: NDArray[np.float64] = band.to_numpy(dtype=np.float64).reshape(-1, 2)
    return stretches


def artifact_intervals(epoch_id: str) -> pd.DataFrame:
    """The epoch's artifact mask, from the one configured run.

    The run's cores for the epoch, padded by ``artifact_masks.PADDING_S`` (S
    by 1 s, a step with an LFP signature by 0.3 s and a spike-only line by
    0.1 s, on each side), merged and clipped to the epoch's span. Every
    function here uses it, and so do the SWR runner, MUA detection and the HPC
    decoders.

    Parameters
    ----------
    epoch_id : str

    Returns
    -------
    pd.DataFrame
        Columns ``start_time`` and ``end_time`` (seconds), closed, disjoint and
        in time order; no rows while ``pinned_runs.ARTIFACT_INTERVALS_RUN`` is unset.

    Raises
    ------
    SwrSourceError
        If an artifact run is configured but its manifest does not serve the
        epoch (not run, failed, another run's folder), its file is missing or
        changed since the run, or the cores are malformed.
    """
    try:
        return epoch_artifact_intervals(artifact_intervals_dir(), epoch_id)
    except ArtifactRunError as error:
        raise SwrSourceError(str(error)) from error


def analysis_only_intervals(epoch_id: str) -> pd.DataFrame:
    """The epoch's analysis-only intervals, from the pinned run.

    Returns
    -------
    pd.DataFrame
        ``start_time``, ``end_time`` (seconds, closed, not widened) and
        ``reason``; no rows while ``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN`` is
        unset.

    Raises
    ------
    SwrSourceError
        If a run is pinned but cannot serve the epoch.
    """
    try:
        return epoch_analysis_only_intervals(analysis_only_intervals_dir(), epoch_id)
    except AnalysisOnlyRunError as error:
        raise SwrSourceError(str(error)) from error


@dataclass(frozen=True)
class EpochSource:
    """What the source holds for one epoch, read with one manifest check."""

    events: pd.DataFrame
    observed: NDArray[np.float64]
    """The stored band's stretches less excluded time."""
    artifacts: pd.DataFrame
    analysis_only: pd.DataFrame
    """The analysis-only intervals (``start_time``, ``end_time``, ``reason``);
    no rows for a decoder's own frame or while none is pinned."""


def epoch_source(epoch_id: str, *, analysis_only: bool = True) -> EpochSource:
    """The epoch's events, observed stretches, artifact mask and analysis-only
    intervals.

    Parameters
    ----------
    epoch_id : str
    analysis_only : bool
        True (every analysis read): the pinned analysis-only intervals join
        excluded time. False (a decoder saving its own frame): only the
        artifact mask makes excluded time, so the decode never reads them.
    """
    files = swr_source_files(epoch_id)
    artifacts = artifact_intervals(epoch_id)
    analysis_intervals = (
        analysis_only_intervals(epoch_id)
        if analysis_only
        else epoch_analysis_only_intervals(None, epoch_id)
    )
    return EpochSource(
        events=_read_events(epoch_id, files["events"]["path"]),
        observed=subtract_intervals(
            read_observed(files["observed"]["path"]),
            excluded_time(artifacts, analysis_intervals),
        ),
        artifacts=artifacts,
        analysis_only=analysis_intervals,
    )


def read_swr_inventory(epoch_id: str) -> pd.DataFrame:
    """The epoch's Kay events as the SWR runner wrote them.

    Returns
    -------
    pd.DataFrame
        One row per event in time order, with a fresh integer index: column
        ``SWR_event``, the inventory's ``event_number`` (1, 2, ...), then the
        inventory's own columns (``start_time``, ``end_time``, ``duration``,
        ``peak_time``, z-score and speed summaries, ...). Times in seconds.

    Raises
    ------
    SwrSourceError
        As :func:`swr_source_files`; or if the events are not numbered 1..n in
        time order, a bound is not finite, or an event ends before it starts.
    """
    files = swr_source_files(epoch_id)
    return _read_events(epoch_id, files["events"]["path"])


def classify(
    source: EpochSource,
    speed: pd.Series,
    speed_threshold: float,
) -> pd.DataFrame:
    """The inventory's events with ``drop_reason`` (excluded time, then speed)
    and ``speed_eligible`` (the speed rule alone)."""
    events = source.events.copy()
    no_mask = source.artifacts.iloc[0:0]
    for column, artifacts, analysis_only in (
        ("speed_reason", no_mask, None),
        ("drop_reason", source.artifacts, source.analysis_only),
    ):
        events[column] = event_drop_reasons(
            events[["start_time", "end_time"]],
            speed=speed.to_numpy(dtype=float),
            time=speed.index.to_numpy(dtype=float),
            artifacts=artifacts,
            speed_threshold=speed_threshold,
            analysis_only=analysis_only,
        )
    events["speed_eligible"] = events.pop("speed_reason").isna()
    return events


def swr_events(
    epoch_id: str,
    *,
    speed: pd.Series,
    speed_threshold: float = DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
) -> pd.DataFrame:
    """Every inventory event of the epoch, the dropped ones with their reason.

    The SWR cohort's own rule: excluded time and the whole-event immobility
    rule. The pass that drops an SWR overlapping an MUA event dropped for
    excluded time needs a decode frame's MUA labels: ``analyzed_time.artifact_event_drops``
    makes it.

    Parameters
    ----------
    epoch_id : str
        Such as ``"chimi20200225_02_r1_HPC"``.
    speed : pd.Series
        Head speed (cm/s) indexed by time (seconds): the decode grid's own
        ``head_speed``, the samples the whole-event rule is applied to, as for
        the non-local and MUA cohorts.
    speed_threshold : float
        cm/s; the canonical immobility threshold (strict ``<``).

    Returns
    -------
    pd.DataFrame
        :func:`read_swr_inventory`'s rows and columns plus ``speed_eligible``
        (the immobility rule alone) and ``drop_reason``: an ``eligibility.DropReason``
        value, or None for a kept event. An event in the epoch's mask is
        ``artifact``, one within the reach of it ``near_artifact``, one in an
        analysis-only interval that interval's reason.

    Raises
    ------
    SwrSourceError
        If the epoch cannot be served (:func:`swr_source_files`,
        :func:`artifact_intervals`).
    """
    return classify(epoch_source(epoch_id), speed, speed_threshold)
