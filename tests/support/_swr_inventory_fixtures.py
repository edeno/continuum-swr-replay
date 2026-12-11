"""Synthetic SWR inventories, written as the SWR runner writes them.

``write_swr_inventory`` makes a run folder under a data root (a ``tmp_path``),
where ``paths.swr_inventory_root()`` puts it: a ``manifest.json`` with one record
per epoch and, for each served epoch, its ``{epoch_id}_kay_events.parquet``
(indexed by ``event_number`` 1..n) and ``{epoch_id}_swr_observed.parquet``, with
the sha256 of each in the record, as ``run_swr_detection.py`` writes them.
``write_analysis_only_run`` writes a run of analysis-only intervals where
``paths.analysis_only_intervals_root()`` puts it (one table and record per epoch
and the gathered manifest, as ``analysis_only_run.build_run`` writes it), and
``use_analysis_only_run`` pins it. ``write_artifact_run`` writes an artifact run
folder where
``paths.artifact_intervals_root()`` puts it, as ``run_artifact_detection.py``
writes it (one cores file per epoch and a manifest), which
``swr_source.artifact_intervals`` reads. ``use_swr_source`` and
``use_artifact_run`` point the source at them: the data root
(``$CSR_PROCESSED_DATA_DIR``) at the root they were written under, and the run
ids at theirs. Offline: nothing here touches Spyglass or ``Processed-Data``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition.analysis_exclusions import (
    INTERVALS_NAME,
    intervals_path,
    make_intervals,
    write_intervals,
)
from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    intervals_run_settings,
)
from continuum_swr_replay.analysis.event_definition.artifact_intervals import (
    cores_path,
    make_cores,
    write_cores,
)
from continuum_swr_replay.paths import (
    PROCESSED_DATA_DIR_ENV,
    analysis_only_intervals_root,
    artifact_intervals_root,
    processed_data_dir,
    swr_inventory_root,
)
from continuum_swr_replay.runs.epoch_records import gather_manifest, write_record
from continuum_swr_replay.runs.io import sha256_file, write_json

RUN_ID = "testrun0001"
ARTIFACT_RUN_ID = "testartifacts01"
ANALYSIS_ONLY_RUN_ID = "testanalysisonly01"


def _layout(accessor: Callable[[], Path]) -> Path:
    """Where `accessor`'s folder sits relative to the data root (``paths``' layout)."""
    return accessor().relative_to(processed_data_dir())


def under_root(root: Path, accessor: Callable[[], Path]) -> Path:
    """`accessor`'s folder (``paths.swr_inventory_root``, say) for data root `root`."""
    return root / _layout(accessor)


def _root_of(folder: Path, accessor: Callable[[], Path]) -> Path:
    """The data root that holds `folder` as `accessor`'s folder."""
    layout = _layout(accessor).parts
    if folder.parts[-len(layout) :] != layout:
        raise ValueError(f"{folder} is not {'/'.join(layout)} under a data root")
    return Path(*folder.parts[: -len(layout)])


def kay_events(intervals: Sequence[tuple[float, float]]) -> pd.DataFrame:
    """A Kay event table for `intervals`, as ``Kay_ripple_detector`` returns it."""
    starts = np.array([start for start, _ in intervals], dtype=float)
    ends = np.array([end for _, end in intervals], dtype=float)
    return pd.DataFrame(
        {
            "start_time": starts,
            "end_time": ends,
            "duration": ends - starts,
            "max_zscore": np.full(starts.size, 3.0),
            "peak_time": (starts + ends) / 2,
        },
        index=pd.Index(np.arange(1, starts.size + 1), name="event_number"),
    )


def write_swr_inventory(
    root: Path,
    events: Mapping[str, Sequence[tuple[float, float]]],
    *,
    observed: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    records: Mapping[str, dict] | None = None,
    run_id: str = RUN_ID,
    artifact_run_id: str | None = None,
) -> Path:
    """Write a run folder; return its path.

    Parameters
    ----------
    root : Path
        The data root; the run folder goes where ``paths.swr_inventory_root()``
        puts it under that root.
    events : mapping
        Epoch id -> Kay event intervals ``(start, end)`` in seconds; each such
        epoch is ``ok``.
    observed : mapping, optional
        Epoch id -> stored-band stretches; ``[(0, 1e6)]`` by default.
    records : mapping, optional
        Epoch id -> a manifest record written as given (a failed or skipped
        epoch, say), with no files.
    run_id : str
    artifact_run_id : str, optional
        The artifact run the inventory was masked with, written as the SWR
        runner writes it (``settings.artifacts.run_id``); no settings when
        None, as in a run made before the runner masked artifacts.
    """
    directory = under_root(root, swr_inventory_root) / run_id
    directory.mkdir(parents=True, exist_ok=True)
    manifest_epochs: dict[str, dict] = {}
    for epoch_id, intervals in events.items():
        events_path = directory / f"{epoch_id}_kay_events.parquet"
        kay_events(intervals).to_parquet(events_path)
        stretches = (observed or {}).get(epoch_id, [(0.0, 1e6)])
        observed_path = directory / f"{epoch_id}_swr_observed.parquet"
        pd.DataFrame(
            {
                "scope": ["stored_band"] * len(stretches) + ["zugaro"],
                "start_s": [float(s) for s, _ in stretches] + [0.0],
                "end_s": [float(e) for _, e in stretches] + [1e6],
            }
        ).to_parquet(observed_path)
        manifest_epochs[epoch_id] = {
            "status": "ok",
            "detectors": {"kay": "ok", "karlsson": "ok", "yu": "ok", "zugaro": "ok"},
            # the detecting electrodes and the band's rate, as the runner records
            "electrode_ids": [0, 4, 8],
            "sampling": {"nominal": 1000.0, "measured": 1000.0},
            "position_span_s": [0.0, 1e6],
            "outputs": {
                "kay": {"path": str(events_path), "sha256": sha256_file(events_path)},
                "swr_observed": {
                    "path": str(observed_path),
                    "sha256": sha256_file(observed_path),
                },
            },
        }
    for epoch_id, record in (records or {}).items():
        manifest_epochs[epoch_id] = record
    manifest: dict = {"run_id": run_id, "epochs": manifest_epochs}
    if artifact_run_id is not None:
        manifest["settings"] = {"artifacts": {"run_id": artifact_run_id}}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return directory


def artifact_cores(cores: Sequence[tuple[str, float, float]]) -> pd.DataFrame:
    """A cores table from ``(signatures, core_start, core_end)``, kind S or T,
    with no evidence."""
    return make_cores(
        {
            "kind": ["S" if sig == "S" else "T" for sig, _, _ in cores],
            "signatures": [sig for sig, _, _ in cores],
            "core_start": [float(start) for _, start, _ in cores],
            "core_end": [float(end) for _, _, end in cores],
        }
    )


def write_artifact_run(
    root: Path,
    cores: Mapping[str, Sequence[tuple[str, float, float]]],
    *,
    span: tuple[float, float] = (0.0, 1e6),
    run_id: str = ARTIFACT_RUN_ID,
) -> Path:
    """Write an artifact run folder, one cores file per epoch; return its path.

    Parameters
    ----------
    root : Path
        The data root; the run folder goes where
        ``paths.artifact_intervals_root()`` puts it under that root.
    cores : mapping
        Epoch id -> its unpadded cores ``(signatures, core_start, core_end)``,
        such as ``("spk", 104.11, 104.11)``; each epoch is ``ok``.
    span : tuple of float
        Every epoch's span, which the mask's intervals are clipped to.
    run_id : str
    """
    directory = under_root(root, artifact_intervals_root) / run_id
    directory.mkdir(parents=True, exist_ok=True)
    records = {}
    for epoch_id, epoch_cores in cores.items():
        path = cores_path(directory, epoch_id)
        sha = write_cores(artifact_cores(epoch_cores), path, stamp={})
        records[epoch_id] = {
            "status": "ok",
            "span_s": [float(span[0]), float(span[1])],
            "outputs": {"cores": {"path": str(path), "sha256": sha}},
        }
    write_json(
        directory / "manifest.json",
        {"run_id": run_id, "epochs": records},
        indent=2,
    )
    return directory


def write_analysis_only_run(
    root: Path,
    intervals: Mapping[str, Sequence[tuple[float, float, str]]],
    *,
    span: tuple[float, float] = (0.0, 1e6),
    run_id: str = ANALYSIS_ONLY_RUN_ID,
    settings: Mapping | None = None,
) -> Path:
    """Write a run of analysis-only intervals, one table per epoch; return its
    folder.

    Parameters
    ----------
    root : Path
        The data root; the run folder goes where
        ``paths.analysis_only_intervals_root()`` puts it under that root.
    intervals : mapping
        Epoch id -> its intervals ``(start_s, end_s, reason)``; each epoch is
        ``ok``.
    span : tuple of float
        Every epoch's analyzed span, recorded.
    run_id : str
    settings : mapping, optional
        The run's recorded settings; default the code's now
        (``analysis_exclusions.intervals_run_settings``), so the run is current.
    """
    directory = under_root(root, analysis_only_intervals_root) / run_id
    directory.mkdir(parents=True, exist_ok=True)
    header = {
        "produced_by": "tests",
        "run_id": run_id,
        "settings": intervals_run_settings() if settings is None else dict(settings),
        "inputs": {},
        "provenance": {},
    }
    for epoch_id, rows in intervals.items():
        path = intervals_path(directory, epoch_id)
        table = make_intervals(
            {
                "start_s": [float(a) for a, _, _ in rows],
                "end_s": [float(b) for _, b, _ in rows],
                "reason": [reason for _, _, reason in rows],
            }
        )
        sha = write_intervals(table, path, stamp={})
        write_record(
            directory,
            epoch_id,
            INTERVALS_NAME,
            header,
            {
                "status": "ok",
                "span_s": [float(span[0]), float(span[1])],
                "outputs": {"intervals": {"path": str(path), "sha256": sha}},
            },
        )
    gather_manifest(directory, INTERVALS_NAME, header)
    return directory


def use_analysis_only_run(monkeypatch, directory: Path) -> None:
    """Pin a written run of analysis-only intervals (and its data root)."""
    from continuum_swr_replay import pinned_runs

    _use_root(monkeypatch, _root_of(directory.parent, analysis_only_intervals_root))
    monkeypatch.setattr(pinned_runs, "ANALYSIS_ONLY_INTERVALS_RUN", directory.name)


def use_swr_source(monkeypatch, inventory: Path, artifacts: Path | None = None) -> None:
    """Point the SWR source at a written inventory run folder (and artifact run
    folder, if given), as its configured constants would.

    The data root becomes the root `inventory` was written under; `artifacts`
    must have been written under the same one.
    """
    from continuum_swr_replay import pinned_runs

    _use_root(monkeypatch, _root_of(inventory.parent, swr_inventory_root))
    monkeypatch.setattr(pinned_runs, "SWR_INVENTORY_RUN", inventory.name)
    if artifacts is not None:
        use_artifact_run(monkeypatch, artifacts)


def use_artifact_run(monkeypatch, artifacts: Path) -> None:
    """Point the SWR source at a written artifact run folder.

    The data root becomes the root `artifacts` was written under (the one an
    inventory, if any, was written under too), and the configured artifact run
    its run id.
    """
    from continuum_swr_replay import pinned_runs

    _use_root(monkeypatch, _root_of(artifacts.parent, artifact_intervals_root))
    monkeypatch.setattr(pinned_runs, "ARTIFACT_INTERVALS_RUN", artifacts.name)


def _use_root(monkeypatch, root: Path) -> None:
    """Make `root` the data root, unless the test already uses another one."""
    current = processed_data_dir()
    if current != root and current.is_dir():
        raise ValueError(f"{root} is not the data root already in use, {current}")
    monkeypatch.setenv(PROCESSED_DATA_DIR_ENV, str(root))


def stamp_event_rules(frame: pd.DataFrame) -> pd.DataFrame:
    """Stamp `frame` (in place, and return it) as a decode frame made by the
    current event rules, as the decode runner stamps each frame it writes
    (``tables.versions.EVENT_RULES_VERSION``); the read refuses a frame
    without it."""
    from continuum_swr_replay.tables.versions import (
        EVENT_RULES_ATTR,
        EVENT_RULES_VERSION,
    )

    frame.attrs[EVENT_RULES_ATTR] = EVENT_RULES_VERSION
    return frame
