"""The stored example session: an example epoch's ripple trace and HPC spikes
(``scripts/decoding/store_example_session.py``), read with its decode for the
figures' example panels.

:func:`read_example_session` reads the stored recording and refuses one that is
missing or not current (another epoch, decode frame or SWR source);
:func:`read_example_decode` adds the epoch's decode frame (the decode the
inventory comparison reads, ``inventory_run.decode_path``) and its results.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.detector_comparison.inventory_run import (
    decode_path,
)
from continuum_swr_replay.analysis.event_definition import swr_source
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_dot_with_swr_source,
    swr_intervals,
)
from continuum_swr_replay.decoding.identifiers import format_epoch_identifier
from continuum_swr_replay.decoding.results import load_results
from continuum_swr_replay.paths import (
    EXAMPLE_SESSION_DIR,
    event_features_root,
    processed_data_dir,
)
from continuum_swr_replay.runs.io import read_manifest, rel
from continuum_swr_replay.runs.staleness import read_output_manifest

EXAMPLE_SESSION_RERUN = "scripts/decoding/store_example_session.py"
"""The runner that stores an example session's recording."""


class ExampleSessionNotCurrent(ValueError):
    """A stored example session that is missing or not current
    (:func:`read_example_session`)."""


def read_example_session(
    folder: Path, epoch_id: str, decode_sha256: str
) -> tuple[pd.Series, list[np.ndarray]]:
    """An example epoch's stored ripple trace and HPC spikes
    (``scripts/decoding/store_example_session.py``).

    Parameters
    ----------
    folder : Path
        The epoch's folder, with ``ripple.parquet``, ``spikes.parquet`` and
        ``manifest.json``.
    epoch_id : str
        The epoch.
    decode_sha256 : str
        The epoch's decode frame's sha256, as the event features run records it.

    Returns
    -------
    trace : pd.Series
        The z-scored ripple consensus trace, indexed by time (s).
    spikes : list of np.ndarray
        Each HPC tetrode's spike times (s), in the stored order.

    Raises
    ------
    ExampleSessionNotCurrent
        If the folder holds no stored session, or it records another epoch,
        another decode frame or another SWR source than the current one.
    """
    if not (folder / "manifest.json").exists():
        raise ExampleSessionNotCurrent(f"{rel(folder)} holds no stored session")
    manifest = read_output_manifest(folder)
    what = rel(folder)
    notes = [
        f"it records the epoch {manifest.get('epoch_id')!r}, not {epoch_id!r}"
        if manifest.get("epoch_id") != epoch_id
        else None,
        f"it was made from another decode frame (sha256 "
        f"{str(manifest.get('decode_sha256'))[:12]}, current {decode_sha256[:12]})"
        if manifest.get("decode_sha256") != decode_sha256
        else None,
        f"it records the SWR source {manifest.get('swr_source')!r}, not the "
        f"current {swr_source.swr_source_name()!r}"
        if manifest.get("swr_source") != swr_source.swr_source_name()
        else None,
    ]
    notes = [note for note in notes if note is not None]
    if notes:
        raise ExampleSessionNotCurrent(f"{what} is not current: {'; '.join(notes)}")
    ripple = pd.read_parquet(folder / "ripple.parquet")
    spikes = pd.read_parquet(folder / "spikes.parquet")
    trace = pd.Series(ripple["zscore"].to_numpy(), index=ripple["time"].to_numpy())
    by_tetrode = [
        spikes.loc[spikes["tetrode"] == k, "time"].to_numpy()
        for k in range(manifest["n_tetrodes"])
    ]
    return trace, by_tetrode


EXAMPLE_POSITION_COLUMNS = (
    "head_position_x",
    "head_position_y",
    "head_speed",
    "linear_position",
)
"""The position an example session's panels draw, from its decode frame."""


def read_example_decode(nwb_file_name: str, epoch_name: str) -> dict:
    """An example session for the example-event columns
    (``visualization.example_event_panels``), from stored outputs alone.

    ``data``: the position (:data:`EXAMPLE_POSITION_COLUMNS`) and the SWR
    source's SWRs (``ripple_times``) from the epoch's decode frame; the track
    graph, its edge order and spacing from the decode's environment; the ripple
    trace of the SWR source and the HPC tetrodes' spikes stored by
    ``scripts/decoding/store_example_session.py``
    (:func:`read_example_session`). ``results``, ``detector`` and ``env``: the
    decode's (``load_results``). Figure 2's panels a and b read it too
    (``visualization.events_figure_inputs.read_session`` gives its own
    refusal).

    Raises
    ------
    ExampleSessionNotCurrent
        If the stored session is not current (:func:`read_example_session`).
    """
    identifier = format_epoch_identifier(nwb_file_name, epoch_name, "HPC")
    features = read_manifest(event_features_root() / pinned_runs.EVENT_FEATURES_RUN)
    trace, spikes = read_example_session(
        processed_data_dir() / EXAMPLE_SESSION_DIR / identifier,
        identifier,
        features["epochs"][identifier]["decode"]["sha256"],
    )
    frame = read_dot_with_swr_source(decode_path(identifier))
    results, detector, env = load_results(
        nwb_file_name, epoch_name, decoding_brain_area="HPC", root=processed_data_dir()
    )
    data = {
        "position_info": frame[list(EXAMPLE_POSITION_COLUMNS)],
        "track_graph": env.track_graph,
        "linear_edge_order": env.edge_order,
        "linear_edge_spacing": env.edge_spacing,
        "zscored_ripple_consensus_trace": trace,
        "ripple_times": swr_intervals(frame),
        "spike_times": {"HPC": spikes},
    }
    return {"data": data, "results": results, "detector": detector, "env": env}
