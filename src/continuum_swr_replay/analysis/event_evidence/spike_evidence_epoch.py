"""One epoch's spike-evidence metrics: its sampled events, each scored.

:func:`analyze_session` reads one HPC epoch's decode through the SWR source,
builds its event groups and quiet windows
(``spike_evidence.build_session_events``), samples up to ``n_sample`` events of
each group and scores each with ``spike_evidence.event_metrics``, on the
decode's stored likelihood (``"stored"``) or a CPU rebuild from the saved
encoding model and the event's marks (``"rebuild"``). The rebuild leaves out
the events whose MAP is in a place bin of subnormal stored occupancy, where it
is not the decode (:func:`events_with_map_in_left_out_bins`); both count them.
The marks are loaded once per epoch and cached (:func:`load_marks`).

Run by ``scripts/event_evidence/analyze_event_spike_evidence.py``, which
writes the metrics the events summary reads (``SPIKE_EVIDENCE_METRICS``).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.detection.nonlocal_events import (
    validate_dot_event_contract,
)
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_dot_with_swr_source,
)
from continuum_swr_replay.analysis.event_evidence.spike_evidence import (
    build_session_events,
    event_metrics,
    stored_event_likelihood,
    stored_likelihood_columns,
    window_spike_counts,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    UNDERFLOW_OCCUPANCY_FLOOR,
    event_likelihood,
    load_encoding,
    nearest_interior_bins,
    subnormal_occupancy_bin_mask,
)
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.decoding.identifiers import parse_epoch_identifier
from continuum_swr_replay.decoding.results import open_results
from continuum_swr_replay.intervals import sample_step
from continuum_swr_replay.parameters import DEFAULT_NON_LOCAL_THRESHOLD
from continuum_swr_replay.paths import processed_data_dir


def load_marks(epoch_id: str, cache_dir: Path) -> tuple[list, list]:
    """Load (and cache) HPC clusterless marks: spike_times, waveform_features.

    Marks are absolute-time and align with the decode axis (position-tail drift
    does not affect spike times). ``load_data`` is slow, so results are cached.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{epoch_id}_marks.pkl"
    if cache.exists():
        return joblib.load(cache)
    from continuum_swr_replay.data_loaders import load_data

    key = parse_epoch_identifier(epoch_id)
    data = load_data(key.nwb_file_name, key.epoch_name)
    marks = (
        data["spike_times"][key.brain_area],
        data["spike_waveform_features"][key.brain_area],
    )
    joblib.dump(marks, cache)
    return marks


def events_with_map_in_left_out_bins(
    events: pd.DataFrame,
    mape: np.ndarray,
    lin: np.ndarray,
    env,
    left_out: np.ndarray,
) -> np.ndarray:
    """Which events have a scored bin whose MAP is in a left-out place bin.

    The bins are those :func:`event_metrics` scores (finite MAP and animal
    position), and the MAP is binned as it bins it
    (``nearest_interior_bins``).

    Parameters
    ----------
    events : pd.DataFrame
        ``s`` and ``e``, inclusive bin indices.
    mape, lin : ndarray, shape (n_time,)
        Decoded MAP and animal linear position, cm.
    env : Environment
        Fitted.
    left_out : ndarray of bool, shape (n_real_bins,)
        :func:`subnormal_occupancy_bin_mask`.

    Returns
    -------
    ndarray of bool, shape (n_events,)
    """
    hit = np.zeros(len(events), dtype=bool)
    for k, (s, e) in enumerate(zip(events["s"], events["e"], strict=True)):
        mt, at = mape[s : e + 1], lin[s : e + 1]
        valid = np.isfinite(mt) & np.isfinite(at)
        if valid.any():
            hit[k] = left_out[nearest_interior_bins(env, mt[valid])].any()
    return hit


def analyze_session(
    epoch_id: str,
    cache_dir: Path,
    n_sample: int,
    seed: int = 0,
    likelihood: str = "stored",
) -> tuple[pd.DataFrame, dict]:
    """Compute per-event reality metrics for one session.

    ``likelihood`` is ``"stored"`` (the decode's ``log_likelihood``) or
    ``"rebuild"`` (recomputed on the CPU; see the module docstring).

    Returns ``(metrics_df, context)`` where context holds arrays needed for
    figures (``pos``, ``gpi``, ``t``, ``mape``, ``lin``, etc.).
    """
    if likelihood not in ("stored", "rebuild"):
        raise ValueError(
            f"likelihood must be 'stored' or 'rebuild', not {likelihood!r}"
        )
    # The read refuses labels that break the speed rule or the probability
    # contract.
    paths = decode_paths(epoch_id, processed_data_dir())
    dot = read_dot_with_swr_source(
        paths.data_over_time, non_local_threshold=DEFAULT_NON_LOCAL_THRESHOLD
    )
    # Validate before loading encoding data so a missing/corrupt auxiliary
    # artifact cannot mask malformed event labels as an ordinary session skip.
    validate_dot_event_contract(dot)
    enc = load_encoding(epoch_id)
    env, encargs, pos, gpi = enc["env"], enc["encargs"], enc["pos"], enc["gpi"]
    gpi_peak_pos = float(pos[np.argmax(gpi)])

    events = build_session_events(dot)
    spike_times, waveform_features = load_marks(epoch_id, cache_dir)

    t = dot.index.to_numpy()
    mape = dot["map_estimate"].to_numpy()
    lin = dot["linear_position"].to_numpy()

    # where the CPU rebuild is not the decode: the rebuild leaves those events
    # out; the stored likelihood is the decode's and scores them
    left_out = subnormal_occupancy_bin_mask(
        enc["encargs"]["occupancy"], env, floor=UNDERFLOW_OCCUPANCY_FLOOR
    )
    n_events = len(events)
    hit = np.zeros(n_events, dtype=bool)
    if left_out.any():
        hit = events_with_map_in_left_out_bins(events, mape, lin, env, left_out)
    n_events_map_in_flagged_bins = int(hit.sum())
    n_events_left_out = 0
    if likelihood == "rebuild":
        events = events[~hit]
        n_events_left_out = n_events_map_in_flagged_bins

    if likelihood == "stored":
        results = open_results(paths.results, cache=False)
        if not np.array_equal(results["time"].values, t):
            raise ValueError(f"{epoch_id}: results.nc and data_over_time times differ")
        log_likelihood = results["log_likelihood"]
        cols = stored_likelihood_columns(results, env)
        bin_s = sample_step(t)

    records = []
    animal = parse_epoch_identifier(epoch_id).animal
    for group, g in events.groupby("group"):
        if len(g) > n_sample:
            print(f"    {epoch_id} [{group}]: capping {len(g)} -> {n_sample} events")
        sample = g.sample(min(n_sample, len(g)), random_state=seed)
        for _, r in sample.iterrows():
            s, ev = int(r.s), int(r.e)
            if likelihood == "stored":
                L = stored_event_likelihood(log_likelihood, cols, s, ev)
                stop = t[ev + 1] if ev + 1 < len(t) else t[ev] + bin_s
                n_spk, n_tet = window_spike_counts(spike_times, t[s], stop)
            else:
                L, n_spk, n_tet = event_likelihood(
                    s, ev, t, lin, spike_times, waveform_features, encargs
                )
            m = event_metrics(s, ev, L, n_spk, mape, lin, env, pos, gpi_peak_pos)
            if m is not None:
                m.update(
                    group=group,
                    n_tetrodes=n_tet,
                    n_bins=int(r.n_bins),
                    start_time=float(t[s]),
                    end_time=float(t[ev]),
                    epoch_id=epoch_id,
                    animal=animal,
                )
                records.append(m)
    if likelihood == "stored":
        results.close()

    metrics_df = pd.DataFrame(records)
    context = {
        "pos": pos,
        "gpi": gpi,
        "t": t,
        "mape": mape,
        "lin": lin,
        "env": env,
        "encargs": encargs,
        "events": events,
        "spike_times": spike_times,
        "waveform_features": waveform_features,
        "gpi_peak_pos": gpi_peak_pos,
        "epoch_id": epoch_id,
        "left_out": {
            "floor": UNDERFLOW_OCCUPANCY_FLOOR,
            "bins": np.flatnonzero(left_out).tolist(),
            "n_events": n_events,
            "n_events_left_out": n_events_left_out,
            "n_events_map_in_flagged_bins": n_events_map_in_flagged_bins,
        },
    }
    return metrics_df, context
