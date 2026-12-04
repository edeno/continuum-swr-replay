"""Per-epoch extraction for the visit-excursion study (read-only).

For each epoch it reads
- the session cache's port experiences and track graph
  (``prepare_data.cached_port_experiences``, ``behavioral_context_cache_path``);
- the decode frame through ``analyzed_time.read_dot_with_swr_source`` (the
  analysis read: kept SWR labels, ``in_excluded_time``, ``head_speed``, head
  and projected position, ``track_segment_id``, ``head_orientation``; 2 ms);
- the canonical event table rows of the epoch (every visit context);
- the raw Poke DIO bouts already read from Spyglass (``inputs/dio``);
and writes to ``per_epoch/<epoch_id>_*.parquet``:
- ``samples``: every 10th frame sample (20 ms) inside a well visit, with the
  distances from the visit's well (along the track graph, head Euclidean,
  projected Euclidean; cm), the nearest other well and junctions, speed,
  analyzed flag, beam state at this port and at any other port, and the head's
  heading relative to the leaf arm (cos: +1 facing the well, -1 facing away);
- ``events``: the epoch's non-local events with their labels and the projected
  position / segment at the frame sample nearest the event midpoint;
- ``swr``: first sample time of each kept SWR label (analyzed samples only);
- ``visits``: the port experiences;
- ``pokes``: this epoch's Poke DIO bouts (port = Poke number - 1).

Usage: python extract_epoch.py EPOCH_ID [EPOCH_ID ...]
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_dot_with_swr_source,
)
from continuum_swr_replay.analysis.event_definition.well_visits import well_visit_index
from continuum_swr_replay.analysis.event_tables.prepare_data import (
    behavioral_context_cache_path,
    cached_port_experiences,
)
from continuum_swr_replay.paths import processed_data_dir, replay_content_dir

OUT = Path(__file__).resolve().parent
PER_EPOCH = OUT / "per_epoch"
PER_EPOCH.mkdir(exist_ok=True)
STRIDE = 10  # 2 ms frame -> 20 ms samples
EVENT_COLUMNS = [
    "animal", "session_date", "epoch", "event_id", "visit_context", "well_visit_id",
    "is_swr", "event_start_s", "event_end_s", "time_since_visit_start_s",
    "time_until_visit_end_s", "occupancy_well_arm", "occupancy_state",
    "nearest_well_distance_cm_max",
]
_EVENTS: pd.DataFrame | None = None


def cohort() -> pd.DataFrame:
    """The 242 epochs of the canonical tables (from the long-visit study's visit table)."""
    v = pd.read_parquet(OUT / "inputs" / "all_visits.parquet",
                        columns=["epoch_id", "nwb_file_name", "animal", "date", "epoch"])
    return v.drop_duplicates("epoch_id").reset_index(drop=True)


def events_table() -> pd.DataFrame:
    global _EVENTS
    if _EVENTS is None:
        _EVENTS = pd.read_parquet(replay_content_dir() / "event_table.parquet",
                                  columns=EVENT_COLUMNS)
    return _EVENTS


def track_distance(graph: nx.Graph, well: int, px, py, seg) -> np.ndarray:
    """Distance (cm) along the track graph from ``well`` to each projected point.

    A point on edge (u, v) (``edge_id == track_segment_id``) is at
    min(|p - u| + D(u, well), |p - v| + D(v, well)), D the graph's shortest
    path lengths over the edges' ``distance``. NaN where the segment is missing.
    """
    dist = nx.single_source_dijkstra_path_length(graph, well, weight="distance")
    pos = nx.get_node_attributes(graph, "pos")
    out = np.full(len(px), np.nan)
    for u, v, data in graph.edges(data=True):
        m = seg == data["edge_id"]
        if not m.any():
            continue
        du = np.hypot(px[m] - pos[u][0], py[m] - pos[u][1]) + dist[u]
        dv = np.hypot(px[m] - pos[v][0], py[m] - pos[v][1]) + dist[v]
        out[m] = np.minimum(du, dv)
    return out


def run_epoch(epoch_id: str, nwb: str, animal: str, date: int, epoch: str) -> dict:
    t0 = time.time()
    pe = cached_port_experiences(epoch_id).reset_index(drop=True)
    with behavioral_context_cache_path({"session_id": epoch_id}).open("rb") as f:
        graph = pickle.load(f)["track_graph"]
    frame = read_dot_with_swr_source(processed_data_dir() / f"{epoch_id}_80_data_over_time.pkl")
    t_full = frame.index.to_numpy(float)
    dt_full = float(np.median(np.diff(t_full)))

    # kept SWR labels, first sample, analyzed samples only
    swr = frame["SWR_event"].to_numpy()
    analyzed_full = ~frame["in_excluded_time"].to_numpy(bool)
    ids, first = np.unique(swr, return_index=True)
    keep = (ids > 0)
    first = first[keep]
    first = first[analyzed_full[first]]
    pd.DataFrame(dict(t=t_full[first])).to_parquet(PER_EPOCH / f"{epoch_id}_swr.parquet")

    arrival = pe["arrival_time"].to_numpy(float)
    departure = pe["departure_time"].to_numpy(float)
    vi_full = well_visit_index(t_full, arrival, departure)

    # events of this epoch, any context, with the position at the midpoint sample
    ev_all = events_table()
    ev = ev_all[(ev_all.animal == animal) & (ev_all.session_date == date)
                & (ev_all.epoch == epoch)].copy()
    mid = 0.5 * (ev.event_start_s.to_numpy() + ev.event_end_s.to_numpy())
    mi = np.clip(np.searchsorted(t_full, mid), 0, len(t_full) - 1)
    ev["mid_px"] = frame["projected_x_position"].to_numpy(float)[mi]
    ev["mid_py"] = frame["projected_y_position"].to_numpy(float)[mi]
    ev["mid_seg"] = frame["track_segment_id"].to_numpy(float)[mi]
    si = np.clip(np.searchsorted(t_full, ev.event_start_s.to_numpy()), 0, len(t_full) - 1)
    ev["start_visit_index"] = vi_full[si]
    ev.insert(0, "epoch_id", epoch_id)
    ev.to_parquet(PER_EPOCH / f"{epoch_id}_events.parquet")

    # pokes of this epoch
    dio = pd.read_parquet(OUT / "inputs" / "dio" / f"{nwb.replace('_.nwb', '')}_pokes.parquet")
    dio = dio[(dio.end_time >= t_full[0] - 1) & (dio.start_time <= t_full[-1] + 1)].copy()
    dio["port"] = dio.event_name.str[4:].astype(int) - 1
    dio = dio.sort_values("start_time").reset_index(drop=True)
    dio.insert(0, "epoch_id", epoch_id)
    dio.to_parquet(PER_EPOCH / f"{epoch_id}_pokes.parquet")

    # 20 ms in-visit samples
    sub = np.arange(0, len(t_full), STRIDE)
    sub = sub[vi_full[sub] >= 0]
    t = t_full[sub]
    vi = vi_full[sub]
    port = pe["port"].to_numpy(int)[vi]
    px = frame["projected_x_position"].to_numpy(float)[sub]
    py = frame["projected_y_position"].to_numpy(float)[sub]
    hx = frame["head_position_x"].to_numpy(float)[sub]
    hy = frame["head_position_y"].to_numpy(float)[sub]
    seg = frame["track_segment_id"].to_numpy(float)[sub]
    ori = frame["head_orientation"].to_numpy(float)[sub]
    pos = nx.get_node_attributes(graph, "pos")
    wells = [n for n in graph.nodes if graph.degree(n) == 1]
    junctions = [n for n in graph.nodes if graph.degree(n) > 1]
    center = [n for n in junctions if not any(graph.degree(m) == 1 for m in graph.neighbors(n))]

    d_track = np.full(len(t), np.nan)
    for w in np.unique(port):
        m = port == w
        d_track[m] = track_distance(graph, int(w), px[m], py[m], seg[m])
    wxy = np.array([pos[int(w)] for w in port])
    d_head = np.hypot(hx - wxy[:, 0], hy - wxy[:, 1])
    d_proj = np.hypot(px - wxy[:, 0], py - wxy[:, 1])
    # nearest other well, own patch junction, center (projected, Euclidean)
    well_xy = np.array([pos[w] for w in wells])
    dw = np.hypot(px[:, None] - well_xy[None, :, 0], py[:, None] - well_xy[None, :, 1])
    dw[np.asarray(wells)[None, :] == port[:, None]] = np.inf
    d_other_well = dw.min(axis=1)
    other_well = np.asarray(wells)[dw.argmin(axis=1)]
    own_junction = np.array([next(iter(graph.neighbors(int(w)))) for w in port])
    jxy = np.array([pos[j] for j in own_junction])
    d_own_junction = np.hypot(px - jxy[:, 0], py - jxy[:, 1])
    cxy = pos[center[0]]
    d_center = np.hypot(px - cxy[0], py - cxy[1])
    # heading relative to the leaf arm (junction -> well): +1 facing the well
    arm_angle = np.arctan2(wxy[:, 1] - jxy[:, 1], wxy[:, 0] - jxy[:, 0])
    head_cos = np.cos(ori - arm_angle)

    # beam state at this port / any other port
    beam = np.zeros(len(t), bool)
    beam_other = np.zeros(len(t), bool)
    for p, g in dio.groupby("port"):
        s, e = g.start_time.to_numpy(), g.end_time.to_numpy()
        k = np.searchsorted(s, t, side="right") - 1
        inb = (k >= 0) & (t <= e[np.clip(k, 0, None)])
        beam |= inb & (port == p)
        beam_other |= inb & (port != p)

    samples = pd.DataFrame(dict(
        t=t, visit=vi.astype(np.int32), port=port.astype(np.int8),
        d_track=d_track.astype(np.float32), d_head=d_head.astype(np.float32),
        d_proj=d_proj.astype(np.float32), px=px.astype(np.float32), py=py.astype(np.float32),
        seg=seg.astype(np.float32),
        d_other_well=d_other_well.astype(np.float32), other_well=other_well.astype(np.int8),
        d_own_junction=d_own_junction.astype(np.float32), d_center=d_center.astype(np.float32),
        speed=frame["head_speed"].to_numpy(float)[sub].astype(np.float32),
        analyzed=analyzed_full[sub], beam=beam, beam_other=beam_other,
        head_cos=head_cos.astype(np.float32),
    ))
    samples.insert(0, "epoch_id", epoch_id)
    samples.to_parquet(PER_EPOCH / f"{epoch_id}_samples.parquet")

    visits = pe.copy()
    visits.insert(0, "epoch_id", epoch_id)
    visits["frame_start"] = t_full[0]
    visits["frame_end"] = t_full[-1]
    visits["dt_frame"] = dt_full
    visits.to_parquet(PER_EPOCH / f"{epoch_id}_visits.parquet")
    return dict(epoch_id=epoch_id, n_samples=len(samples), n_events=len(ev),
                n_pokes=len(dio), seconds=time.time() - t0)


def main(epoch_ids: list[str]) -> None:
    c = cohort().set_index("epoch_id")
    for e in epoch_ids:
        r = c.loc[e]
        try:
            out = run_epoch(e, r.nwb_file_name, r.animal, int(r.date), r.epoch)
            print("done", out, flush=True)
        except Exception as exc:  # noqa: BLE001 - listed in the log and the report
            print("FAILED", e, repr(exc), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
