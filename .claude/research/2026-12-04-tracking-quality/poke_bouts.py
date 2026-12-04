"""Head distance from the poked well at every Poke DIO bout (read-only).

The bouts are the long-visit analysis's dio/<nwb>_pokes.parquet (copied here; read
from Spyglass DIOEvents through data_loaders.events._load_dio_event_type, read-only).
PokeN is well N-1 (as video_sheets.py). For each bout starting inside an epoch's
decode frame: the analysis head distance from the well at the bout start, its
minimum over the bout, and whether the bout is the first poke of a visit.
Writes per_epoch/<epoch_id>_bouts.parquet. Usage: python poke_bouts.py [N_WORKERS]
"""

from __future__ import annotations

import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from common import OUT, PER_EPOCH, cohort, dot_path

from continuum_swr_replay.analysis.event_tables.prepare_data import behavioral_context_cache_path


def run(epoch_id: str) -> str:
    c = cohort().set_index("epoch_id").loc[epoch_id]
    f = pd.read_pickle(dot_path(epoch_id))[["head_position_x", "head_position_y"]]
    t = f.index.to_numpy(float)
    hx, hy = f.head_position_x.to_numpy(), f.head_position_y.to_numpy()
    with behavioral_context_cache_path({"session_id": epoch_id}).open("rb") as fh:
        graph = pickle.load(fh)["track_graph"]
    b = pd.read_parquet(OUT / "dio" / f"{c.nwb_file_name.replace('_.nwb', '')}_pokes.parquet")
    b = b[(b.start_time >= t[0]) & (b.start_time <= t[-1])].copy()
    b["port"] = b.event_name.str[4:].astype(int) - 1
    w = np.array([graph.nodes[int(p)]["pos"] for p in b.port], float).reshape(-1, 2)
    i0 = np.clip(np.searchsorted(t, b.start_time.to_numpy()), 0, len(t) - 1)
    i1 = np.clip(np.searchsorted(t, b.end_time.to_numpy()), 0, len(t) - 1)
    b["head_dist_start"] = np.hypot(hx[i0] - w[:, 0], hy[i0] - w[:, 1])
    b["head_dist_min"] = [np.min(np.hypot(hx[a:max(a + 1, z)] - x, hy[a:max(a + 1, z)] - y))
                          for a, z, (x, y) in zip(i0, i1, w)]
    v = pd.read_parquet(PER_EPOCH / f"{epoch_id}_visits.parquet")
    b["is_first_poke"] = np.isin(np.round(b.start_time.to_numpy(), 4), np.round(v.arrival_time.to_numpy(), 4))
    b.insert(0, "epoch_id", epoch_id)
    b.to_parquet(PER_EPOCH / f"{epoch_id}_bouts.parquet")
    return f"{epoch_id} {len(b)} first={int(b.is_first_poke.sum())}/{len(v)}"


if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        for r in p.imap_unordered(run, cohort().epoch_id):
            print(r, flush=True)
