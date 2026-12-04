"""F: mPFC population rate by time since the last movement, 11 mPFC days.

Reads the mPFC series cohort files (2 ms rows inside visits with each sorted
mPFC cell's spike counts; read-only) and, for each epoch, the decode frame's
head speed to compute the time since the last movement (as per_epoch.py).
Writes tables/F_mpfc_rate_by_time_since_movement.csv.
"""

import numpy as np
import pandas as pd
from common import SPEED_THRESHOLD, TABLES, dot_path

from continuum_swr_replay.decoding.identifiers import format_epoch_identifier
from continuum_swr_replay.paths import replay_content_dir
from per_epoch import TSLM_EDGES, TSLM_LABELS

COHORTS = replay_content_dir() / "models_mpfc_series/draft2cv__response-real/cohorts"


def main() -> None:
    out = []
    for f in sorted(COHORTS.glob("*.pkl")):
        day = pd.read_pickle(f)["day"]
        rows = day.rows
        pop = day.counts.sum(axis=1)
        n_cells = day.counts.shape[1]
        for epoch, idx in rows.groupby("epoch").indices.items():
            r = rows.iloc[idx]
            animal, date = r.animal.iloc[0], int(r.session_date.iloc[0])
            eid = format_epoch_identifier(f"{animal}{date}_.nwb", epoch, "HPC")
            frame = pd.read_pickle(dot_path(eid))
            t = frame.index.to_numpy(float)
            moving = frame["head_speed"].to_numpy(float) >= SPEED_THRESHOLD
            last = np.maximum.accumulate(np.where(moving, np.arange(len(t)), -1))
            tslm = np.where(last >= 0, t - t[np.maximum(last, 0)], t - t[0])
            speed = frame["head_speed"].to_numpy(float)
            k = np.clip(np.searchsorted(t, r.bin_start_s.to_numpy(), side="right") - 1, 0, len(t) - 1)
            still = speed[k] < SPEED_THRESHOLD
            cat = np.digitize(tslm[k], TSLM_EDGES[1:-1])
            df = pd.DataFrame(dict(cat=cat[still], pop=pop[idx][still],
                                   long=(r.time_since_visit_start_s + r.time_until_visit_end_s).to_numpy()[still] > 20))
            g = df.groupby(["long", "cat"]).agg(n=("pop", "size"), spikes=("pop", "sum")).reset_index()
            g["animal"], g["date"], g["epoch"], g["n_cells"] = animal, date, epoch, n_cells
            g["dt"] = float(np.median(r.bin_end_s - r.bin_start_s))
            out.append(g)
            print(eid, len(r), flush=True)
    o = pd.concat(out, ignore_index=True)
    o["tslm"] = o["cat"].map(dict(enumerate(TSLM_LABELS)))
    o["seconds"] = o.n * o.dt
    o.to_csv(TABLES / "F_mpfc_rows_by_epoch.csv", index=False)
    # rate per cell (Hz), per day then summarized: spikes / (seconds * n_cells)
    o["cell_seconds"] = o.seconds * o.n_cells
    s = o.groupby(["animal", "date", "tslm"])[["spikes", "cell_seconds", "seconds"]].sum()
    s["hz_per_cell"] = s.spikes / s.cell_seconds
    s = s.reset_index()
    s.to_csv(TABLES / "F_mpfc_rate_by_time_since_movement.csv", index=False)
    print(s.pivot_table(index=["animal", "date"], columns="tslm", values="hz_per_cell")[TSLM_LABELS].round(2))
    print(s.pivot_table(index=["animal", "date"], columns="tslm", values="seconds")[TSLM_LABELS].round(0))


if __name__ == "__main__":
    main()
