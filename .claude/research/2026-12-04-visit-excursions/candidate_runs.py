"""Every run inside a visit where the animal is beyond R_IN cm from its well.

A candidate run is a maximal run of 20 ms in-visit samples with the distance
along the track from the visit's well above R_IN (10 cm, the code's
VISIT_WELL_RADIUS_CM; 20 cm as a variant). An excursion is later chosen among
them by how far it goes and for how long (``analyze.py``). For each run:
times, max distances, the longest sub-run beyond each distance of DIST_GRID,
whether the animal came within 10 cm of another well or a junction, the beam
at this port and at others, speed (immobile share), heading, the largest
projected-position step speed (tracking jumps), and what falls inside the run
and after it until the visit's end: analyzed and immobile analyzed seconds,
selected non-local events (SWR / no SWR) and SWRs by start.

Reads per_epoch/*; writes tables/candidate_runs.parquet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from common import DIST_GRID, DT, PER_EPOCH, SPEED_THRESHOLD, TABLES, epochs, longest_run, meta, runs

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT

R_INS = (10.0, 20.0)


def counts(t, ia, an, ev_t, ev_swr, swr_t, a, b):
    """Seconds and starts in [a, b) on the 20 ms grid ``t``."""
    m = (t >= a) & (t < b)
    e = (ev_t >= a) & (ev_t < b)
    return dict(analyzed_s=an[m].sum() * DT, immobile_s=ia[m].sum() * DT,
                nl_swr=int((e & ev_swr).sum()), nl_noswr=int((e & ~ev_swr).sum()),
                swr=int(((swr_t >= a) & (swr_t < b)).sum()))


def main() -> None:
    m = meta()
    rows = []
    for e in epochs():
        s = pd.read_parquet(PER_EPOCH / f"{e}_samples.parquet")
        v = pd.read_parquet(PER_EPOCH / f"{e}_visits.parquet")
        ev = pd.read_parquet(PER_EPOCH / f"{e}_events.parquet")
        ev = ev[ev.visit_context.isin(STARTS_IN_WELL_VISIT)]
        ev_t, ev_swr = ev.event_start_s.to_numpy(), ev.is_swr.to_numpy(bool)
        swr_t = pd.read_parquet(PER_EPOCH / f"{e}_swr.parquet").t.to_numpy()
        pk = pd.read_parquet(PER_EPOCH / f"{e}_pokes.parquet")
        t = s.t.to_numpy()
        d = np.nan_to_num(s.d_track.to_numpy(), nan=-1.0)
        an = s.analyzed.to_numpy()
        im = s.speed.to_numpy() < SPEED_THRESHOLD
        ia = im & an
        px, py = s.px.to_numpy(), s.py.to_numpy()
        step = np.r_[0.0, np.hypot(np.diff(px), np.diff(py)) / DT]
        vis = s.visit.to_numpy()
        bounds = np.searchsorted(vis, np.arange(len(v) + 1))
        for r_in in R_INS:
            for k in range(len(v)):
                lo, hi = bounds[k], bounds[k + 1]
                if hi <= lo:
                    continue
                dk = d[lo:hi]
                rr = runs(dk > r_in)
                if not len(rr):
                    continue
                a_k, d_k, port = float(v.arrival_time[k]), float(v.departure_time[k]), int(v.port[k])
                bouts = pk[(pk.port == port) & (pk.start_time >= a_k - 1e-6) & (pk.start_time < d_k)]
                for j, (r0, r1) in enumerate(rr):
                    i0, i1 = lo + r0, lo + r1
                    sl = slice(i0, i1)
                    start = t[i0]
                    end = t[i1] if i1 < len(t) and i1 < hi else d_k  # first sample back inside, or departure
                    row = dict(epoch_id=e, r_in=r_in, visit=k, run=j, port=port,
                               arrival=a_k, departure=d_k, is_reward=bool(v.is_reward[k]),
                               leave=start, back=end, dur=end - start,
                               leave_after_arrival=start - a_k, stay_after_return=d_k - end,
                               max_track=float(d[sl].max()), max_head=float(s.d_head.to_numpy()[sl].max()),
                               max_proj=float(s.d_proj.to_numpy()[sl].max()),
                               min_other_well=float(s.d_other_well.to_numpy()[sl].min()),
                               min_own_junction=float(s.d_own_junction.to_numpy()[sl].min()),
                               min_center=float(s.d_center.to_numpy()[sl].min()),
                               immobile_frac=float(im[sl].mean()), analyzed_frac=float(an[sl].mean()),
                               beam_frac=float(s.beam.to_numpy()[sl].mean()),
                               beam_other_any=bool(s.beam_other.to_numpy()[sl].any()),
                               head_away_frac=float((s.head_cos.to_numpy()[sl] < 0).mean()),
                               max_step_speed=float(step[i0 + 1:i1].max()) if i1 - i0 > 1 else 0.0,
                               n_visit_bouts=len(bouts),
                               last_poke_out_before=float(bouts.end_time[bouts.end_time <= start].max())
                               if (bouts.end_time <= start).any() else np.nan,
                               first_poke_in_after=float(bouts.start_time[bouts.start_time >= end].min())
                               if (bouts.start_time >= end).any() else np.nan,
                               n_runs_in_visit=len(rr))
                    near_other = s.d_other_well.to_numpy()[sl] <= 10
                    row["other_well_reached"] = (int(s.other_well.to_numpy()[sl][near_other][0])
                                                 if near_other.any() else -1)
                    for g in DIST_GRID:
                        row[f"run_gt{g}"] = longest_run(d[sl] > g) * DT
                        row[f"s_gt{g}"] = (d[sl] > g).sum() * DT
                    for lab, (aa, bb) in (("in", (start, end)), ("after", (end, d_k))):
                        for kk, val in counts(t, ia, an, ev_t, ev_swr, swr_t, aa, bb).items():
                            row[f"{lab}_{kk}"] = val
                    rows.append(row)
    df = pd.DataFrame(rows).merge(m[["animal", "date", "training_day"]], left_on="epoch_id", right_index=True)
    df.to_parquet(TABLES / "candidate_runs.parquet")
    print(df.groupby("r_in").size())


if __name__ == "__main__":
    main()
