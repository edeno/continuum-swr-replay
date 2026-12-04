"""Find the excursions inside well visits; the cohort table and its sensitivity.

An excursion (the rule, all thresholds parameters):
1. "far" 20 ms samples: distance along the track from the visit's well above
   D cm AND this port's beam not broken (a far position while the beam is
   broken is a position error or a rump poke, not an animal away);
2. a core = a run of far samples lasting at least T s;
3. the excursion = the enclosing run of samples beyond R_IN cm (10 cm, the
   code's VISIT_WELL_RADIUS_CM) around one or more cores: ``leave`` its first
   sample, ``back`` the first sample after it (the animal is again within
   R_IN of the well; departure if never).
Primary: D = 50 cm, T = 1 s, R_IN = 10 cm: the gap in the per-visit maximum
distance (no beam-free run peaks at 50-60 cm) and the video check (REPORT.md).
An earlier pass used D = 35 cm; the video showed its 35-50 cm additions were
mostly turned-around animals (rump or tail in the port) and sits just down
the arm, so D was raised.

Writes
- tables/excursions.csv: primary excursions, one row each (epoch, visit,
  well, arrival, departure, leave, back, durations, max distances, other well
  / junction reached, immobile share, what falls inside and after);
- tables/excursion_sensitivity.csv: counts of excursions, visits, away
  seconds, immobile away seconds and events over the grid of D, T, R_IN;
- per_epoch masks are not written: analyze.py calls ``find`` again.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from common import DT, PER_EPOCH, SPEED_THRESHOLD, TABLES, epochs, meta, runs

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT

PRIMARY = dict(D=50.0, T=1.0, R_IN=10.0)
GRID_D = (25.0, 30.0, 35.0, 40.0, 50.0)
GRID_T = (0.5, 1.0, 2.0, 5.0)
GRID_RIN = (10.0, 20.0)


def find(s: pd.DataFrame, D: float, T: float, R_IN: float, use_beam: bool = True) -> list[tuple]:
    """Excursions in one epoch's samples: list of (visit, i_leave, i_back) sample indices.

    ``i_back`` is exclusive (first sample back within R_IN, or the visit's end).
    """
    d = np.nan_to_num(s.d_track.to_numpy(), nan=-1.0)
    vis = s.visit.to_numpy()
    far = d > D
    if use_beam:
        far &= ~s.beam.to_numpy()
    out = []
    # runs never cross a visit boundary: split by visit
    brk = np.r_[0, np.flatnonzero(np.diff(vis) != 0) + 1, len(vis)]
    nmin = int(round(T / DT))
    for lo, hi in zip(brk[:-1], brk[1:]):
        cores = runs(far[lo:hi])
        cores = cores[(cores[:, 1] - cores[:, 0]) >= nmin]
        if not len(cores):
            continue
        outer = runs(d[lo:hi] > R_IN)
        for o0, o1 in outer:
            if ((cores[:, 0] >= o0) & (cores[:, 1] <= o1)).any():
                out.append((int(vis[lo]), lo + o0, lo + o1))
    return out


def main() -> None:
    m = meta()
    rows, sens = [], []
    for e in epochs():
        s = pd.read_parquet(PER_EPOCH / f"{e}_samples.parquet")
        v = pd.read_parquet(PER_EPOCH / f"{e}_visits.parquet")
        ev = pd.read_parquet(PER_EPOCH / f"{e}_events.parquet")
        ev = ev[ev.visit_context.isin(STARTS_IN_WELL_VISIT)]
        ev_t, ev_swr = ev.event_start_s.to_numpy(), ev.is_swr.to_numpy(bool)
        swr_t = pd.read_parquet(PER_EPOCH / f"{e}_swr.parquet").t.to_numpy()
        pk = pd.read_parquet(PER_EPOCH / f"{e}_pokes.parquet")
        t = s.t.to_numpy()
        an = s.analyzed.to_numpy()
        im = s.speed.to_numpy() < SPEED_THRESHOLD
        ia = im & an
        d = s.d_track.to_numpy()

        def tend(i_back, k):
            return t[i_back] if i_back < len(t) and s.visit.iat[i_back] == k else float(v.departure_time[k])

        for D in GRID_D:
            for T in GRID_T:
                for R in GRID_RIN:
                    ex = find(s, D, T, R)
                    away = np.zeros(len(t), bool)
                    for _, i0, i1 in ex:
                        away[i0:i1] = True
                    ev_away = np.zeros(len(ev_t), bool)
                    for k, i0, i1 in ex:
                        ev_away |= (ev_t >= t[i0]) & (ev_t < tend(i1, k))
                    sens.append(dict(epoch_id=e, D=D, T=T, R_IN=R, n_exc=len(ex),
                                     n_visits=len({k for k, _, _ in ex}),
                                     away_s=away.sum() * DT, away_immobile_s=(away & ia).sum() * DT,
                                     nl_swr=int((ev_away & ev_swr).sum()), nl_noswr=int((ev_away & ~ev_swr).sum()),
                                     in_visit_s=len(t) * DT, in_visit_immobile_s=ia.sum() * DT,
                                     n_ev_swr=int(ev_swr.sum()), n_ev_noswr=int((~ev_swr).sum())))
        ex = find(s, **PRIMARY)
        n_in_visit = pd.Series([k for k, _, _ in ex]).value_counts().to_dict()
        for j, (k, i0, i1) in enumerate(ex):
            a_k, d_k, port = float(v.arrival_time[k]), float(v.departure_time[k]), int(v.port[k])
            leave, back = t[i0], tend(i1, k)
            sl = slice(i0, i1)
            bouts = pk[(pk.port == port) & (pk.start_time >= a_k - 1e-6) & (pk.start_time < d_k)]
            near_other = s.d_other_well.to_numpy()[sl] <= 10
            far = (np.nan_to_num(d[sl], nan=-1) > PRIMARY["D"])
            row = dict(epoch_id=e, visit=k, well=port, is_reward=bool(v.is_reward[k]),
                       arrival=a_k, departure=d_k, leave=leave, back=back, away_s=back - leave,
                       leave_after_arrival_s=leave - a_k, stay_after_return_s=d_k - back,
                       span_s=d_k - a_k, n_excursions_in_visit=n_in_visit[k],
                       max_track_cm=float(np.nanmax(d[sl])), max_head_cm=float(s.d_head.to_numpy()[sl].max()),
                       s_beyond_D=far.sum() * DT,
                       other_well_reached=(int(s.other_well.to_numpy()[sl][near_other][0]) if near_other.any() else -1),
                       min_other_well_cm=float(s.d_other_well.to_numpy()[sl].min()),
                       own_junction_reached=bool((s.d_own_junction.to_numpy()[sl] <= 10).any()),
                       center_reached=bool((s.d_center.to_numpy()[sl] <= 10).any()),
                       immobile_frac=float(im[sl].mean()),
                       immobile_frac_far=float(im[sl][far].mean()) if far.any() else np.nan,
                       beam_frac=float(s.beam.to_numpy()[sl].mean()),
                       beam_other=bool(s.beam_other.to_numpy()[sl].any()),
                       analyzed_frac=float(an[sl].mean()),
                       first_part_rewarded=bool(v.is_reward[k]) and float(v.reward_on_time[k]) < leave,
                       last_poke_out_before=float(bouts.end_time[bouts.end_time <= leave].max())
                       if (bouts.end_time <= leave).any() else np.nan,
                       first_poke_in_after=float(bouts.start_time[bouts.start_time >= back].min())
                       if (bouts.start_time >= back).any() else np.nan,
                       visit_s=len(np.flatnonzero(s.visit.to_numpy() == k)) * DT,
                       visit_immobile_s=(ia[s.visit.to_numpy() == k]).sum() * DT)
            for lab, (aa, bb) in (("away", (leave, back)), ("after", (back, d_k)), ("before", (a_k, leave))):
                mm = (t >= aa) & (t < bb)
                ee = (ev_t >= aa) & (ev_t < bb)
                row[f"{lab}_analyzed_s"] = an[mm].sum() * DT
                row[f"{lab}_immobile_s"] = ia[mm].sum() * DT
                row[f"{lab}_nl_swr"] = int((ee & ev_swr).sum())
                row[f"{lab}_nl_noswr"] = int((ee & ~ev_swr).sum())
                row[f"{lab}_swr"] = int(((swr_t >= aa) & (swr_t < bb)).sum())
            rows.append(row)
    ex = pd.DataFrame(rows).merge(m[["animal", "date", "training_day"]], left_on="epoch_id", right_index=True)
    ex.to_csv(TABLES / "excursions.csv", index=False)
    sv = pd.DataFrame(sens).merge(m[["animal"]], left_on="epoch_id", right_index=True)
    sv.to_parquet(TABLES / "excursion_sensitivity_by_epoch.parquet")
    g = sv.groupby(["D", "T", "R_IN"]).sum(numeric_only=True)
    g["away_share_in_visit_s_pct"] = 100 * g.away_s / g.in_visit_s
    g["away_share_immobile_pct"] = 100 * g.away_immobile_s / g.in_visit_immobile_s
    g["nl_swr_pct"] = 100 * g.nl_swr / g.n_ev_swr
    g["nl_noswr_pct"] = 100 * g.nl_noswr / g.n_ev_noswr
    g.to_csv(TABLES / "excursion_sensitivity.csv")
    print(g[["n_exc", "n_visits", "away_s", "away_immobile_s", "nl_swr", "nl_noswr",
             "away_share_in_visit_s_pct", "nl_noswr_pct"]].round(3).to_string())
    print("primary excursions", len(ex), "visits", ex.groupby(["epoch_id", "visit"]).ngroups)


if __name__ == "__main__":
    main()
