"""Measure the candidate treatments of excursions on the real data.

Treatments, each a set of "visit pieces" (intervals that count as in a visit):
- A  as now: [arrival, departure) per visit.
- B  split at the pokes: the visit ends at its last poke-out before the leave;
     the first poke-in after the return starts a NEW visit to the same well
     (unrewarded; new arrival clock). Time between is outside every visit.
- Bp split at the position: pieces [arrival, leave), [back, departure).
- C  truncate at the pokes: only [arrival, last poke-out before the first leave).
- Cp truncate at the position: only [arrival, first leave).
- D  mask: pieces as Bp for the labels (away time is outside a visit), but the
     visit keeps its arrival clock, departure ("before leaving"), well, reward.
- E  drop every visit with an excursion (all its time and events leave the set).

Labels are made by the code's own ``visit_context.window_visit_context`` with
the pieces as port experiences (occupancy state of each event window from the
pieces), so a moved event gets the label the pipeline would give it. Check: A
reproduces the stored labels (tables/treatment_label_check.csv).

For each treatment and excursion rule (primary D50/T1/R10, D35/T1/R10,
T5 = D50/T5/R10): visits, in-visit and immobile in-visit seconds, selected
events (SWR / no SWR) and SWRs moved out of the analyses' subset
(STARTS_IN_WELL_VISIT), their new labels, visits and events whose
time-since-arrival or before-leaving clock changes, events losing their
current arm, visit-length quantiles, events whose trial counter changes, and
the same restricted to the first 20 s and 60 s since arrival (caps).

Writes tables/treatments_summary.csv, tables/treatments_new_labels.csv,
tables/treatments_by_animal.csv, tables/treatments_visit_lengths.csv,
tables/treatment_label_check.csv, tables/cap_interplay.csv.
"""

from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd
from common import DT, PER_EPOCH, SPEED_THRESHOLD, TABLES, epochs, meta
from excursions import PRIMARY, find

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT
from continuum_swr_replay.analysis.event_definition.well_visits import well_visit_index
from continuum_swr_replay.analysis.event_tables.prepare_data import behavioral_context_cache_path
from continuum_swr_replay.analysis.event_tables.visit_context import window_visit_context

RULES = {"primary": PRIMARY, "D35": dict(D=35.0, T=1.0, R_IN=10.0),
         "T5": dict(D=50.0, T=5.0, R_IN=10.0)}
TREATMENTS = ("A", "B", "Bp", "C", "Cp", "D", "E")
CAPS = (None, 20.0, 60.0)


def pieces(v: pd.DataFrame, exc: list[tuple], kind: str) -> pd.DataFrame:
    """The in-visit intervals of a treatment; one row per piece.

    ``exc``: (visit, leave, back, last_poke_out_before, first_poke_in_after).
    Columns: arrival, departure, port, visit (original), piece (0, 1, ...),
    clock0 (time-since-arrival origin), end_clock (before-leaving end).
    """
    by_visit: dict[int, list] = {}
    for k, lv, bk, lpo, fpi in exc:
        by_visit.setdefault(k, []).append((lv, bk, lpo, fpi))
    rows = []
    for k, r in v.iterrows():
        a, d = float(r.arrival_time), float(r.departure_time)
        base = dict(port=int(r.port), visit=k, is_reward=bool(r.is_reward))
        ex = sorted(by_visit.get(k, []))
        if kind == "A" or not ex:
            rows.append(dict(base, arrival=a, departure=d, piece=0, clock0=a, end_clock=d))
            continue
        if kind == "E":
            continue
        pos = kind in ("Bp", "Cp", "D")
        cuts = []
        for lv, bk, lpo, fpi in ex:
            end = lv if pos or not np.isfinite(lpo) else lpo
            start = bk if pos or not np.isfinite(fpi) else fpi
            cuts.append((end, start))
        segs, s0 = [], a
        for end, start in cuts:
            segs.append((s0, end))
            s0 = start
        segs.append((s0, d))
        segs = [(x, y) for x, y in segs if y > x]
        if kind in ("C", "Cp"):
            segs = segs[:1]
        for j, (x, y) in enumerate(segs):
            if kind == "D":
                rows.append(dict(base, arrival=x, departure=y, piece=j, clock0=a, end_clock=d))
            else:
                rows.append(dict(base, arrival=x, departure=y, piece=j, clock0=x, end_clock=y,
                                 is_reward=base["is_reward"] and j == 0))
    return pd.DataFrame(rows)


def as_port_experiences(p: pd.DataFrame) -> pd.DataFrame:
    """Pieces as a minimal valid port-experience frame for window_visit_context."""
    from continuum_swr_replay.data_loaders.constants import WELL_PATCH_MAPPING

    n = len(p)
    outcome = np.minimum(p.arrival.to_numpy() + 0.05, p.departure.to_numpy())
    reward = p.is_reward.to_numpy(bool)
    return pd.DataFrame(dict(
        experience_id=np.arange(n), movement_trial_number=np.r_[np.nan, np.arange(1, n)],
        is_initial_experience=np.arange(n) == 0, is_boundary_derived=False, outcome_observed=True,
        port=p.port.to_numpy(), patch=p.port.map(WELL_PATCH_MAPPING).to_numpy(),
        arrival_time=p.arrival.to_numpy(), departure_time=p.departure.to_numpy(),
        reward_on_time=np.where(reward, outcome, np.nan), outcome_known_time=outcome, is_reward=reward,
    ))


def labels(ev: pd.DataFrame, p: pd.DataFrame, graph) -> pd.DataFrame:
    """visit_context of each event window under the pieces ``p``."""
    arr, dep = p.arrival.to_numpy(), p.departure.to_numpy()
    s, e = ev.event_start_s.to_numpy(), ev.event_end_s.to_numpy()
    i_s, i_e = well_visit_index(s, arr, dep), well_visit_index(e, arr, dep)
    n_arr_between = np.searchsorted(arr, e, side="right") - np.searchsorted(arr, s, side="right")
    state = np.full(len(s), "mixed", dtype=object)
    state[(i_s >= 0) & (i_s == i_e)] = "at_well"
    state[(i_s < 0) & (i_e < 0) & (n_arr_between == 0) & (s >= arr[0])] = "in_transit"
    state[e < arr[0]] = "unknown"
    first = np.where(i_s >= 0, "at_well", np.where(s < arr[0], "unknown", "in_transit")).astype(object)
    out = window_visit_context(s, e, state, first, ev[["mid_px", "mid_py"]].to_numpy(float),
                               ev.mid_seg.to_numpy(float), as_port_experiences(p), graph)
    out["piece_index"] = np.where(i_s >= 0, i_s, -1)
    return out


def main() -> None:
    m = meta()
    summ, newlab, lens, check, capr = [], [], [], [], []
    for e in (sys.argv[1:] or epochs()):
        s = pd.read_parquet(PER_EPOCH / f"{e}_samples.parquet")
        v = pd.read_parquet(PER_EPOCH / f"{e}_visits.parquet")
        ev = pd.read_parquet(PER_EPOCH / f"{e}_events.parquet").reset_index(drop=True)
        pk = pd.read_parquet(PER_EPOCH / f"{e}_pokes.parquet")
        swr_t = pd.read_parquet(PER_EPOCH / f"{e}_swr.parquet").t.to_numpy()
        with behavioral_context_cache_path({"session_id": e}).open("rb") as f:
            graph = pickle.load(f)["track_graph"]
        t = s.t.to_numpy()
        ia = (s.speed.to_numpy() < SPEED_THRESHOLD) & s.analyzed.to_numpy()
        an = s.analyzed.to_numpy()
        sel_A = ev.visit_context.isin(STARTS_IN_WELL_VISIT).to_numpy()
        ev_t = ev.event_start_s.to_numpy()
        swr = ev.is_swr.to_numpy(bool)
        pA = pieces(v, [], "A")
        labA = labels(ev, pA, graph)
        check.append(pd.DataFrame(dict(epoch_id=e, stored=ev.visit_context, remade=labA.visit_context)))
        iA = well_visit_index(ev_t, pA.arrival.to_numpy(), pA.departure.to_numpy())
        tsaA = np.where(iA >= 0, ev_t - pA.clock0.to_numpy()[np.clip(iA, 0, None)], np.nan)
        tueA = np.where(iA >= 0, pA.end_clock.to_numpy()[np.clip(iA, 0, None)] - ev_t, np.nan)
        swrA = well_visit_index(swr_t, pA.arrival.to_numpy(), pA.departure.to_numpy()) >= 0
        for rname, rule in RULES.items():
            raw = find(s, **rule)
            exc = []
            for k, i0, i1 in raw:
                a_k, d_k, port = float(v.arrival_time[k]), float(v.departure_time[k]), int(v.port[k])
                lv = t[i0]
                bk = t[i1] if i1 < len(t) and s.visit.iat[i1] == k else d_k
                b = pk[(pk.port == port) & (pk.start_time >= a_k - 1e-6) & (pk.start_time < d_k)]
                lpo = b.end_time[b.end_time <= lv].max() if (b.end_time <= lv).any() else np.nan
                fpi = b.start_time[b.start_time >= bk].min() if (b.start_time >= bk).any() else np.nan
                exc.append((k, lv, bk, float(lpo), float(fpi)))
            exc_visits = {x[0] for x in exc}
            for kind in TREATMENTS:
                if rname != "primary" and kind in ("Bp", "Cp"):
                    continue
                p = pieces(v, exc, kind) if kind != "A" else pA
                arr, dep = p.arrival.to_numpy(), p.departure.to_numpy()
                if kind == "E":
                    lab = labA.copy()
                    drop = np.isin(v.experience_id.to_numpy()[np.clip(iA, 0, None)], list(exc_visits)) & (iA >= 0)
                    sel = sel_A & ~drop
                    i_new = np.where(sel, iA, -1)
                    in_s = (s.visit.isin(list(exc_visits)) == False).to_numpy()  # noqa: E712
                    swr_in = swrA & ~np.isin(well_visit_index(swr_t, pA.arrival.to_numpy(), pA.departure.to_numpy()),
                                             list(exc_visits))
                    tsa = tsaA.copy()
                    tue = tueA.copy()
                    piece_of = iA
                else:
                    lab = labels(ev, p, graph) if kind != "A" else labA
                    sel = lab.visit_context.isin(STARTS_IN_WELL_VISIT).to_numpy()
                    piece_of = well_visit_index(ev_t, arr, dep)
                    in_s = well_visit_index(t, arr, dep) >= 0
                    swr_in = well_visit_index(swr_t, arr, dep) >= 0
                    tsa = np.where(piece_of >= 0, ev_t - p.clock0.to_numpy()[np.clip(piece_of, 0, None)], np.nan)
                    tue = np.where(piece_of >= 0, p.end_clock.to_numpy()[np.clip(piece_of, 0, None)] - ev_t, np.nan)
                moved = sel_A & ~sel
                both = sel_A & sel
                d_tsa = both & (np.abs(tsa - tsaA) > 1e-6)
                d_tue = both & (np.abs(tue - tueA) > 1e-6)
                vis_of = pA.visit.to_numpy()[np.clip(iA, 0, None)]
                n_arr_A = np.searchsorted(pA.arrival.to_numpy(), ev_t, side="right")
                n_arr = np.searchsorted(arr, ev_t, side="right") if kind not in ("E", "D") else n_arr_A
                if kind in ("D", "C", "Cp"):
                    n_arr = n_arr_A  # no new visits
                for cap in CAPS:
                    cm_A = sel_A if cap is None else sel_A & (tsaA < cap)
                    cm = sel if cap is None else sel & (tsa < cap)
                    tsa_s_A = np.full(len(t), np.nan)
                    ii = well_visit_index(t, pA.arrival.to_numpy(), pA.departure.to_numpy())
                    tsa_s_A[ii >= 0] = t[ii >= 0] - pA.clock0.to_numpy()[ii[ii >= 0]]
                    if kind == "E":
                        tsa_s = np.where(in_s, tsa_s_A, np.nan)
                    else:
                        jj = well_visit_index(t, arr, dep)
                        tsa_s = np.full(len(t), np.nan)
                        tsa_s[jj >= 0] = t[jj >= 0] - p.clock0.to_numpy()[jj[jj >= 0]]
                    ins_A = (ii >= 0) if cap is None else (tsa_s_A < cap)
                    ins = in_s if cap is None else (tsa_s < cap)
                    summ.append(dict(
                        epoch_id=e, rule=rname, treatment=kind, cap=cap if cap else np.inf,
                        n_exc=len(exc), n_exc_visits=len(exc_visits),
                        n_visits=(len(v) if kind == "D" else len(p)) if kind != "E" else len(v) - len(exc_visits),
                        n_visits_A=len(v),
                        in_visit_s=ins.sum() * DT, in_visit_s_A=ins_A.sum() * DT,
                        immobile_s=(ins & ia).sum() * DT, immobile_s_A=(ins_A & ia).sum() * DT,
                        analyzed_s=(ins & an).sum() * DT, analyzed_s_A=(ins_A & an).sum() * DT,
                        nl_swr=int((cm & swr).sum()), nl_swr_A=int((cm_A & swr).sum()),
                        nl_noswr=int((cm & ~swr).sum()), nl_noswr_A=int((cm_A & ~swr).sum()),
                        n_events_moved_out=int((sel_A & ~sel).sum()) if cap is None else np.nan,
                        n_events_moved_in=int((~sel_A & sel).sum()) if cap is None else np.nan,
                        n_events_tsa_changed=int(d_tsa.sum()), n_visits_tsa_changed=len(set(vis_of[d_tsa])),
                        n_events_tue_changed=int(d_tue.sum()), n_visits_tue_changed=len(set(vis_of[d_tue])),
                        n_events_lose_current_arm=int(moved.sum()),
                        n_events_trial_counter_changed=int((both & (n_arr != n_arr_A)).sum()),
                        n_new_unrewarded_visits=int((p.piece > 0).sum()) if kind in ("B", "Bp") else 0,
                        swr_in_visit=int(swr_in.sum()), swr_in_visit_A=int(swrA.sum()),
                    ))
                if kind not in ("A", "E"):
                    nl = lab.visit_context[moved].value_counts()
                    for labname, n in nl.items():
                        newlab.append(dict(epoch_id=e, rule=rname, treatment=kind, new_label=labname,
                                           n=int(n), n_swr=int((lab.visit_context[moved & swr] == labname).sum())))
                if rname == "primary":
                    span = (p.departure - p.arrival).to_numpy() if kind != "E" else (
                        v.departure_time - v.arrival_time).to_numpy()[~v.experience_id.isin(list(exc_visits)).to_numpy()]
                    if kind == "D":  # time at the well: span less the away time
                        away = np.zeros(len(v))
                        for k, lv, bk, _, _ in exc:
                            away[k] += bk - lv
                        span = (v.departure_time - v.arrival_time).to_numpy() - away
                    lens.append(pd.DataFrame(dict(epoch_id=e, treatment=kind, length_s=span)))
    sm = pd.DataFrame(summ).merge(m[["animal"]], left_on="epoch_id", right_index=True)
    sm.to_parquet(TABLES / "treatments_by_epoch.parquet")
    agg = sm.groupby(["rule", "treatment", "cap"]).sum(numeric_only=True)
    for x in ("in_visit_s", "immobile_s", "nl_swr", "nl_noswr", "swr_in_visit", "n_visits"):
        agg[f"{x}_removed"] = agg[f"{x}_A"] - agg[x]
        agg[f"{x}_removed_pct"] = 100 * agg[f"{x}_removed"] / agg[f"{x}_A"]
    agg.to_csv(TABLES / "treatments_summary.csv")
    sm.groupby(["animal", "rule", "treatment", "cap"]).sum(numeric_only=True).to_csv(TABLES / "treatments_by_animal.csv")
    pd.DataFrame(newlab).groupby(["rule", "treatment", "new_label"]).sum(numeric_only=True).to_csv(
        TABLES / "treatments_new_labels.csv")
    L = pd.concat(lens)
    q = L.groupby("treatment").length_s.describe(percentiles=[0.5, 0.9, 0.99, 0.999])
    q["n_gt20"] = L.groupby("treatment").length_s.apply(lambda x: (x > 20).sum())
    q["n_gt60"] = L.groupby("treatment").length_s.apply(lambda x: (x > 60).sum())
    q.to_csv(TABLES / "treatments_visit_lengths.csv")
    ck = pd.concat(check)
    ck["agree"] = ck.stored == ck.remade
    ck.groupby(["stored", "remade"]).size().rename("n").to_csv(TABLES / "treatment_label_check.csv")
    print("label check: agree", ck.agree.mean(), "n", len(ck),
          "in STARTS agree", (ck.stored.isin(STARTS_IN_WELL_VISIT) == ck.remade.isin(STARTS_IN_WELL_VISIT)).mean())
    cols = ["n_visits_removed", "in_visit_s_removed", "immobile_s_removed", "immobile_s_removed_pct",
            "nl_swr_removed", "nl_noswr_removed", "nl_noswr_removed_pct", "swr_in_visit_removed",
            "n_events_tsa_changed", "n_visits_tsa_changed", "n_events_tue_changed", "n_visits_tue_changed",
            "n_events_lose_current_arm", "n_events_trial_counter_changed", "n_new_unrewarded_visits"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(agg[cols].round(2).to_string())
        print(q.round(2).to_string())


if __name__ == "__main__":
    main()
