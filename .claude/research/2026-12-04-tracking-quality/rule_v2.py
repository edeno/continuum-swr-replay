"""Revised tracking-quality mask, measured on the 238 epochs (the 242 less the four
first-exposure sessions). Read-only.

Conditions (exact definitions in the report):
- A camera_gap: camera (raw LED) timestamps missing >= 0.5 s; the gap itself.
- Filled-in stretch: LED epochs (225): a run of raw frames the upstream rule rejected
  (missing, LEDs >= 9 cm apart, or LED speed > 300 cm/s) and filled with a straight line
  (per_epoch raw_runs kind 'rejected'). DLC epochs (17 of the analyzed epochs, `tables/dlc_epochs.csv`; dlc_stretches.py): a run of frames
  with either LED likelihood < 0.95 or a NaN final position. Bounds: first to last filled frame
  (+ one frame), clipped to the decode frame.
- B1: a filled-in stretch of >= 2 s whose ends are >= 10 cm apart; the whole stretch.
- B2: a filled-in stretch that contains a visit's first poke-in (start <= poke <= end) at
  which the analysis head is > 10 cm from that well; the whole stretch.
- B: B1 or B2.
- C: impossible speed: a raw LED single-frame step > 15 cm between accepted frames (LED epochs) or
  analysis head speed > 150 cm/s (all epochs); events closer than 1 s merged; masked +-PAD_C s.
- D: both raw LEDs pixel-identical >= 1 s and not rejected (LED epochs).

Writes tables/v2_intervals.parquet, tables/v2_measure.csv, tables/v2_b2_stretches.csv,
tables/v2_c_events.csv. Usage: python rule_v2.py
"""

from __future__ import annotations

import glob
import itertools

import numpy as np
import pandas as pd
from common import PER_EPOCH, TABLES, cohort, event_table
from scipy.stats import poisson

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT

FIRST_EXPOSURE = ["chimi20200212_02_r1_HPC", "j1620210706_02_r1_HPC", "senor20201027_02_r1_HPC",
                  "wilbur20210326_03_r1_HPC"]
PAD_C = 0.5
DT = 0.02


def load(kind):
    dfs = [pd.read_parquet(f) for f in glob.glob(str(PER_EPOCH / f"*_{kind}.parquet"))]
    return pd.concat([d for d in dfs if len(d)], ignore_index=True)


def in_intervals(t, s, e):
    if len(s) == 0:
        return np.zeros(len(t), bool)
    o = np.argsort(s)
    s, e = s[o], np.maximum.accumulate(e[o])
    i = np.searchsorted(s, t, side="right") - 1
    return (i >= 0) & (t < e[np.clip(i, 0, None)])


def build(coh: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ids = set(coh.epoch_id)
    dlc = set(pd.read_csv(TABLES / "dlc_epochs.csv").query("n_dlc_fetch > 0").epoch_id) & ids
    rr, st, fr, vi = load("raw_runs"), load("raw_steps"), load("frame_runs"), load("visits")
    rr, st, fr, vi = (d[d.epoch_id.isin(ids)] for d in (rr, st, fr, vi))
    span = {e: (g.t.iloc[0], g.t.iloc[-1] + DT) for e in ids
            for g in [pd.read_parquet(PER_EPOCH / f"{e}_state.parquet", columns=["t"])]}
    led = rr[~rr.epoch_id.isin(dlc)]
    fill = led[led.kind == "rejected"][["epoch_id", "start_s", "end_s", "duration_s", "displacement_cm"]]
    dr = load("dlc_runs")
    dr = dr[dr.epoch_id.isin(dlc)][["epoch_id", "start_s", "end_s", "duration_s", "displacement_cm"]]
    fill = pd.concat([fill.assign(source="led"), dr.assign(source="dlc")], ignore_index=True)
    lo = fill.epoch_id.map(lambda e: span[e][0])
    hi = fill.epoch_id.map(lambda e: span[e][1])
    fill = fill[(fill.end_s > lo) & (fill.start_s < hi)].copy()
    fill["start_s"] = np.maximum(fill.start_s, lo[fill.index])
    fill["end_s"] = np.minimum(fill.end_s, hi[fill.index])
    fill["b1"] = (fill.duration_s >= 2) & (fill.displacement_cm >= 10)
    far = vi[vi.in_frame & (vi.head_dist_at_poke > 10)]
    fill["b2"] = False
    b2_rows = []
    for r in far.itertuples():
        m = (fill.epoch_id == r.epoch_id) & (fill.start_s <= r.arrival_time) & (fill.end_s >= r.arrival_time)
        fill.loc[m, "b2"] = True
        g = fill[m]
        b2_rows.append(dict(epoch_id=r.epoch_id, visit=r.visit, port=r.port, arrival_time=r.arrival_time,
                            head_dist_at_poke=r.head_dist_at_poke, in_stretch=bool(m.any()),
                            stretch_start_s=g.start_s.min() if m.any() else np.nan,
                            stretch_end_s=g.end_s.max() if m.any() else np.nan,
                            stretch_duration_s=g.duration_s.max() if m.any() else np.nan,
                            stretch_displacement_cm=g.displacement_cm.max() if m.any() else np.nan,
                            b1_too=bool(g.b1.any())))
    b2 = pd.DataFrame(b2_rows)
    b2["start_rel_poke_s"] = b2.stretch_start_s - b2.arrival_time
    b2["end_rel_poke_s"] = b2.stretch_end_s - b2.arrival_time

    iv = []
    a = led[(led.kind == "ts_gap") & (led.duration_s >= 0.5)]
    iv.append(a[["epoch_id", "start_s", "end_s"]].assign(cond="A"))
    iv.append(fill[fill.b1][["epoch_id", "start_s", "end_s"]].assign(cond="B1"))
    iv.append(fill[fill.b2][["epoch_id", "start_s", "end_s"]].assign(cond="B2"))
    # C events
    s1 = st[(st.kind == "step") & (st.step_cm > 15) & ~st.epoch_id.isin(dlc)]
    ev = pd.concat([s1.assign(t0=s1.t_s, t1=s1.t_s, what="raw_step")[["epoch_id", "t0", "t1", "what"]],
                    fr[(fr.kind == "fast") & (fr.max_value > 150)].assign(t0=lambda d: d.start_s, t1=lambda d: d.end_s,
                                                                         what="fast")[["epoch_id", "t0", "t1", "what"]]])
    cev = []
    for e, g in ev.sort_values("t0").groupby("epoch_id"):
        cur = None
        for r in g.itertuples():
            if cur is not None and r.t0 - cur["t1"] < 1.0:
                cur["t1"] = max(cur["t1"], r.t1)
                cur["what"] |= {r.what}
            else:
                if cur is not None:
                    cev.append(cur)
                cur = dict(epoch_id=e, t0=r.t0, t1=r.t1, what={r.what})
        cev.append(cur)
    cev = pd.DataFrame(cev)
    cev["what"] = cev.what.map(lambda s: "+".join(sorted(s)))
    ab = pd.concat(iv)
    cev["in_A_or_B"] = [bool(((ab.epoch_id == r.epoch_id) & (ab.start_s <= r.t1 + PAD_C)
                              & (ab.end_s >= r.t0 - PAD_C)).any()) for r in cev.itertuples()]
    iv.append(pd.DataFrame(dict(epoch_id=cev.epoch_id, start_s=cev.t0 - PAD_C, end_s=cev.t1 + PAD_C, cond="C")))
    d = led[(led.kind == "frozen") & (led.duration_s >= 1) & (led.frac_rejected < 0.5)]
    iv.append(d[["epoch_id", "start_s", "end_s"]].assign(cond="D"))
    iv = pd.concat(iv, ignore_index=True)
    return iv, b2, cev, fill


def measure(coh, iv, sets: dict[str, list[str]]) -> pd.DataFrame:
    ev = event_table()
    ev["epoch_id"] = ev.animal + ev.session_date.astype(str) + "_" + ev.epoch + "_HPC"
    ev = ev[ev.visit_context.isin(STARTS_IN_WELL_VISIT)]
    acc = {k: dict(flagged_s=0.0, analyzed_s=0.0, imm_visit_s=0.0, moving_s=0.0, swr_obs=0, swr_exp=0.0,
                   noswr_obs=0, noswr_exp=0.0, n_epochs=0) for k in sets}
    tot = dict(analyzed_s=0.0, imm_visit_s=0.0, moving_s=0.0, swr=0, noswr=0)
    for e in coh.epoch_id:
        s = pd.read_parquet(PER_EPOCH / f"{e}_state.parquet")
        t = s.t.to_numpy()
        a, im, mv, vis = (s[k].to_numpy(bool) for k in ("analyzed", "immobile", "moving", "in_visit"))
        g = ev[ev.epoch_id == e]
        es, sw = g.event_start_s.to_numpy(), g.is_swr.to_numpy(bool)
        base = (a & im & vis).sum()
        tot["analyzed_s"] += a.sum() * DT
        tot["imm_visit_s"] += base * DT
        tot["moving_s"] += (a & mv).sum() * DT
        tot["swr"] += sw.sum()
        tot["noswr"] += (~sw).sum()
        ie = iv[iv.epoch_id == e]
        for k, conds in sets.items():
            h = ie[ie.cond.isin(conds)]
            f = in_intervals(t, h.start_s.to_numpy(), h.end_s.to_numpy())
            fs = in_intervals(es, h.start_s.to_numpy(), h.end_s.to_numpy())
            share = (f & a & im & vis).sum() / base if base else 0.0
            x = acc[k]
            x["flagged_s"] += f.sum() * DT
            x["analyzed_s"] += (f & a).sum() * DT
            x["imm_visit_s"] += (f & a & im & vis).sum() * DT
            x["moving_s"] += (f & a & mv).sum() * DT
            x["swr_obs"] += int((fs & sw).sum())
            x["noswr_obs"] += int((fs & ~sw).sum())
            x["swr_exp"] += share * sw.sum()
            x["noswr_exp"] += share * (~sw).sum()
            x["n_epochs"] += int(f.any())
    out = pd.DataFrame(acc).T
    for k in ("swr", "noswr"):
        out[f"{k}_p_excess"] = [poisson.sf(o - 1, x) if x > 0 else np.nan
                                for o, x in zip(out[f"{k}_obs"], out[f"{k}_exp"])]
    out["share_analyzed"] = out.analyzed_s / tot["analyzed_s"]
    out["share_imm_visit"] = out.imm_visit_s / tot["imm_visit_s"]
    out["share_moving"] = out.moving_s / tot["moving_s"]
    out.attrs["totals"] = tot
    return out


def main():
    coh = cohort()
    coh = coh[~coh.epoch_id.isin(FIRST_EXPOSURE)]
    assert len(coh) == 238
    iv, b2, cev, fill = build(coh)
    iv.to_parquet(TABLES / "v2_intervals.parquet")
    b2.to_csv(TABLES / "v2_b2_stretches.csv", index=False, float_format="%.3f")
    cev.to_csv(TABLES / "v2_c_events.csv", index=False, float_format="%.3f")
    fill.to_parquet(TABLES / "v2_filled_stretches.parquet")
    full = ["A", "B1", "B2", "C", "D"]
    sets = {"union A+B+C+D": full, "A+B (no C, D)": ["A", "B1", "B2"], "A": ["A"], "B1": ["B1"], "B2": ["B2"],
            "B": ["B1", "B2"], "C": ["C"], "D": ["D"]}
    for c in full:
        sets[f"union without {c}"] = [x for x in full if x != c]
    m = measure(coh, iv, sets)
    m.to_csv(TABLES / "v2_measure.csv", float_format="%.4g")
    print(m.attrs["totals"])
    pd.set_option("display.width", 250)
    print(m[["flagged_s", "analyzed_s", "imm_visit_s", "moving_s", "swr_obs", "swr_exp", "noswr_obs", "noswr_exp",
             "noswr_p_excess", "n_epochs"]].astype(float).round(2))
    fb = fill[fill.b1 | fill.b2]
    print("B stretches", len(fb), "B1", fill.b1.sum(), "B2", fill.b2.sum(), "both", (fill.b1 & fill.b2).sum(),
          "by source", fb.groupby("source").size().to_dict())
    print(b2.round(2).to_string())
    print(cev.groupby(["in_A_or_B", "what"]).size())


if __name__ == "__main__":
    main()
