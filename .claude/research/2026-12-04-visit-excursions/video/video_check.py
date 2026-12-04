"""Video check of the excursion rule (READ-ONLY Spyglass / NWB, as video_sheets.py).

Cases (written to sheets/cases.csv):
- EXC: every primary excursion of tables/excursions.csv (D 35 cm, T 1 s, R_IN 10 cm);
- NOT: 15 runs beyond 10 cm that the rule does NOT call excursions, drawn with
  seed 20261204 from tables/candidate_runs.parquet (R_IN 10), with the head more
  than 20 cm from the well: 5 reaching 15-25 cm, 5 reaching 25-35 cm, 5 reaching
  beyond 35 cm but rejected (beam broken while far, or shorter than T); each
  stratum takes the animals in turn.
Each sheet shows frames from 3 s before the leave (run start) to 3 s after the
return, at most about 30 tiles, plus the visit's arrival and final poke-out.

Usage: python video_check.py [--list]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import video_sheets as vs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED = 20261204
vs.SHEETS = HERE / "sheets"
vs.SHEETS.mkdir(exist_ok=True)


def cases() -> pd.DataFrame:
    ex = pd.read_csv(ROOT / "tables/excursions.csv")
    exc = ex.assign(group="EXC", run_start=ex.leave, run_end=ex.back)[
        ["group", "epoch_id", "visit", "animal", "run_start", "run_end", "max_track_cm"]]
    c = pd.read_parquet(ROOT / "tables/candidate_runs.parquet")
    c = c[(c.r_in == 10) & (c.max_head > 20)]
    # not overlapping a primary excursion
    key = set(zip(ex.epoch_id, ex.visit))
    overl = [((e, v) in key) and ((ex[(ex.epoch_id == e) & (ex.visit == v)].leave <= b)
                                  & (ex[(ex.epoch_id == e) & (ex.visit == v)].back >= a)).any()
             for e, v, a, b in zip(c.epoch_id, c.visit, c.leave, c.back)]
    c = c[~np.asarray(overl)]
    rng = np.random.default_rng(SEED)
    strata = {"15-25": c[c.max_track.between(15, 25)], "25-35": c[c.max_track.between(25, 35, inclusive="right")],
              ">35 rejected": c[c.max_track > 35]}
    picks = []
    for name, pool in strata.items():
        pool = pool.sample(frac=1.0, random_state=int(rng.integers(2**31)))
        order = pool.assign(k=pool.groupby("animal").cumcount()).sort_values(["k", "animal"], kind="stable")
        picks.append(order.head(5).assign(stratum=name))
    nt = pd.concat(picks)
    nt = nt.assign(group="NOT", run_start=nt.leave, run_end=nt.back, max_track_cm=nt.max_track)[
        ["group", "epoch_id", "visit", "animal", "run_start", "run_end", "max_track_cm", "stratum"]]
    return pd.concat([exc, nt], ignore_index=True)


def sections(ep, visit, a_run, b_run):
    r = ep["visits"].loc[visit]
    a, d = float(r.arrival_time), float(r.departure_time)
    lo, hi = max(a, a_run - 3.0), min(d + 1.0, b_run + 3.0)
    step = max(0.5, (hi - lo) / 26)
    out = [("arrival", a)] if lo - a > 0.5 else []
    out += [("run", x) for x in np.arange(lo, hi + 1e-6, step)]
    if d - hi > 0.5:
        out += [("final poke-out", d)]
    return out


def run(c: pd.DataFrame) -> None:
    for epoch_id, g in c.groupby("epoch_id"):
        try:
            ep = vs.load_epoch(epoch_id)
            A, info = vs.fit_cm_to_px(ep)
            plan = [(r, sections(ep, int(r.visit), r.run_start, r.run_end)) for r in g.itertuples()]
            ft = ep["frame_t"]
            want = {int(np.argmin(np.abs(ft - t))) for _, secs in plan for _, t in secs}
            for r, _ in plan:
                ref = vs.empty_port_frame(ep, int(ep["visits"].loc[int(r.visit)].port),
                                          float(ep["visits"].loc[int(r.visit)].arrival_time))
                if ref is not None:
                    want.add(ref)
            vs.extract_frames(ep, want | {0})
            for r, secs in plan:
                out = vs.SHEETS / f"{r.group}_{epoch_id}_v{int(r.visit)}_t{r.run_start - float(ep['visits'].loc[int(r.visit)].arrival_time):.0f}.png"
                vs.make_sheet(ep, A, r.group, int(r.visit), secs,
                              {"run_rel": r.run_start - float(ep["visits"].loc[int(r.visit)].arrival_time),
                               "max_cm": r.max_track_cm}, out, True)
                print("sheet", out.name, flush=True)
        except Exception as err:  # noqa: BLE001 - diagnostic: report and go on
            print("FAILED", epoch_id, repr(err), flush=True)


if __name__ == "__main__":
    c = cases()
    c.to_csv(vs.SHEETS / "cases.csv", index=False)
    print(c.to_string(), flush=True)
    if "--list" not in sys.argv:
        only = [a for a in sys.argv[1:] if not a.startswith("--")]
        run(c[c.epoch_id.isin(only)] if only else c)
