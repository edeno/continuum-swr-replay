#!/usr/bin/env python
"""Defect A, test (i): do event length, the clocks and events per visit differ
between rew = 1 and rew = 0 on the current arm's rows? (real rows, no fit;
the shares are not read). Also the first-order bias the unadjusted models'
omitted length slope would put on rew:cur: LENGTH_SLOPES[kind]["current"]
times the difference of mean len (rew 1 less rew 0), and the planted clock
curves' mean difference on the current row (rew 1 less rew 0).

Writes out/describe_rows.csv."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series_simulation as sim,
)

out = []
for animal in ("chimi", "j16", "peanut", "senor", "wilbur"):
    data = common.rows(animal)
    for kind in ("SWR", "No SWR"):
        pooled = pd.concat(list(data[kind].values()), ignore_index=True)
        cur = pooled[pooled[cs.CUR] == 1]
        ev_per_visit = pooled.drop_duplicates(cs.UNIT).groupby(
            ["session_date", "epoch", cs.VISIT]
        )[cs.UNIT].transform("size")
        ev = pooled.drop_duplicates(cs.UNIT).assign(ev_per_visit=ev_per_visit.values)
        ev = ev.set_index(cs.UNIT)
        cur = cur.assign(ev_per_visit=ev.loc[cur[cs.UNIT], "ev_per_visit"].values)
        arr = sim._arrival(cur[cs.ARRIVAL].to_numpy())
        lea = sim._leaving(cur[cs.LEAVING].to_numpy())
        for r in (0, 1):
            g = cur[cur[cs.REWARD] == r]
            on = (cur[cs.REWARD] == r).to_numpy()
            out.append(
                {
                    "animal": animal,
                    "kind": kind,
                    "rew": r,
                    "n_events_with_current_row": len(g),
                    "share_of_events_with_current_row": len(cur) / pooled[cs.UNIT].nunique(),
                    "mean_len": g[cs.LEN].mean(),
                    "median_t_arr_s": g[cs.ARRIVAL].median(),
                    "share_t_arr_lt_1s": (g[cs.ARRIVAL] < 1).mean(),
                    "median_t_leave_s": g[cs.LEAVING].median(),
                    "share_t_leave_lt_1s": (g[cs.LEAVING] < 1).mean(),
                    "mean_events_per_visit": g["ev_per_visit"].mean(),
                    "mean_planted_arrival": arr[on].mean(),
                    "mean_planted_leaving": lea[on].mean(),
                }
            )
t = pd.DataFrame(out)
w = t.pivot_table(index=["animal", "kind"], columns="rew")
d = pd.DataFrame(
    {
        "n_rew0": w[("n_events_with_current_row", 0)],
        "n_rew1": w[("n_events_with_current_row", 1)],
        "dlen": w[("mean_len", 1)] - w[("mean_len", 0)],
        "len_bias": None,
        "d_planted_arrival": w[("mean_planted_arrival", 1)] - w[("mean_planted_arrival", 0)],
        "d_planted_leaving": w[("mean_planted_leaving", 1)] - w[("mean_planted_leaving", 0)],
        "t_arr_med0": w[("median_t_arr_s", 0)],
        "t_arr_med1": w[("median_t_arr_s", 1)],
        "t_leave_med0": w[("median_t_leave_s", 0)],
        "t_leave_med1": w[("median_t_leave_s", 1)],
        "ev_per_visit0": w[("mean_events_per_visit", 0)],
        "ev_per_visit1": w[("mean_events_per_visit", 1)],
    }
)
d["len_bias"] = [
    sim.LENGTH_SLOPES[k]["current"] * x for (a, k), x in zip(d.index, d["dlen"])
]
t.to_csv(common.OUT / "describe_rows.csv", index=False)
d.to_csv(common.OUT / "describe_rows_diff.csv")
with pd.option_context("display.width", 250):
    print(d.round(3).to_string())
