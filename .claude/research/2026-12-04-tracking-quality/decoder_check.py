"""Poke-independent check: decoder vs tracked position during immobile in-visit analyzed time.

Per 2 ms bin of the decode frame (read through analyzed_time.read_dot_with_swr_source): Local_prob
(acausal probability of the Local state, whose likelihood is evaluated at the TRACKED position) and
|ahead_behind_distance| (track-graph distance between the MAP of the conditional non-local posterior
and the tracked position; nonlocal_events.py:get_data_over_time, posterior_analysis.get_posterior_stats).
Classes of time: inside a lost stretch in B, inside a lost stretch not in B by duration bin,
ordinary (> 2 s from any lost stretch and camera gap). Bins restricted to analyzed, speed < 4 cm/s,
inside a well visit. Writes tables/opt_decoder_check.csv. Usage: python decoder_check.py [N_WORKERS]
"""

import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from common import TABLES, cohort, dot_path
from rule_v2 import FIRST_EXPOSURE, in_intervals

from continuum_swr_replay.analysis.event_definition.analyzed_time import read_dot_with_swr_source
from continuum_swr_replay.analysis.event_tables.prepare_data import cached_port_experiences

BINS = [0, 0.2, 0.5, 1, 2, 5, np.inf]
BLAB = ["<0.2", "0.2-0.5", "0.5-1", "1-2", "2-5", ">=5"]


def run(e):
    st = pd.read_parquet(TABLES / "opt_stretches.parquet")
    st = st[st.epoch_id == e]
    a = pd.read_parquet(TABLES / "v2_intervals.parquet")
    a = a[(a.epoch_id == e) & (a.cond == "A")]
    f = read_dot_with_swr_source(dot_path(e))
    t = f.index.to_numpy(float)
    pe = cached_port_experiences(e)
    ar, de = pe.arrival_time.to_numpy(float), pe.departure_time.to_numpy(float)
    vi = np.searchsorted(ar, t, side="right") - 1
    inv = (vi >= 0) & (t < de[np.clip(vi, 0, None)])
    keep = ~f.in_excluded_time.to_numpy(bool) & (f.head_speed.to_numpy() < 4) & inv
    lp = f.Local_prob.to_numpy()
    dist = np.abs(f.ahead_behind_distance.to_numpy())
    inb = st.b1 | st.b2
    cls = np.full(len(t), "", object)
    near = in_intervals(t, np.r_[st.start_s.to_numpy(), a.start_s.to_numpy()] - 2,
                        np.r_[st.end_s.to_numpy(), a.end_s.to_numpy()] + 2)
    cls[~near] = "ordinary"
    for lab in BLAB:
        g = st[~inb & (pd.cut(st.duration_s, BINS, labels=BLAB, right=False) == lab)]
        cls[in_intervals(t, g.start_s.to_numpy(), g.end_s.to_numpy())] = f"notB {lab}"
    g = st[inb]
    cls[in_intervals(t, g.start_s.to_numpy(), g.end_s.to_numpy())] = "B"
    m = keep & (cls != "")
    return pd.DataFrame(dict(epoch_id=e, cls=cls[m], local=lp[m], dist=dist[m]))


if __name__ == "__main__":
    ids = [e for e in cohort().epoch_id if e not in FIRST_EXPOSURE]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        parts = p.map(run, ids)
    d = pd.concat(parts)
    # ordinary time is large: summarize directly
    out = d.groupby("cls").agg(seconds=("local", lambda x: len(x) * 0.002), n_epochs=("epoch_id", "nunique"),
                               local_share=("local", lambda x: float((x > 0.5).mean())),
                               local_mean=("local", "mean"), dist_median=("dist", "median"),
                               dist_p75=("dist", lambda x: x.quantile(0.75)),
                               share_dist_gt_20=("dist", lambda x: float((x > 20).mean())))
    out.to_csv(TABLES / "opt_decoder_check.csv", float_format="%.4g")
    print(out.round(3).to_string())
