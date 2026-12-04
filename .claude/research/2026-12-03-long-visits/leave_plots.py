"""Q5: is the cut real? A rule-based judgment for every touched visit and compact plots.

Judgment of each leave run (per T), from leave/*_touched.parquet diagnostics
and the raw pokes (thresholds set after looking at the plots):
- tracking: the projected position is already beyond 10 cm at the first
  poke-in (the animal cannot poke from there), or it jumps at the run's onset
  (step speed between consecutive 2 ms samples > 300 cm/s, -0.25 s to +0.5 s);
- away_beam: the beam of the visit's port is broken for > 0.1 s while the
  projected position is beyond 10 cm, and the animal then leaves from there:
  either the position is wrong or the beam is broken by something other than
  the nose (unclear without video);
- posture: the run never goes beyond 20 cm of the well node (standing or
  leaning beside the well);
- departure: otherwise.
Plots (T = 2, variant a): every touched visit with original span < 10 s and a
seeded sample of 20 longer ones. Writes tables/leave/5_*.csv and plots/leave/*.png.
"""

from __future__ import annotations

import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import OUT, PLOTS, TABLES, dot_path

from continuum_swr_replay.analysis.event_tables.prepare_data import behavioral_context_cache_path

LT = TABLES / "leave"
LP = PLOTS / "leave"
LP.mkdir(exist_ok=True)


def poke_overlap(x: pd.DataFrame) -> pd.Series:
    """Seconds of the run during which the visit's port beam is broken."""
    out = pd.Series(0.0, index=x.index)
    for nwb, g in x.groupby(x.epoch_id.str.split("_").str[0]):
        dio = pd.read_parquet(OUT / "dio" / f"{nwb}_pokes.parquet")
        dio["port"] = dio.event_name.str[4:].astype(int) - 1
        for i, r in g.iterrows():
            b = dio[dio.port == r.port]
            r0, r1 = r.run_start, r.run_start + r.run_s
            out[i] = (np.minimum(b.end_time, r1) - np.maximum(b.start_time, r0)).clip(lower=0).sum()
    return out


def judge(x: pd.DataFrame) -> pd.Series:
    tracking = (x.dist_at_arrival > 10) | (x.run_onset_max_proj_step_speed > 300)
    away_beam = x.run_poke_overlap_s > 0.1
    posture = x.run_max_proj <= 20
    return pd.Series(np.select([tracking, away_beam, posture], ["tracking", "away_beam", "posture"], "departure"),
                     index=x.index)


def plot(r: pd.Series, dio: pd.DataFrame, path) -> None:
    frame = pd.read_pickle(dot_path(r.epoch_id))
    with behavioral_context_cache_path({"session_id": r.epoch_id}).open("rb") as f:
        g = pickle.load(f)["track_graph"]
    wx, wy = g.nodes[int(r.port)]["pos"]
    w = frame.loc[r.arrival - 5: r.departure + 5]
    x = w.index.to_numpy() - r.arrival
    fig, ax = plt.subplots(3, 1, figsize=(10, 6), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.2, 0.8]))
    ax[0].scatter(x, np.hypot(w.projected_x_position - wx, w.projected_y_position - wy), s=1, c="tab:blue", label="projected")
    ax[0].scatter(x, np.hypot(w.head_position_x - wx, w.head_position_y - wy), s=1, c="tab:orange", alpha=0.5, label="head")
    ax[0].axhline(10, color="k", ls=":", lw=1)
    ax[0].set_ylabel("distance from\nwell node (cm)")
    ax[0].legend(fontsize=7, markerscale=6, loc="upper left")
    a2 = ax[0].twinx()
    a2.scatter(x, w.track_segment_id, s=0.5, c="0.6")
    a2.set_ylabel("track segment (grey)", fontsize=7)
    ax[1].scatter(x, w.head_speed, s=1, c="k")
    ax[1].axhline(4, color="tab:red", ls="--", lw=1)
    ax[1].set_yscale("symlog", linthresh=4)
    ax[1].set_ylabel("head speed\n(cm/s, symlog)")
    b = dio[(dio.port == r.port) & (dio.end_time >= r.arrival - 5) & (dio.start_time <= r.departure + 5)]
    for _, q in b.iterrows():
        ax[2].plot([q.start_time - r.arrival, q.end_time - r.arrival], [0, 0], lw=8, c="tab:purple", solid_capstyle="butt")
    ax[2].set_yticks([])
    ax[2].set_ylabel(f"Poke{int(r.port) + 1}")
    for a_ in ax:
        a_.axvspan(0, r.span, color="0.93", zorder=0)
        a_.axvline(r.new_end - r.arrival, color="tab:green", lw=1.5)
        a_.axvline(r.run_start_rel, color="tab:red", lw=1, ls="--")
    ax[2].set_xlabel("time from arrival (s); grey = old visit; green = new end (a); red dashed = run start (b)")
    fig.suptitle(f"{r.epoch_id} visit {r.visit}: span {r.span:.1f} s -> {r.new_span:.1f} s; run {r.run_s:.1f} s, "
                 f"max {r.run_max_proj:.0f} cm; onset jump {r.run_onset_max_proj_step_speed:.0f} cm/s; "
                 f"head excess {r.run_head_excess:.1f} cm; rule judgment: {r.judgment}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    tv = pd.read_csv(LT / "touched_visits.csv")
    tv["run_poke_overlap_s"] = poke_overlap(tv)
    tv["judgment"] = judge(tv)
    tv.to_csv(LT / "touched_visits.csv", index=False)
    a = tv[tv.variant == "a"]
    a.groupby(["T", "judgment"]).size().unstack().to_csv(LT / "5_judgment_by_T.csv")
    a.groupby(["T", "span_bin", "judgment"]).size().unstack().to_csv(LT / "5_judgment_by_T_and_span.csv")
    # visits touched at T=1 but not T=2, and at T=2 but not T=5
    key = ["epoch_id", "visit"]
    s = {T: set(map(tuple, a[a["T"] == T][key].to_numpy())) for T in (1.0, 2.0, 5.0)}
    only = []
    for lo_, hi_ in ((1.0, 2.0), (2.0, 5.0)):
        ids = s[lo_] - s[hi_]
        x = a[(a["T"] == lo_)].set_index(key).loc[list(ids)] if ids else a.iloc[:0]
        only.append(x.judgment.value_counts().rename(f"touched_at_T{int(lo_)}_not_T{int(hi_)}"))
    pd.concat(only, axis=1).fillna(0).astype(int).to_csv(LT / "5_judgment_of_marginal_visits.csv")
    p = a[a["T"] == 2.0]
    chosen = pd.concat([p[p.span < 10], p[p.span >= 10].sample(20, random_state=20261203)])
    chosen[["epoch_id", "visit", "span", "new_span", "run_s", "run_max_proj", "run_onset_max_proj_step_speed",
            "run_head_excess", "run_median_head_speed", "run_poke_overlap_s", "run_before_first_poke_out", "dist_at_arrival",
            "judgment"]].to_csv(LT / "5_plotted_visits.csv", index=False)
    for _, r in chosen.iterrows():
        nwb = r.epoch_id.split("_")[0]
        dio = pd.read_parquet(OUT / "dio" / f"{nwb}_pokes.parquet")
        dio["port"] = dio.event_name.str[4:].astype(int) - 1
        plot(r, dio, LP / f"cut_{r.span:06.1f}s_{r.epoch_id}_v{r.visit}_{r.judgment}.png")
    print(a.groupby(["T", "judgment"]).size().unstack())
    print(len(chosen), "plots")


if __name__ == "__main__":
    main()
