"""D: poke summaries and example plots of long visits.

Reads tables/all_visits.parquet, tables/D_pokes_in_long_visits.parquet (raw
beam breaks, read_pokes.py) and per_epoch/*_trace.parquet. Writes
tables/D_long_visit_pokes.csv and plots/D_visit_*.png.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import PER_EPOCH, PLOTS, TABLES


def poke_summary(v: pd.DataFrame, pokes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (e, vis), p in pokes.groupby(["epoch_id", "visit"]):
        r = v[(v.epoch_id == e) & (v.visit == vis)].iloc[0]
        port_name = f"Poke{r.port + 1}"  # Poke1..Poke6 -> wells 0..5 (checked below)
        inside = p[(p.start_time >= r.arrival_time - 1e-6) & (p.start_time <= r.departure_time + 1e-6)]
        same = inside[inside.event_name == port_name].sort_values("start_time")
        other = inside[inside.event_name != port_name]
        gaps = (same.start_time.to_numpy()[1:] - same.end_time.to_numpy()[:-1]) if len(same) > 1 else np.array([0.0])
        beam_s = (same.end_time - same.start_time).sum()
        rows.append(dict(
            epoch_id=e, visit=vis, span=r.span, port=r.port, n_bouts_cache=r.n_physical_poke_bouts,
            n_bouts_dio=len(same), n_other_port_pokes=len(other),
            beam_broken_s=beam_s, beam_broken_frac=beam_s / r.span,
            max_gap_between_bouts_s=gaps.max(),
            last_poke_in_before_departure_s=r.departure_time - same.start_time.max() if len(same) else np.nan,
            last_bout_s=(same.end_time - same.start_time).iloc[-1] if len(same) else np.nan,
            longest_bout_s=(same.end_time - same.start_time).max() if len(same) else np.nan,
            first_dio_matches_arrival=bool(len(same)) and abs(same.start_time.iloc[0] - r.arrival_time) < 1e-3,
            last_dio_matches_departure=bool(len(same)) and abs(same.end_time.iloc[-1] - r.departure_time) < 1e-3,
            pokes_per_min=60 * len(same) / r.span,
        ))
    return pd.DataFrame(rows)


def plot_visit(v_row: pd.Series, trace: pd.DataFrame, pokes: pd.DataFrame, path) -> None:
    tr = trace[(trace.visit == v_row.visit) & trace.kind.isna()]
    ev = trace[(trace.visit == v_row.visit) & trace.kind.notna()]
    a0 = v_row.arrival_time
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 2, 1, 1]))
    x = tr.t_rel.to_numpy()
    for ax in axes[:2]:
        # excluded time and movement shading
        ex = tr.excluded.to_numpy()
        if ex.any():
            ax.fill_between(x, 0, 1, where=ex, color="red", alpha=0.2,
                            transform=ax.get_xaxis_transform(), label="excluded time")
        ax.axvspan(0, v_row.span, color="0.92", zorder=0)
    axes[0].scatter(x, tr.dist_proj, s=1, color="tab:blue", label="projected position")
    axes[0].scatter(x, tr.dist_head, s=1, color="tab:orange", alpha=0.5, label="head position")
    axes[0].axhline(10, color="k", ls=":", lw=1)
    axes[0].set_ylabel("distance from the\nvisit's well node (cm)")
    axes[0].set_yscale("symlog", linthresh=20)
    axes[0].legend(loc="upper right", fontsize=8, markerscale=6)
    axes[1].scatter(x, tr.speed, s=1, color="k")
    axes[1].axhline(4, color="tab:red", ls="--", lw=1)
    axes[1].set_yscale("symlog", linthresh=4)
    axes[1].set_ylabel("head speed (cm/s)\n(symlog; red = 4)")
    axes[2].scatter(x, tr.tslm, s=1, color="tab:green")
    axes[2].set_ylabel("time since last\nmovement (s)")
    for lim, c in [(7, "0.5"), (20, "0.3"), (60, "k")]:
        axes[2].axhline(lim, color=c, ls=":", lw=1)
    # pokes
    port_name = f"Poke{v_row.port + 1}"
    p = pokes[(pokes.epoch_id == v_row.epoch_id) & (pokes.visit == v_row.visit)]
    names = sorted(p.event_name.unique())
    for _, q in p.iterrows():
        yy = names.index(q.event_name)
        axes[3].plot([q.start_time - a0, q.end_time - a0], [yy, yy], lw=6,
                     color="tab:purple" if q.event_name == port_name else "tab:gray",
                     solid_capstyle="butt")
    for kind, c, y in [("nl_swr", "tab:blue", -1.0), ("nl_noswr", "tab:red", -1.5), ("swr", "k", -2.0)]:
        tt = ev.loc[ev.kind == kind, "t"].to_numpy() - a0
        axes[3].plot(tt, np.full(len(tt), y), "|", color=c, ms=8)
    axes[3].set_yticks([*range(len(names)), -1.0, -1.5, -2.0],
                       [*names, "NL+SWR", "NL no SWR", "SWR"], fontsize=8)
    axes[3].set_ylim(-2.5, len(names) - 0.3)
    axes[3].set_xlabel("time from arrival (s); grey band = the visit (arrival to final poke-out)")
    fig.suptitle(
        f"{v_row.epoch_id} visit {v_row.visit} (of {v_row.n_visits_epoch}): span {v_row.span:.1f} s, "
        f"well {v_row.port}, {'rewarded' if v_row.is_reward else 'omission'}, "
        f"{v_row.n_physical_poke_bouts} bouts, class {v_row['class']}\n"
        f"immobile {100 * v_row.immobile_frac:.0f} %, longest immobile {v_row.longest_immobile_run_s:.0f} s, "
        f"time left in epoch after {v_row.time_left_after_s:.0f} s",
        fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    v = pd.read_parquet(TABLES / "all_visits.parquet")
    pokes = pd.read_parquet(TABLES / "D_pokes_in_long_visits.parquet")
    ps = poke_summary(v, pokes)
    ps.to_csv(TABLES / "D_long_visit_pokes.csv", index=False)
    lv = v[v.span > 20].sort_values("span", ascending=False)
    # all over 60 s plus up to 2 per class among 20-60 s (fixed seed)
    rng = np.random.default_rng(20261203)
    chosen = list(lv[lv.span > 60].index)
    mid = lv[(lv.span <= 60)]
    for cls, g in mid.groupby("class"):
        chosen += list(rng.choice(g.index, size=min(2, len(g)), replace=False))
    for i in chosen:
        r = v.loc[i]
        trace = pd.read_parquet(PER_EPOCH / f"{r.epoch_id}_trace.parquet")
        plot_visit(r, trace, pokes, PLOTS / f"D_visit_{r.span:07.1f}s_{r.epoch_id}_v{r.visit}.png")
    print(len(chosen), "plots")


if __name__ == "__main__":
    main()
