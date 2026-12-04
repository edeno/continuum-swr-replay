"""Turned-around beam breaks over the cohort, and what ignoring them would change.

Reads tables/bouts_classified.parquet (classify.py; ``turned_around`` is the final rule)
and tables/samples_all.parquet (geometry.py), the visits
(long-visits all_visits.parquet) and the canonical event table (paths.table_path,
read-only). Every number is a diagnostic.

Item 3 (how many, where, when):
  tables/C3_by_animal.csv, C3_by_day.csv, C3_by_well.csv, C3_by_visit_span.csv,
  C3_by_outcome.csv, C3_time_since_arrival.csv; plots/C3_*.png.
Item 4 (what the visit builder would change if it ignored flagged bouts):
  The visits are rebuilt with the project's rule (consecutive bouts at one port form a
  visit; arrival = first bout's start, departure = last bout's end) from the bouts with
  the flagged ones removed. tables/C4_visit_changes.parquet (one row per old visit),
  C4_summary.csv, C4_events_in_removed_time.csv, C4_long_sits.csv.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from continuum_swr_replay.decoding.identifiers import format_epoch_identifier
from continuum_swr_replay.paths import table_path

HERE = Path(__file__).resolve().parent
T, P = HERE / "tables", HERE / "plots"
LV = Path("/cumulus/edeno/continuum-swr-replay-long-visits/.claude/research/2026-12-03-long-visits")
DT = 0.02  # s per stored sample
DIST_THR, ANGLE_THR = 12.0, 90.0


def collapse(b: pd.DataFrame) -> pd.DataFrame:
    """Visits from bouts (sorted by start): runs of consecutive bouts at one port."""
    b = b.sort_values("start_time")
    vid = np.r_[0, np.cumsum(b.port.to_numpy()[1:] != b.port.to_numpy()[:-1])]
    return b.assign(new_visit=vid).groupby("new_visit").agg(
        port=("port", "first"), arrival=("start_time", "first"), departure=("end_time", "last"),
        n_bouts=("port", "size"), old_visits=("visit", lambda x: tuple(sorted(set(x)))))


def intervals_minus(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Set difference of two sorted, disjoint interval lists (n, 2)."""
    out = []
    j = 0
    for s, e in a:
        cur = s
        while j < len(b) and b[j, 1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k, 0] < e:
            if b[k, 0] > cur:
                out.append((cur, b[k, 0]))
            cur = max(cur, b[k, 1])
            k += 1
        if cur < e:
            out.append((cur, e))
    return np.array(out).reshape(-1, 2)


def in_intervals(t: np.ndarray, iv: np.ndarray) -> np.ndarray:
    if not len(iv):
        return np.zeros(len(t), bool)
    i = np.searchsorted(iv[:, 0], t, side="right") - 1
    return (i >= 0) & (t < iv[np.clip(i, 0, None), 1])


def main():
    b = pd.read_parquet(T / "bouts_classified.parquet")
    s = pd.read_parquet(T / "samples_all.parquet", columns=["epoch_id", "bout_idx", "time", "dist_port",
                                                           "abs_angle_deg", "animal", "port"])
    v = pd.read_parquet(LV / "tables/all_visits.parquet")
    b = b.merge(v[["epoch_id", "visit", "span"]], on=["epoch_id", "visit"], how="left", validate="many_to_one")
    # per-sample geometry (20 ms), outside bouts whose position is interpolated
    s = s.merge(b[["epoch_id", "bout_idx", "interpolated"]], on=["epoch_id", "bout_idx"], validate="many_to_one")
    s["ta"] = (s.dist_port > DIST_THR) & (s.abs_angle_deg > ANGLE_THR) & ~s.interpolated
    s["day"] = s.epoch_id.str[:-10]
    fl = b[b.turned_around]

    # ---- item 3
    def summ(g, sg):
        return pd.Series(dict(
            bouts=len(g), flagged_bouts=int(g.turned_around.sum()),
            beam_s=g.dur.sum(), flagged_beam_s=g.dur[g.turned_around].sum(),
            sample_beam_s=len(sg) * DT, sample_ta_s=sg.ta.sum() * DT,
            visits=g.groupby(["epoch_id", "visit"]).ngroups,
            visits_with_flag=g[g.turned_around].groupby(["epoch_id", "visit"]).ngroups))

    for key, name in [(["animal"], "by_animal"), (["day"], "by_day"), (["animal", "port"], "by_well")]:
        sg = dict(list(s.groupby(key)))
        out = pd.DataFrame({k: summ(g, sg.get(k, s.iloc[:0])) for k, g in b.groupby(key)}).T
        out.index = ["_".join(map(str, k)) if isinstance(k, tuple) else str(k) for k in out.index]
        out.loc["ALL"] = summ(b, s)
        out["pct_bouts"] = 100 * out.flagged_bouts / out.bouts
        out["pct_beam_s"] = 100 * out.flagged_beam_s / out.beam_s
        out.round(3).to_csv(T / f"C3_{name}.csv")
        if name == "by_animal":
            print(out.round(2).to_string())
    span_bins = [0, 5, 10, 20, 60, 300, 1e4]
    vv = b.groupby(["epoch_id", "visit"]).agg(span=("span", "first"), flagged=("turned_around", "any"),
                                               is_reward=("is_reward", "first"),
                                               flagged_s=("dur", lambda x: x[b.loc[x.index, "turned_around"]].sum()))
    bs = vv.groupby(pd.cut(vv.span, span_bins)).agg(visits=("flagged", "size"), with_flag=("flagged", "sum"),
                                                     flagged_s=("flagged_s", "sum"))
    bs["pct"] = 100 * bs.with_flag / bs.visits
    bs.to_csv(T / "C3_by_visit_span.csv")
    print(bs.round(2).to_string())
    bo = vv.groupby("is_reward").agg(visits=("flagged", "size"), with_flag=("flagged", "sum"))
    bo["pct"] = 100 * bo.with_flag / bo.visits
    bo.to_csv(T / "C3_by_outcome.csv")
    print(bo.round(2).to_string())
    tsa = fl.t_since_arrival.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    first_bout = (fl.bout_in_visit == 0).sum()
    last_bout = (fl.bout_in_visit == fl.n_bouts_visit - 1).sum()
    ts = pd.concat([tsa, pd.Series(dict(flagged_first_bout=first_bout, flagged_last_bout=last_bout))])
    ts.to_csv(T / "C3_time_since_arrival.csv")
    print(ts.round(2).to_string())

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(fl.t_since_arrival.clip(upper=60), np.arange(0, 61, 1), color="C3")
    ax[0].set_xlabel("flagged bout start, s since visit arrival (clipped at 60)")
    ax[0].set_ylabel("flagged bouts")
    ax[1].bar(range(len(bs)), bs.pct, color="C3")
    ax[1].set_xticks(range(len(bs)), [str(i) for i in bs.index], rotation=30)
    ax[1].set_xlabel("visit span (s)")
    ax[1].set_ylabel("% of visits with a flagged bout")
    for i, (n, w) in enumerate(zip(bs.visits, bs.with_flag)):
        ax[1].text(i, bs.pct.iloc[i], f"{int(w)}/{int(n)}", ha="center", va="bottom", fontsize=7)
    byday = pd.read_csv(T / "C3_by_day.csv", index_col=0).drop("ALL")
    ax[2].bar(range(len(byday)), byday.flagged_bouts, color="C3")
    ax[2].set_xticks(range(len(byday)), byday.index, rotation=90, fontsize=6)
    ax[2].set_ylabel("flagged bouts per day")
    fig.tight_layout()
    fig.savefig(P / "C3_when_where.png", dpi=110)
    plt.close(fig)

    # ---- item 4
    ev = pd.read_parquet(table_path("event_table"), columns=["animal", "epoch", "session_date", "event_id",
                                                             "event_start_s", "is_swr", "visit_context"])
    ev["epoch_id"] = [format_epoch_identifier(f"{a}{d}_.nwb", e, "HPC") for a, d, e in
                      zip(ev.animal, ev.session_date.astype(str).str.replace("-", ""), ev.epoch)]
    assert set(ev.epoch_id) <= set(b.epoch_id), set(ev.epoch_id) - set(b.epoch_id)
    ev_sel = ev[ev.visit_context.isin(["in_visit", "spans_visit_end"])]
    rows, ev_rows, iv_rows = [], [], []
    for e, g in b.groupby("epoch_id"):
        g = g.sort_values("start_time")
        old = g.groupby("visit").agg(port=("port", "first"), arrival=("start_time", "first"),
                                     departure=("end_time", "last"))
        # sanity: the bouts reproduce the cached visits
        ve = v[v.epoch_id == e].set_index("visit")
        assert np.allclose(old.arrival, ve.arrival_time.loc[old.index]), e
        new = collapse(g[~g.turned_around])
        old_iv = old[["arrival", "departure"]].to_numpy()
        new_iv = new[["arrival", "departure"]].to_numpy()
        removed = intervals_minus(old_iv, new_iv)
        added = intervals_minus(new_iv, old_iv)
        for r in removed:
            iv_rows.append(dict(epoch_id=e, start=r[0], end=r[1], kind="removed"))
        for r in added:
            iv_rows.append(dict(epoch_id=e, start=r[0], end=r[1], kind="added"))
        # per old visit: its fate
        for ov, r in old.iterrows():
            gb = g[g.visit == ov]
            kept = gb[~gb.turned_around]
            nv = new[new.old_visits.apply(lambda x: ov in x)]
            rows.append(dict(
                epoch_id=e, visit=ov, port=r.port, arrival=r.arrival, departure=r.departure,
                span=r.departure - r.arrival, n_bouts=len(gb), n_flagged=int(gb.turned_around.sum()),
                first_flagged=bool(gb.turned_around.iloc[0]), last_flagged=bool(gb.turned_around.iloc[-1]),
                all_flagged=bool(gb.turned_around.all()),
                new_arrival=kept.start_time.iloc[0] if len(kept) else np.nan,
                new_departure=kept.end_time.iloc[-1] if len(kept) else np.nan,
                merged_into=len(nv) == 1 and len(nv.old_visits.iloc[0]) > 1,
                is_reward=bool(ve.is_reward.loc[ov]), reward_on_time=ve.reward_on_time.loc[ov]))
        et = ev_sel[ev_sel.epoch_id == e]
        t = et.event_start_s.to_numpy()
        for kind, iv in (("removed", removed), ("added", added)):
            m = in_intervals(t, iv)
            ev_rows.append(dict(epoch_id=e, kind=kind, seconds=float((iv[:, 1] - iv[:, 0]).sum()) if len(iv) else 0.0,
                                n_events=int(m.sum()), n_swr=int((m & et.is_swr.to_numpy()).sum()),
                                n_noswr=int((m & ~et.is_swr.to_numpy()).sum())))
        # events not yet in a visit that a merge would put in one
        if len(added):
            eo = ev[(ev.epoch_id == e) & ~ev.visit_context.isin(["in_visit", "spans_visit_end"])]
            m = in_intervals(eo.event_start_s.to_numpy(), added)
            ev_rows[-1]["n_events_now_out_of_visit_added"] = int(m.sum())
        old_total = float((old_iv[:, 1] - old_iv[:, 0]).sum())
        new_total = float((new_iv[:, 1] - new_iv[:, 0]).sum())
        ev_rows.append(dict(epoch_id=e, kind="totals", seconds=old_total, new_seconds=new_total,
                            n_events=len(et), n_swr=int(et.is_swr.sum()), n_noswr=int((~et.is_swr).sum()),
                            n_old_visits=len(old), n_new_visits=len(new)))
    vc = pd.DataFrame(rows)
    vc["animal"] = vc.epoch_id.str.extract(r"^([a-z]+(?:16)?)")[0]
    vc["end_earlier_s"] = np.where(vc.last_flagged & ~vc.all_flagged, vc.departure - vc.new_departure, 0.0)
    vc["start_later_s"] = np.where(vc.first_flagged & ~vc.all_flagged, vc.new_arrival - vc.arrival, 0.0)
    vc.to_parquet(T / "C4_visit_changes.parquet")
    pd.DataFrame(iv_rows).to_csv(T / "C4_changed_intervals.csv", index=False)
    er = pd.DataFrame(ev_rows)
    er.to_csv(T / "C4_events_by_epoch.csv", index=False)
    evsum = er.groupby("kind")[["seconds", "n_events", "n_swr", "n_noswr"]].sum()
    if "new_seconds" in er:
        evsum.loc["totals", "new_seconds"] = er.new_seconds.sum()
        evsum.loc["totals", "n_old_visits"] = er.n_old_visits.sum()
        evsum.loc["totals", "n_new_visits"] = er.n_new_visits.sum()
    if "n_events_now_out_of_visit_added" in er:
        evsum.loc["added", "n_events_now_out_of_visit"] = er.n_events_now_out_of_visit_added.sum()
    evsum.to_csv(T / "C4_events_in_removed_time.csv")
    print(evsum.round(1).to_string())

    summ4 = {}
    for name, sub in [("all", vc), ("span>20", vc[vc.span > 20]), ("span>60", vc[vc.span > 60]),
                      ("span>300", vc[vc.span > 300])]:
        ee = sub.end_earlier_s[sub.end_earlier_s > 0]
        summ4[name] = dict(
            visits=len(sub), with_flag=int((sub.n_flagged > 0).sum()),
            end_is_flagged=int((sub.last_flagged & ~sub.all_flagged).sum()),
            end_earlier_s_total=ee.sum(), end_earlier_s_median=ee.median(), end_earlier_s_p90=ee.quantile(0.9),
            end_earlier_s_max=ee.max(),
            start_is_flagged=int((sub.first_flagged & ~sub.all_flagged).sum()),
            start_later_s_total=sub.start_later_s.sum(),
            all_bouts_flagged=int(sub.all_flagged.sum()), merged=int(sub.merged_into.sum()))
    summ4 = pd.DataFrame(summ4).T
    summ4.to_csv(T / "C4_summary.csv")
    print(summ4.round(2).to_string())
    print(vc[vc.all_flagged].to_string())

    # long sits: visits over 60 s, beam-broken seconds by class (per sample)
    s2 = s.merge(b[["epoch_id", "bout_idx", "visit", "span", "turned_around"]], on=["epoch_id", "bout_idx"],
                 validate="many_to_one")
    ls = s2[s2.span > 60].groupby(["epoch_id", "visit"]).agg(
        span=("span", "first"), beam_s=("ta", lambda x: len(x) * DT), ta_sample_s=("ta", lambda x: x.sum() * DT),
        flagged_bout_s=("turned_around", lambda x: x.sum() * DT),
        near_port_s=("dist_port", lambda x: (x <= DIST_THR).sum() * DT),
        far_not_reversed_s=("dist_port", lambda x: 0.0))
    far = s2[(s2.span > 60) & (s2.dist_port > DIST_THR) & (s2.abs_angle_deg <= ANGLE_THR)]
    ls["far_not_reversed_s"] = far.groupby(["epoch_id", "visit"]).size().reindex(ls.index, fill_value=0) * DT
    ls.sort_values("span").to_csv(T / "C4_long_sits.csv")
    print(ls.round(1).to_string())
    print("long sits totals", ls.sum().round(1).to_dict())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ee = vc.end_earlier_s[vc.end_earlier_s > 0]
    ax[0].hist(np.log10(ee), 40, color="C3")
    ax[0].set_xlabel("log10 s the visit would end earlier")
    ax[0].set_ylabel("visits")
    ax[0].set_title(f"{len(ee)} visits end on a flagged bout")
    ax[1].scatter(vc.span[ee.index], ee, s=8, color="C3")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("visit span now (s)")
    ax[1].set_ylabel("s earlier")
    fig.tight_layout()
    fig.savefig(P / "C4_end_earlier.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
