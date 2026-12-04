"""How much flagged time there is, and what it touches downstream (read-only).

Inputs: tables/intervals.parquet (intervals.py), per_epoch/*_state.parquet (the 2 ms
decode grid decimated to 20 ms: analyzed = outside excluded time, immobile = speed
< 4 cm/s, moving, in a well visit), per_epoch/*_visits.parquet, and the canonical
event table (replay_content/event_table.parquet).

The union mask is the signatures in UNION (set from the video check, REPORT.md).
Per epoch and signature (and for the union): flagged seconds, split into excluded /
analyzed, analyzed immobile in-visit, analyzed moving, analyzed immobile anywhere.
Events: a non-local event is "in flagged time" when its start lies in a flagged
interval; "inside" when the whole event does. Expected counts: per epoch, the
epoch's events times the flagged share of its analyzed immobile time (every event
in the table is immobile and analyzed by the event rule), summed over epochs; the
same within well visits (events that start in a visit against analyzed immobile
in-visit time). Poisson tail probability of the observed count given the expected.

Writes tables/agg_*.csv. Usage: python aggregate.py
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd
from common import PER_EPOCH, TABLES, cohort, event_table
from scipy.stats import poisson

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT

# signatures the video check supports (REPORT.md); raw-LED ones only outside the 17 source-mismatch epochs
UNION = ["interpolated_gap_long", "first_poke_far", "raw_step", "fast", "frozen_accepted", "camera_gap"]
DT = 0.02  # state table step (s)


def in_intervals(t: np.ndarray, s: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Boolean: t inside any [s, e) (intervals may overlap)."""
    if len(s) == 0:
        return np.zeros(len(t), bool)
    o = np.argsort(s)
    s, e = s[o], np.maximum.accumulate(e[o])
    i = np.searchsorted(s, t, side="right") - 1
    return (i >= 0) & (t < e[np.clip(i, 0, None)])


def main() -> None:
    iv = pd.read_parquet(TABLES / "intervals.parquet")
    iv = iv[~(iv.raw_based & iv.in_source_mismatch_epoch)]
    coh = cohort()
    ev = event_table()
    ev["epoch_id"] = ev.animal + ev.session_date.astype(str) + "_" + ev.epoch + "_HPC"
    assert set(ev.epoch_id) <= set(coh.epoch_id), set(ev.epoch_id) - set(coh.epoch_id)
    sigs = sorted(iv.signature.unique()) + ["union"]
    rows, ev_rows = [], []
    for c in coh.itertuples():
        st = pd.read_parquet(PER_EPOCH / f"{c.epoch_id}_state.parquet")
        t = st.t.to_numpy()
        a, im, mv, vis = (st[k].to_numpy(bool) for k in ("analyzed", "immobile", "moving", "in_visit"))
        e = ev[ev.epoch_id == c.epoch_id]
        es, ee = e.event_start_s.to_numpy(), e.event_end_s.to_numpy()
        e_vis = e.visit_context.isin(STARTS_IN_WELL_VISIT).to_numpy()
        e_swr = e.is_swr.to_numpy(bool)
        base = dict(epoch_id=c.epoch_id, animal=c.animal, date=c.date, epoch=c.epoch,
                    total_s=len(t) * DT, analyzed_s=a.sum() * DT, excluded_s=(~a).sum() * DT,
                    an_immobile_s=(a & im).sum() * DT, an_immobile_visit_s=(a & im & vis).sum() * DT,
                    an_moving_s=(a & mv).sum() * DT, n_events=len(e), n_events_visit=int(e_vis.sum()))
        for sig in sigs:
            g = iv[(iv.epoch_id == c.epoch_id) & (iv.signature.isin(UNION) if sig == "union" else
                                                   iv.signature.eq(sig))]
            s_, e_ = g.start_s.to_numpy(), g.end_s.to_numpy()
            f = in_intervals(t, s_, e_)
            fs = in_intervals(es, s_, e_)
            # whole event inside: start and end in the same interval (approximately: both inside the union)
            fi = fs & in_intervals(ee - 1e-6, s_, e_)
            r = dict(base, signature=sig, flagged_s=f.sum() * DT, flagged_excluded_s=(f & ~a).sum() * DT,
                     flagged_analyzed_s=(f & a).sum() * DT, flagged_an_immobile_s=(f & a & im).sum() * DT,
                     flagged_an_immobile_visit_s=(f & a & im & vis).sum() * DT,
                     flagged_an_moving_s=(f & a & mv).sum() * DT, flagged_immobile_s=(f & im).sum() * DT,
                     n_ev_start_flagged=int(fs.sum()), n_ev_inside_flagged=int(fi.sum()),
                     n_ev_start_flagged_swr=int((fs & e_swr).sum()), n_ev_start_flagged_noswr=int((fs & ~e_swr).sum()),
                     n_ev_visit_start_flagged=int((fs & e_vis).sum()),
                     n_ev_visit_start_flagged_swr=int((fs & e_vis & e_swr).sum()),
                     n_ev_visit_start_flagged_noswr=int((fs & e_vis & ~e_swr).sum()),
                     n_ev_swr=int(e_swr.sum()), n_ev_noswr=int((~e_swr).sum()),
                     n_ev_visit_swr=int((e_vis & e_swr).sum()), n_ev_visit_noswr=int((e_vis & ~e_swr).sum()))
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "agg_by_epoch_signature.csv", index=False, float_format="%.4f")

    # expected events per epoch (flagged share of analyzed immobile time), then summed
    sh = df.flagged_an_immobile_s / df.an_immobile_s.where(df.an_immobile_s > 0)
    shv = df.flagged_an_immobile_visit_s / df.an_immobile_visit_s.where(df.an_immobile_visit_s > 0)
    for k in ("swr", "noswr"):
        df[f"exp_{k}"] = sh.fillna(0) * df[f"n_ev_{k}"]
        df[f"exp_visit_{k}"] = shv.fillna(0) * df[f"n_ev_visit_{k}"]

    def summarize(g: pd.DataFrame) -> pd.Series:
        out = {}
        for col in ("total_s", "analyzed_s", "an_immobile_s", "an_immobile_visit_s", "an_moving_s",
                    "flagged_s", "flagged_excluded_s", "flagged_analyzed_s", "flagged_an_immobile_s",
                    "flagged_an_immobile_visit_s", "flagged_an_moving_s", "flagged_immobile_s"):
            out[col] = g[col].sum()
        out["share_analyzed"] = out["flagged_analyzed_s"] / out["analyzed_s"]
        out["share_immobile_visit"] = out["flagged_an_immobile_visit_s"] / out["an_immobile_visit_s"]
        out["share_moving"] = out["flagged_an_moving_s"] / out["an_moving_s"]
        out["share_flagged_excluded"] = out["flagged_excluded_s"] / out["flagged_s"] if out["flagged_s"] else np.nan
        out["share_flagged_immobile"] = out["flagged_immobile_s"] / out["flagged_s"] if out["flagged_s"] else np.nan
        out["base_share_immobile"] = (g.an_immobile_s.sum()) / g.analyzed_s.sum()
        for k in ("swr", "noswr"):
            o, x = g[f"n_ev_start_flagged_{k}"].sum(), g[f"exp_{k}"].sum()
            out[f"ev_{k}_obs"], out[f"ev_{k}_exp"] = o, x
            out[f"ev_{k}_ratio"] = o / x if x else np.nan
            out[f"ev_{k}_p_excess"] = poisson.sf(o - 1, x) if x else np.nan
            o, x = g[f"n_ev_visit_start_flagged_{k}"].sum(), g[f"exp_visit_{k}"].sum()
            out[f"ev_visit_{k}_obs"], out[f"ev_visit_{k}_exp"] = o, x
            out[f"ev_visit_{k}_ratio"] = o / x if x else np.nan
            out[f"ev_visit_{k}_p_excess"] = poisson.sf(o - 1, x) if x else np.nan
        out["n_ev_inside_flagged"] = g.n_ev_inside_flagged.sum()
        out["n_events"] = g.n_events.sum()
        out["n_epochs_flagged"] = int((g.flagged_s > 0).sum())
        return pd.Series(out)

    by_sig = df.groupby("signature").apply(summarize, include_groups=False)
    by_sig.to_csv(TABLES / "agg_by_signature.csv", float_format="%.5g")
    u = df[df.signature == "union"]
    by_animal = u.groupby("animal").apply(summarize, include_groups=False)
    by_animal.loc["all"] = summarize(u)
    by_animal.to_csv(TABLES / "agg_union_by_animal.csv", float_format="%.5g")
    u.groupby(["animal", "date"]).apply(summarize, include_groups=False).to_csv(
        TABLES / "agg_union_by_day.csv", float_format="%.5g")
    sig_animal = df.groupby(["signature", "animal"]).apply(summarize, include_groups=False)
    sig_animal.to_csv(TABLES / "agg_by_signature_animal.csv", float_format="%.5g")
    ue = u.assign(share_analyzed=u.flagged_analyzed_s / u.analyzed_s).sort_values("flagged_analyzed_s",
                                                                                     ascending=False)
    ue.to_csv(TABLES / "agg_union_by_epoch.csv", index=False, float_format="%.4f")
    # concentration
    x = np.sort(u.flagged_analyzed_s.to_numpy())[::-1]
    cum = np.cumsum(x) / x.sum()
    conc = dict(n_epochs=len(x), n_epochs_flagged=int((x > 0).sum()),
                share_top5=cum[4], share_top10=cum[9], share_top20=cum[19], share_top24_10pct=cum[23])
    pd.Series(conc).to_csv(TABLES / "agg_union_concentration.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(by_sig[["flagged_s", "flagged_analyzed_s", "share_analyzed", "share_immobile_visit", "share_moving",
                  "share_flagged_excluded", "ev_swr_obs", "ev_swr_exp", "ev_noswr_obs", "ev_noswr_exp",
                  "ev_noswr_p_excess"]].round(4))
    print(by_animal[["analyzed_s", "flagged_analyzed_s", "share_analyzed", "share_immobile_visit", "share_moving",
                     "ev_swr_obs", "ev_swr_exp", "ev_noswr_obs", "ev_noswr_exp"]].round(4))
    print(conc)
    print(ue.head(20)[["epoch_id", "analyzed_s", "flagged_analyzed_s", "share_analyzed", "n_ev_start_flagged"]])


if __name__ == "__main__":
    main()
