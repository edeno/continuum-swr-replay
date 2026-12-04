"""Side-by-side evaluation of mask rules for lost (filled-in) stretches, 238 epochs. Read-only.

Lost stretch and event counting as rule_v2.py (tables/v2_filled_stretches.parquet). Every option is
reported alone; A (camera gaps) is reported once. Video record: every stretch judged on video in
rounds 1-4 (VIDEO below, case id -> verdict), matched to a lost stretch of the same epoch by start
time (|diff| < 0.05 s) or, for B2 rows, by the stretch start the case was drawn from.

Also: (2) calibration of the straight line at first pokes inside lost stretches; (3) lost stretches
outside B by duration bin. Writes tables/opt_*.csv. Usage: python options.py
"""

from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd
from common import PER_EPOCH, TABLES, cohort
from rule_v2 import FIRST_EXPOSURE, measure

# verdicts from my reading of the sheets (rounds 1-4; REPORT text): W wrong (> ~10 cm), R right, U unclear
VIDEO = {
    "interpolated_gap_00": "W", "interpolated_gap_01": "R", "interpolated_gap_02": "W", "interpolated_gap_03": "R",
    "interpolated_gap_05": "R", "interpolated_gap_07": "R", "interpolated_gap_08": "R", "interpolated_gap_09": "U",
    "interpolated_gap_long_00": "W", "interpolated_gap_long_01": "W", "interpolated_gap_long_02": "U",
    "interpolated_gap_long_03": "W", "interpolated_gap_long_05": "W", "interpolated_gap_long_06": "R",
    "interpolated_gap_long_07": "W",
    "gap_rule_fresh_00": "W", "gap_rule_fresh_01": "U", "gap_rule_fresh_02": "W", "gap_rule_fresh_03": "W",
    "gap_rule_fresh_04": "W", "gap_rule_fresh_05": "W", "gap_rule_fresh_06": "R", "gap_rule_fresh_07": "W",
    "gap_rule_fail_00": "R", "gap_rule_fail_01": "R", "gap_rule_fail_02": "R", "gap_rule_fail_03": "W",
    "gap_rule_fail_04": "R", "gap_rule_fail_05": "R",
    "L_00": "R", "L_01": "W", "L_02": "W", "L_03": "W", "L_04": "W", "L_05": "R",
}
# B2 rows of round 4: all wrong at the poke except B2_05 (~8 cm)
VIDEO.update({f"B2_{k:02d}": ("U" if k == 5 else "W") for k in range(25)})
BINS = [0, 0.2, 0.5, 1, 2, 5, np.inf]
BLAB = ["<0.2", "0.2-0.5", "0.5-1", "1-2", "2-5", ">=5"]


def video_stretches(fill: pd.DataFrame) -> pd.DataFrame:
    rows = []
    c1 = pd.read_csv(TABLES / "video_cases.csv")
    for r in c1.itertuples():
        if r.case_id in VIDEO:
            rows.append((r.case_id, r.epoch_id, r.start_s))
    c4 = pd.read_csv(TABLES / "v2_video_cases.csv")
    b2 = pd.read_csv(TABLES / "v2_b2_stretches.csv")
    ins = b2[b2.in_stretch].drop_duplicates(["epoch_id", "stretch_start_s"]).reset_index(drop=True)
    for k, r in ins.iterrows():
        rows.append((f"B2_{k:02d}", r.epoch_id, r.stretch_start_s))
    lp = c4[c4.group == "L"]
    for r in lp.itertuples():
        t = json.loads(r.times)
        # the stretch holding the bout (times[2])
        g = fill[(fill.epoch_id == r.epoch_id) & (fill.start_s <= t[2] + 1e-6) & (fill.end_s >= t[2] - 1e-6)]
        rows.append((r.case, r.epoch_id, g.start_s.iloc[0] if len(g) else np.nan))
    out = []
    for case, e, s in rows:
        g = fill[(fill.epoch_id == e) & ((fill.start_s - s).abs() < 0.05)]
        out.append(dict(case=case, epoch_id=e, verdict=VIDEO[case], sid=g.index[0] if len(g) else -1))
    v = pd.DataFrame(out)
    v = v[v.sid >= 0]
    # one verdict per stretch: W if any W, else R if any R, else U
    agg = v.groupby("sid").verdict.agg(lambda x: "W" if "W" in set(x) else ("R" if "R" in set(x) else "U"))
    return v, agg


def main():
    coh = cohort()
    coh = coh[~coh.epoch_id.isin(FIRST_EXPOSURE)]
    fill = pd.read_parquet(TABLES / "v2_filled_stretches.parquet").reset_index(drop=True)
    vi = pd.concat([pd.read_parquet(f) for f in glob.glob(str(PER_EPOCH / "*_visits.parquet"))])
    vi = vi[vi.epoch_id.isin(coh.epoch_id) & vi.in_frame]
    # max head distance at a first poke inside each stretch (NaN if none)
    fill["poke_dist"] = np.nan
    for r in vi.itertuples():
        m = (fill.epoch_id == r.epoch_id) & (fill.start_s <= r.arrival_time) & (fill.end_s >= r.arrival_time)
        if m.any():
            fill.loc[m, "poke_dist"] = np.fmax(fill.loc[m, "poke_dist"], r.head_dist_at_poke)
    bout = pd.read_parquet("/cumulus/edeno/continuum-swr-replay-turned-around-pokes/.claude/research/"
                           "2026-12-04-turned-around-pokes/tables/bouts_classified.parquet",
                           columns=["epoch_id", "start_time"])
    fill["any_bout"] = False
    for e, g in bout.groupby("epoch_id"):
        m = fill.epoch_id == e
        s, en, t = fill.loc[m, "start_s"].to_numpy(), fill.loc[m, "end_s"].to_numpy(), np.sort(g.start_time.to_numpy())
        fill.loc[m, "any_bout"] = np.searchsorted(t, en, side="right") > np.searchsorted(t, s, side="left")
    d, x = fill.duration_s, fill.displacement_cm
    b2 = lambda dd: fill.poke_dist > dd
    opts = {"O1 B1|B2": fill.b1 | fill.b2, "O2 B2": fill.b2, "O3 B1": fill.b1}
    for T in (0.2, 0.5, 1, 2, 5):
        opts[f"O4 >={T}s"] = d >= T
    for T in (0.5, 1, 2):
        for X in (5, 10, 20):
            opts[f"O5 >={T}s&>={X}cm|B2"] = ((d >= T) & (x >= X)) | fill.b2
    for dd in (7, 10, 15, 20):
        opts[f"O6 B1|B2(d>{dd})"] = fill.b1 | b2(dd)
    opts["O7a >=1s&any bout"] = (d >= 1) & fill.any_bout
    opts["O7b >=1s&(>=10cm|any bout)"] = (d >= 1) & ((x >= 10) | fill.any_bout)
    opts["O7c B1|B2|>=5s"] = fill.b1 | fill.b2 | (d >= 5)
    v, agg = video_stretches(fill)
    iv = [pd.DataFrame(dict(epoch_id=fill.epoch_id[m], start_s=fill.start_s[m], end_s=fill.end_s[m], cond=k))
          for k, m in opts.items()]
    a = pd.read_parquet(TABLES / "v2_intervals.parquet")
    iv.append(a[a.cond == "A"])
    # (3) outside B by duration bin
    outb = ~(fill.b1 | fill.b2)
    fill["dbin"] = pd.cut(d, BINS, labels=BLAB, right=False)
    for lab in BLAB:
        m = outb & (fill.dbin == lab)
        iv.append(pd.DataFrame(dict(epoch_id=fill.epoch_id[m], start_s=fill.start_s[m], end_s=fill.end_s[m],
                                    cond=f"notB {lab}")))
    iv = pd.concat(iv, ignore_index=True)
    sets = {k: [k] for k in iv.cond.unique()}
    meas = measure(coh, iv, sets)
    rows = []
    for k, m in opts.items():
        vm = agg[agg.index.isin(fill.index[m])]
        rows.append(dict(option=k, n_stretches=int(m.sum()), n_epochs=fill.epoch_id[m].nunique(),
                         video_W_masked=int((vm == "W").sum()), video_R_masked=int((vm == "R").sum()),
                         video_U_masked=int((vm == "U").sum())))
    tab = pd.DataFrame(rows).set_index("option").join(meas[["analyzed_s", "imm_visit_s", "moving_s", "noswr_obs",
                                                            "noswr_exp", "swr_obs", "swr_exp", "noswr_p_excess"]])
    tab.loc["A camera gaps"] = meas.loc["A", tab.columns.drop(["n_stretches", "n_epochs", "video_W_masked",
                                                               "video_R_masked", "video_U_masked"])]
    tab.to_csv(TABLES / "opt_options.csv", float_format="%.4g")
    nb = meas.loc[[f"notB {b}" for b in BLAB], ["imm_visit_s", "noswr_obs", "noswr_exp", "swr_obs", "swr_exp",
                                                 "noswr_p_excess"]]
    nb["n_stretches"] = [int((outb & (fill.dbin == b)).sum()) for b in BLAB]
    nb.to_csv(TABLES / "opt_not_in_B.csv", float_format="%.4g")
    # (2) calibration
    cal = fill[fill.poke_dist.notna()].copy()
    cal["disp"] = np.where(cal.displacement_cm >= 10, ">=10", np.where(cal.displacement_cm < 10, "<10", "nan"))
    c = cal.groupby(["dbin", "disp"], observed=True).poke_dist.agg(
        n="size", n_wrong=lambda s: int((s > 10).sum()), median="median",
        p90=lambda s: s.quantile(0.9), max="max")
    c.to_csv(TABLES / "opt_calibration.csv", float_format="%.3g")
    nopoke = vi[~vi.set_index(["epoch_id", "arrival_time"]).index.isin(
        [(r.epoch_id, t) for r in cal.itertuples() for t in [np.nan]])]
    v.to_csv(TABLES / "opt_video_record.csv", index=False)
    fill.to_parquet(TABLES / "opt_stretches.parquet")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(tab.round(1).to_string())
    print(nb.round(2).to_string())
    print(c.round(1).to_string())
    print("video record: stretches matched", len(agg), agg.value_counts().to_dict(), "cases unmatched",
          len(VIDEO) - len(v))
    print("first pokes inside lost stretches:", int(cal.shape[0]), "stretches; first pokes outside: share >10 cm",
          ((vi.head_dist_at_poke > 10).sum() - int((cal.poke_dist > 10).sum())), "of",
          len(vi) - int(fill.poke_dist.notna().sum()))


if __name__ == "__main__":
    main()
