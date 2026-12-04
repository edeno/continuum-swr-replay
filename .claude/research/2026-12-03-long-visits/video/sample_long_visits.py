"""Video sheets for long visits (> 20 s) not yet looked at (READ-ONLY, as video_sheets.py).

Cases: the two visits over 300 s without a sheet, and a seeded sample of the 20-60 s
visits, stratified by class (6 at the well moving, 3 left and came back, 3 immobile at
the well), taking each animal in turn so every animal with such a visit is in the sample.
Sheets go to ``sheets_sample/``; the list of cases to ``sheets_sample/cases.csv``.

Usage: python sample_long_visits.py            (all cases)
       python sample_long_visits.py --list     (write cases.csv only)
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import video_sheets as vs

SEED = 20261204
N_BY_CLASS = {"2_at_well_moving": 6, "3_left_and_returned": 3, "1_immobile_at_well": 3}


def cases() -> pd.DataFrame:
    d = pd.read_csv(vs.ROOT / "tables/C_D_visits_over_20s.csv")
    seen = {(e, v) for _, e, v, _ in vs.CASES}
    d = d[[(e, v) not in seen for e, v in zip(d.epoch_id, d.visit)]]
    rng = np.random.default_rng(SEED)
    long = d[d.span > 300].assign(group="C")
    short = d[d.span <= 60]
    picks = []
    for cls, n in N_BY_CLASS.items():
        pool = short[short["class"] == cls].sample(frac=1.0, random_state=int(rng.integers(2**31)))
        # one visit of each animal in turn, until n
        order = pool.assign(k=pool.groupby("animal").cumcount()).sort_values(["k", "animal"], kind="stable")
        picks.append(order.head(n))
    out = pd.concat([long, pd.concat(picks).assign(group="D")])
    return out[["group", "epoch_id", "visit", "animal", "span", "class", "is_reward", "port", "immobile_frac"]]


if __name__ == "__main__":
    c = cases()
    vs.SHEETS = vs.HERE / "sheets_sample"
    vs.SHEETS.mkdir(exist_ok=True)
    c.to_csv(vs.SHEETS / "cases.csv", index=False)
    print(c.to_string(), flush=True)
    if "--list" not in sys.argv:
        vs.CASES = [(g, e, int(v), {}) for g, e, v in zip(c.group, c.epoch_id, c.visit)]
        todo = [e for e in sorted(set(c.epoch_id)) if not list(vs.SHEETS.glob(f"*_{e}_v*.png"))]
        for e in todo:  # one epoch at a time: a failed epoch does not stop the rest
            try:
                vs.run([e])
            except Exception as err:  # noqa: BLE001  (diagnostic script: report and go on)
                print("FAILED", e, repr(err), flush=True)
