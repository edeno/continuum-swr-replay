"""Seeded sample of flagged intervals (per signature, across animals) and of unflagged
control time, for the video check. Writes tables/video_cases.csv.

Per signature: up to N_PER cases, first one per animal (random within animal), then
random; signatures with fewer intervals: all. first_poke_far also takes the three
known tracker failures (B cases of the long-visit analysis) and every far first poke
that overlaps no interpolated gap. Controls: per animal, one moving and one immobile
in-visit 20 ms bin of analyzed time outside every flagged interval (led_flip aside),
and one more of each at random. Seed 20261204.
Usage: python sample_cases.py
"""

from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd
from common import PER_EPOCH, TABLES

SEED = 20261204
N_PER = 6
N_PER_SIG = {"interpolated_gap": 10, "off_track": 8, "source_mismatch": 8}
KNOWN_B = {("wilbur20210326_03_r1_HPC", 82), ("chimi20200221_08_r4_HPC", 0), ("j1620210708_14_r7_HPC", 4)}


def tiles(s: float, e: float) -> list[float]:
    return [s - 1.0, *np.linspace(s, max(e, s + 0.4), 7).tolist(), max(e, s + 0.4) + 1.0]


def main() -> None:
    rng = np.random.default_rng(SEED)
    iv = pd.read_parquet(TABLES / "intervals.parquet")
    rows = []
    for sig, g in iv.groupby("signature"):
        g = g.reset_index(drop=True)
        if sig == "first_poke_far":
            g["visit"] = g.detail.str.extract(r"visit (\d+)")[0].astype(int)
            known = g[[(e, v) in KNOWN_B for e, v in zip(g.epoch_id, g.visit)]].index.tolist()
            # far first pokes with no interpolated gap overlapping
            gaps = iv[iv.signature == "interpolated_gap"]
            lone = [i for i, r in g.iterrows()
                    if not ((gaps.epoch_id == r.epoch_id) & (gaps.end_s > r.start_s) & (gaps.start_s < r.end_s)).any()]
            pick = list(dict.fromkeys(known + lone))
        else:
            pick = []
        n_per = N_PER_SIG.get(sig, N_PER)
        if len(g) <= n_per:
            pick = list(range(len(g)))
        else:
            for a in sorted(g.animal.unique()):
                cand = [i for i in g.index[g.animal == a] if i not in pick]
                if cand and not (g.loc[pick].animal == a).any():
                    pick.append(int(rng.choice(cand)))
            rest = [i for i in g.index if i not in pick]
            while len(pick) < n_per and rest:
                pick.append(rest.pop(int(rng.integers(len(rest)))))
        for n, i in enumerate(pick):
            r = g.loc[i]
            t_ref = r.start_s + 1.0 if sig == "first_poke_far" else r.start_s
            port = int(r.detail.split("port ")[1]) if sig == "first_poke_far" else -1
            rows.append(dict(case_id=f"{sig}_{n:02d}", signature=sig, epoch_id=r.epoch_id, animal=r.animal,
                             start_s=r.start_s, end_s=r.end_s, t_ref=t_ref, port=port,
                             title=f"[{r.start_s - t_ref:+.1f}, {r.end_s - t_ref:+.1f}] s sev {r.severity:.1f} "
                                   f"{r.severity_unit} {r.detail}",
                             times=json.dumps(tiles(r.start_s, r.end_s))))
    # controls
    union = iv[iv.signature != "led_flip"]
    n = 0
    states = {}
    for a in ["chimi", "j16", "peanut", "senor", "wilbur"]:
        fs = sorted(glob.glob(str(PER_EPOCH / f"{a}*_state.parquet")))
        for kind in ["moving", "immobile_in_visit", "moving", "immobile_in_visit"]:
            for _ in range(50):
                f = fs[int(rng.integers(len(fs)))]
                if f not in states:
                    states[f] = pd.read_parquet(f)
                s = states[f]
                m = s.analyzed & (s.moving if kind == "moving" else (s.immobile & s.in_visit))
                cand = s.t[m].to_numpy()
                t = float(cand[int(rng.integers(len(cand)))])
                e = s.epoch_id.iloc[0]
                u = union[union.epoch_id == e]
                if not ((u.start_s - 3 < t) & (u.end_s + 3 > t)).any():
                    break
            rows.append(dict(case_id=f"control_{n:02d}", signature="control", epoch_id=e, animal=a, start_s=t,
                             end_s=t, t_ref=t, port=-1, title=f"control {kind}",
                             times=json.dumps(np.arange(t - 2, t + 2.01, 0.5).tolist())))
            n += 1
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "video_cases.csv", index=False)
    print(out.groupby("signature").agg(n=("case_id", "size"), animals=("animal", "nunique"),
                                       epochs=("epoch_id", "nunique")))


if __name__ == "__main__":
    main()
