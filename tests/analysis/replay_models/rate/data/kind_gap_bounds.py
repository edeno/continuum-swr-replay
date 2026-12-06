"""The gap bounds of ``test_kind_curve_is_the_difference_of_the_rate_curves``
(simulation only; no real row).

Data sets of that test's design (``planted_cohort``, drawn by the support
simulator, which draws on the 2 ms decode grid), the joint model at the
animal and at the day. For each seed it saves, per fit setting, the gaps of
``gaps`` (in the kind standard errors) to ``<out>/gap_bounds_<seed>.pkl``;
``--summarize`` prints, per curve and coefficient, the largest absolute gap
over the seeds and the two settings and the bound, 1.5 times it rounded up to
0.1 (the rule of the earlier study, ``gap_bounds.py`` of the 2026-11-20
regression-prototypes study of the event-kind gap bounds, scratch not in the
repository).
The seeds are the earlier study's: 1, 2 and 11 to 16.

From the worktree root::

    env -u CSR_PROCESSED_DATA_DIR PYTHONPATH=src:. JAX_PLATFORMS=cpu \\
        .venv/bin/python tests/analysis/replay_models/rate/data/kind_gap_bounds.py \\
        --out DIR 1 2 11 12 13 14 15 16
    ... kind_gap_bounds.py --out DIR --summarize
"""

from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np

#: The seeds of the study.
SEEDS = (1, 2, 11, 12, 13, 14, 15, 16)


def save(seed: int, out: Path) -> None:
    from tests.analysis.replay_models.rate import test_event_kind_model as t

    sessions, covariates = t.planted_cohort(seed)
    saved = {}
    for name, settings in (("animal", t.ANIMAL_FIT), ("day", t.DAY_FIT)):
        kind, swr, no_swr = t.fits_of(sessions, covariates, settings)
        status = {r.status for f in (kind, swr, no_swr) for r in f.records}
        saved[name] = {"gaps": t.gaps(kind, swr, no_swr), "status": status}
    (out / f"gap_bounds_{seed}.pkl").write_bytes(pickle.dumps(saved))
    print(f"seed {seed} saved", flush=True)


def summarize(out: Path) -> dict[str, float]:
    saved = {
        int(p.stem.split("_")[-1]): pickle.loads(p.read_bytes())
        for p in sorted(out.glob("gap_bounds_*.pkl"))
    }
    print(f"seeds {sorted(saved)}")
    print(
        "status", {s for v in saved.values() for f in v.values() for s in f["status"]}
    )
    names = next(iter(saved.values()))["animal"]["gaps"].keys()
    bounds = {}
    for name in names:
        by = {
            setting: max(
                float(np.abs(s[setting]["gaps"][name]).max()) for s in saved.values()
            )
            for setting in ("animal", "day")
        }
        worst = max(by.values())
        bounds[name] = math.ceil(15 * worst) / 10
        print(
            f"  {name}: max |gap| animal {by['animal']:.3f}, day {by['day']:.3f}; "
            f"bound {bounds[name]:.1f}"
        )
    return bounds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("seeds", nargs="*", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args.out)
    else:
        for seed in args.seeds or SEEDS:
            save(seed, args.out)


if __name__ == "__main__":
    main()
