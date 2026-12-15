#!/usr/bin/env python
"""Coverage of the animal-balanced interval under three ways to resample.

The estimate the convention reports is the mean over animals of each animal's
mean over its recording days of each day's mean over its session values, with
the t-corrected 95 % interval of ``shared_statistics.bootstrap_interval``. This
simulation measures how often that interval covers the truth when its draws
come from

- ``animals_sessions``: animals, then each drawn animal's sessions, the
  estimate recomputed session -> day -> animal on the sessions drawn (the
  convention's rule, ``shared_statistics.animal_balanced_bootstrap``);
- ``animals_days_sessions``: animals, then each drawn animal's days, then each
  drawn day's sessions (``nested_bootstrap_draws`` with the days as its
  sessions; the rejected third level, computed here);
- ``animals``: animals only, each drawn animal keeping its own value.

The cohort's shape: 5 animals of 6, 8, 9, 10 and 12 recording days, 4 to 7
sessions a day (drawn once, seed 0: 45 days, 244 sessions). A session's value
is ``animal effect + day effect + session noise`` (normal, truth 0) at the
standard deviations of ``interval_coverage.SETTINGS``, one setting with 15 % of
the session values missing at random, and two paired kind differences: two kinds measured
in the same sessions whose animal and day effects correlate 0.5 (session noise
independent), the value being their difference.

Writes a CSV, one row per setting and scheme: ``coverage``, ``mean_width``,
``coverage_se`` (the simulation's binomial standard error of the coverage),
``n_sets`` and ``n_draws``::

    python scripts/checks/simulate_interval_coverage.py --out coverage.csv
    python scripts/checks/simulate_interval_coverage.py --out coverage.csv --quick

The full run (2,000 data sets of 1,000 draws per setting) takes about 16 min on
one core; ``--quick`` runs 40 data sets of 200 draws.

With ``--band-out`` a second part measures the across-session band
(``regression.bands.across_session_band``) on the same cohort: each session's
curve on a grid over [0, 1] is ``animal curve + day curve + session noise``,
the animal and day curves Gaussian processes (squared exponential) and the
noise independent at each point, truth 0. ``interval_coverage.BAND_SETTINGS``
(20 points, length 0.2) are those in which the band is checked to hold the whole
curve; ``interval_coverage.BAND_HARD_SETTINGS`` record where it is weak (100
points, the animals carrying almost all the variance on a rough curve, or three
animals). One row
per setting: ``whole_curve_coverage`` (the band holds the whole true curve),
``point_coverage`` (at the first grid point), ``mean_width``,
``mean_critical``, ``coverage_se``, ``n_sets``, ``n_draws``, ``n_points``,
``n_animals`` and ``checked``; 300 data sets of 1,000 draws per setting
(``--quick``: 20 of 200).

With ``--penalized-band-out`` a third part measures one fit's band
(``regression.bands.simultaneous_band``) when REML chooses the penalty, as in
every series: a Poisson fit of one P-spline curve by the series' fitter, with
no true effect and with a true bump of three widths
(``interval_coverage.PENALIZED_BAND_SETTINGS``). One row per setting:
``excludes_zero`` (the band excludes no change at some point),
``whole_curve_coverage`` (the band holds the whole true curve),
``coverage_se``, ``median_critical``, ``median_edf``, ``at_boundary``,
``n_fits`` and ``n_rows``; 2,000 fits per setting, about 2 min each on one
core (``--quick``: 10).

The simulation is ``analysis/validation/interval_coverage.py``; this script runs
it and writes the tables.

The committed tables ``tests/scripts/checks/data/interval_coverage_full.csv``
and ``tests/scripts/checks/data/band_coverage_full.csv`` were made by::

    python scripts/checks/simulate_interval_coverage.py \
        --out tests/scripts/checks/data/interval_coverage_full.csv \
        --band-out tests/scripts/checks/data/band_coverage_full.csv

and ``tests/scripts/checks/data/penalized_band_coverage_full.csv`` by the same
command with ``--penalized-band-out`` (2026-12-15).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.validation.interval_coverage import (
    BAND_HARD_SETTINGS,
    BAND_SETTINGS,
    PENALIZED_BAND_SETTINGS,
    SETTINGS,
    simulate,
    simulate_band,
    simulate_penalized_band,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the CSV to write")
    parser.add_argument(
        "--band-out", type=Path, help="also measure the band; the CSV to write"
    )
    parser.add_argument(
        "--penalized-band-out",
        type=Path,
        help="also measure one fit's band under a REML-chosen penalty; the CSV to write",
    )
    parser.add_argument(
        "--quick", action="store_true", help="fewer data sets and draws per setting"
    )
    args = parser.parse_args(argv)
    n_sets, n_draws = (40, 200) if args.quick else (2000, 1000)
    table = pd.concat(
        [simulate(setting, n_sets, n_draws) for setting in SETTINGS], ignore_index=True
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))
    if args.band_out is not None:
        n_sets, n_draws = (20, 200) if args.quick else (300, 1000)
        bands = pd.concat(
            [
                simulate_band(setting, n_sets, n_draws)
                for setting in (*BAND_SETTINGS, *BAND_HARD_SETTINGS)
            ],
            ignore_index=True,
        )
        args.band_out.parent.mkdir(parents=True, exist_ok=True)
        bands.to_csv(args.band_out, index=False)
        print(bands.to_string(index=False))
    if args.penalized_band_out is not None:
        n_fits = 10 if args.quick else 2000
        penalized = pd.concat(
            [
                simulate_penalized_band(setting, n_fits)
                for setting in PENALIZED_BAND_SETTINGS
            ],
            ignore_index=True,
        )
        args.penalized_band_out.parent.mkdir(parents=True, exist_ok=True)
        penalized.to_csv(args.penalized_band_out, index=False)
        print(penalized.to_string(index=False))


if __name__ == "__main__":
    main()
