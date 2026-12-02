"""The stretch of visits that the covariate diagrams draw: panel a of the
supplement to Figure 4 (``generate_supp_figure04.py``) and of the supplement to
Figure 5 (``generate_supp_figure05.py``) draw the same one, so that a reader
can go from one to the other.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from continuum_swr_replay import paths
from continuum_swr_replay.visualization import rate_covariate_diagram as diagram

COHORTS = "cohorts"
"""The folder of a run that holds the cohort rows."""


def _cohort(run_dir: Path, animal: str, kind: str) -> Path:
    return Path(run_dir) / COHORTS / f"{animal}__{kind}.pkl"


def read_stretch(run_dir: Path | None = None) -> tuple[diagram.Stretch, list[Path]]:
    """The stretch panel a draws, from the run's cohort rows, and the
    cohort files read.

    The animals are read in name order. In each, :func:`choose_stretch
    <continuum_swr_replay.visualization.rate_covariate_diagram.choose_stretch>`
    finds its first qualifying stretch; the first animal whose stretch has one
    rule change gives the stretch, so later animals are not read. With none,
    the first animal's qualifying stretch is taken.

    Raises
    ------
    FileNotFoundError
        If the run has no cohort rows.
    ValueError
        If no animal has a qualifying stretch.
    """
    if run_dir is None:
        run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    animals = sorted(
        p.name.removesuffix("__swr.pkl")
        for p in (Path(run_dir) / COHORTS).glob("*__swr.pkl")
    )
    if not animals:
        raise FileNotFoundError(f"no cohort rows in {Path(run_dir) / COHORTS}")
    read: list[Path] = []
    fallback = None
    for animal in animals:
        files = [_cohort(run_dir, animal, kind) for kind in ("swr", "no_swr")]
        read += files
        swr, no_swr = (pd.read_pickle(f)["cohort"] for f in files)
        visits = pd.concat(
            [diagram.visit_table(swr[k].rows, no_swr[k].rows) for k in swr]
        )
        try:
            window = diagram.choose_stretch(visits)
        except ValueError:
            continue
        key = tuple(window.iloc[0][list(diagram.SESSION_KEY)])
        stretch = diagram.stretch_of(swr[key].rows, no_swr[key].rows, window)
        if diagram.one_rule_change(window):
            return stretch, read
        if fallback is None:
            fallback = stretch
    if fallback is None:
        raise ValueError(f"no animal of {run_dir} has a qualifying stretch")
    return fallback, read
