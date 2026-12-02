"""The stretch of visits that the covariate diagrams draw: panel a of the
supplement to Figure 4 (``generate_supp_figure04.py``) and of the supplement to
Figure 5 (``generate_supp_figure05.py``) are drawn over real stretches of
visits chosen by stated criteria: :func:`read_stretch` for Figure S4a,
:func:`read_content_stretch` for Figure S5a (a shorter stretch in which every
visit holds a content event).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from continuum_swr_replay import paths
from continuum_swr_replay.analysis.replay_models.content import content_series as cs
from continuum_swr_replay.visualization import content_covariate_diagram as ccd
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


def read_content_stretch(
    run_dir: Path,
    near: tuple[str, str, str],
    rows_of: Callable[[tuple[str, str, str]], pd.DataFrame | None],
) -> tuple[diagram.Stretch, pd.DataFrame, list[Path], dict]:
    """The stretch the content diagram (Figure S5a) draws, its content rows,
    the cohort files read and a record of the choice.

    The candidates are searched with
    :func:`content_covariate_diagram.choose_content_stretch
    <continuum_swr_replay.visualization.content_covariate_diagram.choose_content_stretch>`
    on the visits of the run's cohort rows (``visit_table``) and the content
    rows ``rows_of`` gives (None for a session without events): first the
    session ``near``, then the other epochs of its day, then the animal's
    other days, each in order. With no candidate in any of them, the last
    criterion is relaxed and the search made again, and so on.

    Raises
    ------
    ValueError
        If no stretch qualifies even with every criterion but the first
        relaxed.
    """
    animal = near[0]
    files = [_cohort(run_dir, animal, kind) for kind in ("swr", "no_swr")]
    swr, no_swr = (pd.read_pickle(f)["cohort"] for f in files)
    keys = sorted(tuple(str(v) for v in k) for k in swr)
    scopes = [
        [near],
        [k for k in keys if k[1] == near[1] and k != near],
        [k for k in keys if k[1] != near[1]],
    ]
    rows: dict[tuple, pd.DataFrame | None] = {}

    def scope_inputs(scope):
        visits, events = [], []
        for key in scope:
            if key not in rows:
                rows[key] = rows_of(key)
            if rows[key] is None or not len(rows[key]):
                continue
            visits.append(diagram.visit_table(swr[key].rows, no_swr[key].rows))
            events.append(ccd.event_summary(rows[key]))
        return visits, events

    for n_relaxed in range(len(ccd.STRETCH_CRITERIA)):
        for level, scope in zip(("session", "day", "animal"), scopes, strict=True):
            visits, events = scope_inputs(scope)
            if not visits:
                continue
            try:
                window, n_candidates = ccd.choose_content_stretch(
                    pd.concat(visits), pd.concat(events), n_relaxed=n_relaxed
                )
            except ValueError:
                continue
            key = tuple(str(window.iloc[0][k]) for k in diagram.SESSION_KEY)
            stretch = diagram.stretch_of(swr[key].rows, no_swr[key].rows, window)
            chosen = rows[key]
            chosen = chosen[chosen[cs.VISIT].isin(window[diagram.vr.UNIT])]
            record = {
                "criteria": {
                    "n_visits": list(ccd.N_VISITS),
                    "required": list(
                        ccd.STRETCH_CRITERIA[: len(ccd.STRETCH_CRITERIA) - n_relaxed]
                    ),
                    "relaxed": list(
                        ccd.STRETCH_CRITERIA[len(ccd.STRETCH_CRITERIA) - n_relaxed :]
                    ),
                    "choice": "the most events with spread content, ties to the "
                    "earliest",
                },
                "searched": level,
                "n_candidates": n_candidates,
            }
            return stretch, chosen.reset_index(drop=True), files, record
    raise ValueError(f"no stretch of {animal} qualifies for the content diagram")
