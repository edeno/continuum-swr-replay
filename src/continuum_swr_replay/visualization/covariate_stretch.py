"""The stretch of visits that the covariate diagrams draw: panel a of the
supplement to Figure 4 (``generate_supp_figure04.py``) and of the supplement to
Figure 5 (``generate_supp_figure05.py``) are drawn over real stretches of
visits chosen by stated criteria: :func:`read_stretch` for Figure S4a,
:func:`read_content_stretch` for Figure S5a (a shorter stretch in which every
visit holds a content event).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache
from pathlib import Path

import pandas as pd

from continuum_swr_replay import paths
from continuum_swr_replay.analysis.replay_models import content_cohort
from continuum_swr_replay.runs import stored_objects
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
from continuum_swr_replay.visualization import content_covariate_diagram as ccd
from continuum_swr_replay.visualization import rate_covariate_diagram as diagram

COHORTS = "cohorts"
"""The folder of a run that holds the cohort rows."""

NO_STRETCH = "no stretch of consecutive visits meets the criteria"
"""How ``content_covariate_diagram.choose_content_stretch``'s message for no
qualifying stretch starts (it raises a plain ``ValueError``)."""


class NoStretchError(ValueError):
    """No stretch of visits meets the content diagram's criteria."""


def _choose_content_stretch(*args) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``content_covariate_diagram.choose_content_stretch``, with its "no
    stretch qualifies" error raised as :class:`NoStretchError`; any other
    error is raised as it is."""
    try:
        return ccd.choose_content_stretch(*args)
    except ValueError as error:
        if str(error).startswith(NO_STRETCH):
            raise NoStretchError(str(error)) from error
        raise


def _cohort(run_dir: Path, animal: str, kind: str) -> Path:
    return Path(run_dir) / COHORTS / f"{animal}__{kind}.pkl"


def _animals(run_dir: Path) -> list[str]:
    """The animals of the run's cohort rows, in name order."""
    return sorted(
        p.name.removesuffix("__swr.pkl")
        for p in (Path(run_dir) / COHORTS).glob("*__swr.pkl")
    )


@cache
def _read_cohort_file(path: Path, mtime_ns: int) -> dict:
    return stored_objects.load(path)["cohort"]


def _read_cohort(path: Path) -> dict:
    """A cohort file's rows (its ``cohort``), read once per process while the
    file is unchanged: Figure S5 reads the cohorts of S4a's search and then
    of its own."""
    return _read_cohort_file(Path(path), Path(path).stat().st_mtime_ns)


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
        run_dir = paths.rate_series_run_dir()
    animals = _animals(run_dir)
    if not animals:
        raise FileNotFoundError(f"no cohort rows in {Path(run_dir) / COHORTS}")
    read: list[Path] = []
    fallback = None
    for animal in animals:
        files = [_cohort(run_dir, animal, kind) for kind in ("swr", "no_swr")]
        read += files
        swr, no_swr = (_read_cohort(f) for f in files)
        visits = pd.concat(
            [diagram.visit_table(swr[k].rows, no_swr[k].rows) for k in swr]
        )
        try:
            window = diagram.choose_stretch(visits)
        except ValueError:
            continue
        key = tuple(window.iloc[0][list(SESSION_COLUMNS)])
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
    animal: str,
    rows_of: Callable[[tuple[str, str, str]], pd.DataFrame | None],
) -> tuple[diagram.Stretch, pd.DataFrame, list[Path], dict]:
    """The stretch the content diagram (Figure S5a) draws, its content rows,
    the cohort files read and a record of the choice.

    The candidates are searched with
    :func:`content_covariate_diagram.choose_content_stretch
    <continuum_swr_replay.visualization.content_covariate_diagram.choose_content_stretch>`
    on the visits of the run's cohort rows (``visit_table``) and the content
    rows ``rows_of`` gives (None for a session without events): first every
    session of ``animal``, then the other animals' sessions, each in order.
    With no candidate in either (:class:`NoStretchError`; any other error is
    raised), the relaxations of
    ``content_covariate_diagram.RELAXATIONS`` are added one at a time, in
    order, and the search made again.

    Raises
    ------
    ValueError
        If no stretch qualifies even with every relaxation.
    """
    animals = _animals(run_dir)
    if animal not in animals:
        raise FileNotFoundError(f"no cohort rows of {animal} in {run_dir}")
    scopes = [
        ("animal", [animal]),
        ("other animals", [a for a in animals if a != animal]),
    ]
    read: list[Path] = []
    cohorts: dict[str, tuple] = {}
    inputs: dict[tuple, tuple | None] = {}

    def cohort(name):
        if name not in cohorts:
            files = [_cohort(run_dir, name, kind) for kind in ("swr", "no_swr")]
            read.extend(files)
            cohorts[name] = tuple(_read_cohort(f) for f in files)
        return cohorts[name]

    def scope_inputs(names):
        visits, events, history = [], [], []
        for name in names:
            swr, no_swr = cohort(name)
            for key in sorted(tuple(str(v) for v in k) for k in swr):
                if key not in inputs:
                    rows = rows_of(key)
                    inputs[key] = (
                        None
                        if rows is None or not len(rows)
                        else (
                            rows,
                            diagram.visit_table(swr[key].rows, no_swr[key].rows),
                            ccd.event_summary(rows),
                            ccd.visit_history(rows),
                        )
                    )
                if inputs[key] is not None:
                    visits.append(inputs[key][1])
                    events.append(inputs[key][2])
                    history.append(inputs[key][3])
        return visits, events, history

    settings = ccd.StretchSettings()
    relaxed: list[str] = []
    for step in [None, *ccd.RELAXATIONS]:
        if step is not None:
            relaxed.append(step[0])
            settings = replace(settings, **step[1])
        for level, names in scopes:
            visits, events, history = scope_inputs(names)
            if not visits:
                continue
            try:
                window, candidates = _choose_content_stretch(
                    pd.concat(visits), pd.concat(events), pd.concat(history), settings
                )
            except NoStretchError:
                continue
            key = tuple(str(window.iloc[0][k]) for k in SESSION_COLUMNS)
            swr, no_swr = cohort(key[0])
            stretch = diagram.stretch_of(swr[key].rows, no_swr[key].rows, window)
            rows = inputs[key][0]
            rows = rows[
                rows[content_cohort.VISIT].isin(window[diagram.rate_models.UNIT])
            ]
            record = {
                "criteria": settings.criteria(),
                "relaxed": relaxed,
                "choice": "the most events with spread content, ties to the earliest",
                "searched": level,
                "n_candidates": len(candidates),
                "candidates": candidates.head(8).to_dict(orient="records"),
            }
            return stretch, rows.reset_index(drop=True), read, record
    raise ValueError(f"no stretch qualifies for the content diagram in {run_dir}")


def read_decode_frame(stretch: diagram.Stretch) -> tuple:
    """The epoch's decode over the stretch's session: its files
    (``decode_paths``, under ``paths.processed_data_dir()``), the session's
    NWB file name, its decode frame (read through the SWR source: the SWRs
    drawn are the analyses', not the decode's stored ripple labels), its
    decode environment, and a record of the window and the two files read.

    Raises
    ------
    FileNotFoundError
        If the epoch's decode frame or environment is missing.
    """
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        read_dot_with_swr_source,
    )
    from continuum_swr_replay.decoding.files import decode_paths
    from continuum_swr_replay.decoding.identifiers import format_epoch_identifier
    from continuum_swr_replay.runs.io import sha256_file

    first = stretch.visits.iloc[0]
    animal, date, epoch = (str(first[k]) for k in SESSION_COLUMNS)
    nwb_file_name = f"{animal}{date}_.nwb"
    identifier = format_epoch_identifier(nwb_file_name, epoch, "HPC")
    files = decode_paths(identifier, paths.processed_data_dir())
    lo, hi = diagram.time_window(stretch)
    frame = read_dot_with_swr_source(files.data_over_time)
    environment = pd.read_pickle(files.environment)
    record = {
        "window_s": [lo, hi],
        **{
            name: {"path": path.name, "sha256": sha256_file(path)}
            for name, path in (
                ("decode_frame", files.data_over_time),
                ("decode_environment", files.environment),
            )
        },
    }
    return files, nwb_file_name, frame, environment, record
