"""The stretch of visits that the covariate diagrams draw, and what they draw
over it: panel a of the supplement to Figure 4 (``generate_supp_figure04.py``)
and of the supplement to Figure 5 (``generate_supp_figure05.py``) are drawn
over real stretches of visits chosen by stated criteria: :func:`read_stretch`
for Figure S4a, :func:`read_content_stretch` for Figure S5a (a shorter stretch
in which every visit holds a content event).

Over the stretch, Figure S4a draws the animal's behavior with the session's
DIO events and the decode's states (:func:`read_behavior_with_dio`), and
Figure S5a the behavior with the decoded posterior and no DIO event
(:func:`read_behavior_with_posterior`) beside the stretch's content rows
(:class:`ContentRows`); :func:`read_content_diagram` reads all of Figure S5a's
inputs and the record of them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay import paths, pinned_runs
from continuum_swr_replay.analysis.replay_models import content_cohort
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.runs.io import rel
from continuum_swr_replay.runs.series_pieces import COHORT_HEADER, cohort_path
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
    return cohort_path(run_dir, animal, kind)


def cohort_animals(run_dir: Path) -> list[str]:
    """The animals of the run's cohort rows, in name order."""
    end = f"__swr{COHORT_HEADER}"
    return sorted(
        p.name.removesuffix(end) for p in (Path(run_dir) / COHORTS).glob(f"*{end}")
    )


@cache
def _read_cohort_file(path: Path, mtime_ns: int) -> dict:
    return rate_io.read_cohort(path)["cohort"]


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
    animals = cohort_animals(run_dir)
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
    animals = cohort_animals(run_dir)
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


def decode_files(animal: str, date: object, epoch: str):
    """The decode files of a session's epoch, ``(animal, date, epoch)``
    (``decode_paths`` of its HPC decode, under
    ``paths.processed_data_dir()``)."""
    from continuum_swr_replay.decoding.files import decode_paths
    from continuum_swr_replay.decoding.identifiers import (
        format_epoch_identifier,
        nwb_file_name,
    )

    identifier = format_epoch_identifier(nwb_file_name(animal, date), epoch, "HPC")
    return decode_paths(identifier, paths.processed_data_dir())


def read_decode_frame(stretch: diagram.Stretch) -> tuple:
    """The epoch's decode over the stretch's session: its files
    (``decode_paths``, under ``paths.processed_data_dir()``), the session's
    NWB file name, its decode frame (read through the SWR source: the SWRs
    drawn are the analyses', not the decode's stored ripple labels), its
    decode environment, and a record of the window (the two files are the
    figure's inputs: ``files.data_over_time``, ``files.environment``).

    Raises
    ------
    FileNotFoundError
        If the epoch's decode frame or environment is missing.
    """
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        read_dot_with_swr_source,
    )
    from continuum_swr_replay.decoding.identifiers import nwb_file_name

    first = stretch.visits.iloc[0]
    animal, date, epoch = (str(first[k]) for k in SESSION_COLUMNS)
    files = decode_files(animal, date, epoch)
    lo, hi = diagram.time_window(stretch)
    frame = read_dot_with_swr_source(files.data_over_time)
    environment = pd.read_pickle(files.environment)
    return (
        files,
        nwb_file_name(animal, date),
        frame,
        environment,
        {"window_s": [lo, hi]},
    )


def read_behavior_with_dio(
    stretch: diagram.Stretch,
) -> tuple[diagram.Behavior, dict, list[Path]]:
    """The animal's behavior over the stretch's time window, a record of the
    window and the DIO events read, and the two decode files read (the
    figure's inputs).

    The position (``linear_position``, cm), speed (``head_speed``, cm/s),
    the session's head in the room (``head_position_x``, ``head_position_y``),
    the non-local states' probabilities and the ripple power
    (``rate_covariate_diagram.DECODE_COLUMNS``) are the epoch's decode frame's, the arms' places on the linearized track
    its decode environment's (``decode_paths``, under
    ``paths.processed_data_dir()``); the beam breaks and the pump onsets are
    the session's DIO events (``data_loaders.events.load_dios``, which only
    reads the lab's Spyglass database), each beam break's well from its
    channel (``POKE_EVENT_TO_WELL``, ``PUMP_EVENT_TO_WELL``).

    Raises
    ------
    FileNotFoundError
        If the epoch's decode frame or environment is missing.
    """
    from continuum_swr_replay.data_loaders.constants import (
        POKE_EVENT_TO_WELL,
        PUMP_EVENT_TO_WELL,
    )
    from continuum_swr_replay.data_loaders.events import load_dios
    from continuum_swr_replay.data_loaders.trials import get_poke_in_poke_out_times

    files, nwb_file_name, frame, environment, record = read_decode_frame(stretch)
    lo, hi = record["window_s"]
    position = frame.loc[lo:hi, ["linear_position", "head_speed"]]
    decode_columns = [c for columns in diagram.DECODE_COLUMNS.values() for c in columns]
    decode = frame.loc[lo:hi, decode_columns]
    head_position = frame[["head_position_x", "head_position_y"]]
    dios = load_dios(nwb_file_name, (lo, hi))
    pokes = get_poke_in_poke_out_times(dios["beam_breaks"].reset_index())
    pokes = pokes.assign(well=pokes["event_name"].map(POKE_EVENT_TO_WELL))
    pumps = dios["pump_events"].reset_index()
    pumps = pumps.assign(well=pumps["event_name"].map(PUMP_EVENT_TO_WELL))
    behavior = diagram.Behavior(
        position=position,
        pokes=pokes[["start_time", "end_time", "well"]].reset_index(drop=True),
        pumps=pumps[["start_time", "well"]].reset_index(drop=True),
        track_graph=environment.track_graph,
        edge_order=environment.edge_order,
        edge_spacing=environment.edge_spacing,
        head_position=head_position,
        decode=decode,
    )
    record["dio"] = {
        "nwb_file_name": nwb_file_name,
        "n_pokes": len(behavior.pokes),
        "n_pumps": len(behavior.pumps),
    }
    return behavior, record, [files.data_over_time, files.environment]


#: The tolerance (s) within which an event's start from the rows (its
#: visit's first poke-in plus its time since arrival) must equal the
#: event-arm table's ``event_start_s``.
START_TOLERANCE_S = 1e-3


def _session_key(stretch: diagram.Stretch) -> tuple[str, str, str]:
    first = stretch.visits.iloc[0]
    return tuple(str(first[k]) for k in SESSION_COLUMNS)  # type: ignore[return-value]


class ContentRows:
    """Each session's content series rows, made from the inputs the runner's
    cohort stage reads (``scripts/replay_models/content/fit_content_series.py``):
    the event-arm table (``paths.table_path("event_arm_table")``), the rate
    series' visit covariates of the session (the rate tables' ``visits``)
    and the cached port experiences (``visit_tables.load_tables``); then
    ``content_cohort.content_rows``. ``len`` is read against the session's
    own median duration (the runner's is the cohort's); the figure does not
    draw it. Nothing is fitted or written."""

    def __init__(self) -> None:
        from continuum_swr_replay.analysis.replay_models import visit_tables

        self.rate = visit_tables.load_tables()
        self.table_file, self.tables = visit_tables.read_event_arms()

    def __call__(self, key: tuple[str, str, str]) -> pd.DataFrame | None:
        """The session's rows (every kind), None for a session with no event
        in the event-arm table."""
        if key not in self.tables:
            return None
        experiences = self.rate.session(key)[2]
        visits = self.rate.visits(key)
        return content_cohort.content_rows(
            self.tables[key],
            {key: experiences},
            visits,
            reference_log_duration=content_cohort.reference_log_duration(
                self.tables[key]
            ),
        ).rows

    def record(self, stretch: diagram.Stretch, rows: pd.DataFrame) -> tuple[list, dict]:
        """What the stretch's rows were read from, after checking each
        event's start against the event-arm table: the files (the event-arm
        table, the rate tables and the session cache's entry, for the
        figure's inputs) and what the record's details hold of the rows.

        Raises
        ------
        ValueError
            If an event's start from its visit's first poke-in and its time
            since arrival is not the event-arm table's ``event_start_s``.
        """
        events = ccd.event_times(rows, stretch.visits)
        table = self.tables[_session_key(stretch)]
        recorded = table.groupby(content_cohort.UNIT)["event_start_s"].first()
        gap = np.abs(
            events["start_s"].to_numpy()
            - recorded.loc[events[content_cohort.UNIT]].to_numpy()
        )
        if (gap > START_TOLERANCE_S).any():
            raise ValueError(
                "an event's start from its visit and time since arrival is not "
                f"the event-arm table's (largest gap {gap.max():.4f} s)"
            )
        spread = ccd.event_summary(rows).set_index(content_cohort.UNIT)["spread"]
        cache = self.rate.source["session_cache"]
        inputs = [
            self.table_file,
            *self.rate.inputs.values(),
            {**cache, "path": rel(Path(cache["path"]))},
        ]
        return inputs, {
            "source": {
                k: v for k, v in self.rate.source.items() if k != "session_cache"
            },
            "events": {
                kind: [
                    int(e)
                    for e in events.loc[
                        events[content_cohort.KIND] == kind, content_cohort.UNIT
                    ]
                ]
                for kind in ("SWR", "No SWR")
            },
            "spread_events": [int(e) for e in spread.index[spread.to_numpy()]],
            "n_rows": len(rows),
        }


def read_behavior_with_posterior(
    stretch: diagram.Stretch,
) -> tuple[diagram.Behavior, ccd.Posterior, dict, list[Path]]:
    """The animal's position, the track and the decoded position over the
    stretch's time window, a record of the window and the posterior read (its
    ``results.nc`` named, not hashed: several gigabytes), and the decode
    frame and environment read (the figure's inputs, hashed).

    The position (``linear_position``) and the session's head in the room
    are the epoch's decode frame's; the track its decode environment's; the
    posterior the decode's ``results.nc`` (``acausal_posterior``, summed over
    the states with a position, ``example_event_panels.summed_posterior``, as
    Figure 2a). No database is read.
    """
    from continuum_swr_replay.decoding.results import open_results
    from continuum_swr_replay.visualization.example_event_panels import (
        POSTERIOR_RECORD,
        posterior_window,
    )

    files, _, frame, environment, record = read_decode_frame(stretch)
    lo, hi = record["window_s"]
    behavior = diagram.Behavior(
        position=frame.loc[lo:hi, ["linear_position", "head_speed"]],
        pokes=pd.DataFrame(columns=["start_time", "end_time", "well"]),
        pumps=pd.DataFrame(columns=["start_time", "well"]),
        track_graph=environment.track_graph,
        edge_order=environment.edge_order,
        edge_spacing=environment.edge_spacing,
        head_position=frame[["head_position_x", "head_position_y"]],
        decode=pd.DataFrame(),
    )
    results = open_results(files.results)
    time, position, probability = posterior_window(results, environment, lo, hi)
    posterior = ccd.Posterior(time=time, position=position, probability=probability)
    results.close()
    record["decode_results"] = {"path": files.results.name}
    record["posterior"] = POSTERIOR_RECORD
    return behavior, posterior, record, [files.data_over_time, files.environment]


def read_content_diagram() -> tuple:
    """What Figure S5a draws and what it was read from: the stretch, its
    content rows (:class:`ContentRows`), the behavior and the posterior over
    it (:func:`read_behavior_with_posterior`), the files read (the content
    rows' inputs, the cohort files and the decode frame and environment) and
    the figure record's details of them.

    The run is the rate series run (``paths.rate_series_run_dir()``); the
    search starts in the animal of Figure S4a's stretch (:func:`read_stretch`).
    """
    run_dir = paths.rate_series_run_dir()
    near, _ = read_stretch(run_dir)
    content = ContentRows()
    stretch, rows, cohorts, choice = read_content_stretch(
        run_dir, _session_key(near)[0], content
    )
    rows_inputs, rows_record = content.record(stretch, rows)
    behavior, posterior, decode_record, decode_files = read_behavior_with_posterior(
        stretch
    )
    inputs = [*rows_inputs, *cohorts, *decode_files]
    details = {
        "rate_series_run": pinned_runs.RATE_SERIES_RUN,
        "stretch": {
            **{k: v for k, v in stretch.record().items() if k != "criteria"},
            **choice,
            "searched_first": f"Figure S4a's animal, {_session_key(near)[0]}",
        },
        "content_rows": rows_record,
        "decode": decode_record,
    }
    return stretch, rows, behavior, posterior, inputs, details
