"""The visit rate and content series' input tables under the data root, read
once per process (no database).

:func:`load_tables` reads the canonical stop, event and qvals tables, with each
session's excluded time and its port experiences from the session cache only
(:class:`Tables`); :func:`load_content_tables` adds the event-arm table by
session for the content series' rows (:class:`ContentTables`). The rate and
content series runners, the covariate gate and Figure S5a read their rows from
here; :func:`spread_sessions` picks a few sessions of each animal for a
smaller run.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.data_loaders.epoch_register import Status, read_register
from continuum_swr_replay.decoding.identifiers import (
    format_epoch_identifier,
    nwb_file_name,
    parse_nwb_filename,
)
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from . import visit_rate as vr

#: The start of the keys, in a family's tables' ``source`` (and so in its
#: plans'), of the epochs the register analyzes that have no row in one of
#: its tables (:func:`analyzed_without_rows`); a plan prints each.
WITHOUT_ROWS = "analyzed_epochs_without_"
#: The rate series' key: the analyzed epochs with no row of the stop table.
WITHOUT_STOP_ROWS = f"{WITHOUT_ROWS}stop_rows"


def register_analyzed_keys() -> list[tuple[str, str, str]]:
    """The epochs the epoch register analyzes, as session keys
    ``(animal, session_date, epoch)``, sorted (the register alone, no
    database)."""
    register = read_register()
    analyzed = register.index[register["status"] == Status.ANALYZED]
    keys = []
    for name, epoch in analyzed:
        animal, date = parse_nwb_filename(name)
        keys.append((animal, str(date), str(epoch)))
    return sorted(keys)


def analyzed_without_rows(keys: Iterable[tuple]) -> dict:
    """The epochs the register analyzes that are not among a table's
    sessions ``keys``: ``sessions`` (``animal/session_date/epoch``) and
    ``n``, as a plan's ``source`` records them."""
    present = {tuple(k) for k in keys}
    absent = ["/".join(k) for k in register_analyzed_keys() if k not in present]
    return {"sessions": absent, "n": len(absent)}


def spread_sessions(
    keys: Sequence[tuple[str, str, str]], per_animal: int
) -> list[tuple[str, str, str]]:
    """``per_animal`` sessions of each animal, spread evenly over its
    sessions in sorted order (all of an animal with fewer)."""
    out = []
    for animal in sorted({key[0] for key in keys}):
        own = sorted(key for key in keys if key[0] == animal)
        if len(own) <= per_animal:
            out += own
            continue
        picks = np.unique(np.round(np.linspace(0, len(own) - 1, per_animal)))
        out += [own[int(i)] for i in picks]
    return out


def epoch_id(key: Sequence[str]) -> str:
    """A session's HPC epoch identifier, the key of its session-cache entry."""
    return format_epoch_identifier(nwb_file_name(key[0], key[1]), key[2], "HPC")


def read_session_table(path: Path) -> pd.DataFrame:
    """A table of ``tables.io.SWR_SOURCE_TABLES``
    (``analyzed_time.read_swr_table``) with its session columns as strings."""
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        read_swr_table,
    )

    table = read_swr_table(path)
    for column in SESSION_COLUMNS:
        table[column] = table[column].astype(str)
    return table


@dataclass
class Tables:
    """The rows' inputs, by session.

    Attributes
    ----------
    stops, events, excluded : dict of (animal, session_date, epoch) to DataFrame
    qvals : pd.DataFrame or None
    experiences_of : callable
        Session key -> its port experiences.
    inputs : dict of str to Path
        The table files read (hashed into the plan).
    source : dict
        What else the rows were read from, for the plan: the session cache's
        record and the register's analyzed epochs with no row of the stop
        table (:data:`WITHOUT_STOP_ROWS`).
    """

    stops: dict
    events: dict
    excluded: dict
    qvals: pd.DataFrame | None
    experiences_of: Callable
    inputs: dict
    source: dict = field(default_factory=dict)

    def session_keys(self) -> list[tuple]:
        """The sessions the tables hold (a plan's sessions are those the epoch
        register analyzes of these)."""
        return list(self.stops)

    def session(self, key: tuple) -> tuple:
        """A session's stops, events, port experiences and excluded time (no
        row where the session has none)."""
        some_events = next(iter(self.events.values()))
        none_excluded = pd.DataFrame(
            {
                **{c: pd.Series(dtype=object) for c in SESSION_COLUMNS},
                "start_time": pd.Series(dtype=float),
                "end_time": pd.Series(dtype=float),
            }
        )
        return (
            self.stops[key],
            self.events.get(key, some_events.iloc[:0]),
            self.experiences_of(key),
            self.excluded.get(key, none_excluded),
        )

    def visits(self, key: tuple) -> pd.DataFrame:
        """A session's visit covariates: those of its in-visit bins with no
        event counted (every analyzed visit, whatever the kind). The content
        series' rows and Figure S5a read them."""
        from continuum_swr_replay.analysis.replay_models.visit_covariates import (
            visit_covariates,
        )

        stops, events, experiences, excluded = self.session(key)
        bins = vr.cohort_rows(
            stops, events.iloc[:0], experiences, kind="SWR", excluded_intervals=excluded
        ).rows
        return visit_covariates(bins, experiences, self.qvals)


def cached_experiences(key: Sequence[str]) -> pd.DataFrame:
    """One session's port experiences, from the session cache only."""
    from continuum_swr_replay.analysis.event_tables import prepare_data

    return prepare_data.cached_port_experiences(epoch_id(key))


@functools.cache
def load_tables() -> Tables:
    """The canonical stop, event and qvals tables under the data root, with
    the excluded time of each session and its port experiences from the
    session cache only (no database); read once per process."""
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        excluded_intervals_by_session,
    )
    from continuum_swr_replay.analysis.event_tables import prepare_data
    from continuum_swr_replay.paths import table_path
    from continuum_swr_replay.tables.io import read_table

    inputs = {
        name: table_path(name) for name in ("stop_table", "event_table", "qvals_table")
    }
    stops = read_session_table(inputs["stop_table"])
    events = read_session_table(inputs["event_table"])
    keys = list(SESSION_COLUMNS)
    excluded = excluded_intervals_by_session(stops)
    by_session = dict(tuple(stops.groupby(keys, sort=True, observed=True)))
    return Tables(
        stops=by_session,
        events=dict(tuple(events.groupby(keys, sort=False, observed=True))),
        excluded=dict(tuple(excluded.groupby(keys, sort=False, observed=True))),
        qvals=read_table(inputs["qvals_table"]),
        experiences_of=cached_experiences,
        inputs=inputs,
        source={
            "session_cache": prepare_data.session_cache_record(
                [epoch_id(k) for k in by_session]
            ),
            WITHOUT_STOP_ROWS: analyzed_without_rows(by_session),
        },
    )


def read_event_arms() -> tuple[Path, dict]:
    """The event-arm table under the data root (its file, and its rows by
    session key, sorted)."""
    from continuum_swr_replay.paths import table_path

    path = table_path("event_arm_table")
    table = read_session_table(path)
    return path, dict(tuple(table.groupby(list(SESSION_COLUMNS), sort=True)))


#: The key, in the tables' ``source`` (and so in the plan's), of the
#: register's analyzed epochs that have no row of the event-arm table.
WITHOUT_EVENT_ARM_ROWS = f"{WITHOUT_ROWS}event_arm_rows"


@dataclass
class ContentTables:
    """The content rows' inputs, by session.

    Attributes
    ----------
    event_arms : dict of (animal, session_date, epoch) to DataFrame
        Each session's rows of the event-arm table.
    experiences_of : callable
        Session key -> its port experiences (the session cache).
    visits_of : callable
        Session key -> the rate series' visit covariates of the session
        (``visit_covariates.visit_covariates``).
    not_at_risk_of : callable
        (session key, kind) -> the event starts of the kind that the rate
        design does not count, with the design's reason
        (``visit_rate.not_at_risk_starts``; :func:`session_not_at_risk`).
    inputs : dict of str to Path
        The table files read (hashed into the plan).
    rate_source : dict
        What else the rows were read from (the rate series' tables' record).
    """

    event_arms: dict
    experiences_of: Callable
    visits_of: Callable
    not_at_risk_of: Callable
    inputs: dict
    rate_source: dict = field(default_factory=dict)

    def session_keys(self) -> list[tuple]:
        """The register's analyzed epochs and the table's sessions (the plan
        keeps those the register analyzes)."""
        return sorted(set(self.event_arms) | set(register_analyzed_keys()))

    @property
    def source(self) -> dict:
        """The record the plan keeps and the stages check: the rate series'
        tables' and the register's analyzed epochs with no row of the
        event-arm table (:data:`WITHOUT_EVENT_ARM_ROWS`, names and count)."""
        return {
            **self.rate_source,
            WITHOUT_EVENT_ARM_ROWS: analyzed_without_rows(self.event_arms),
        }


def session_not_at_risk(tables: Tables, key: tuple, kind: str) -> pd.DataFrame:
    """A session's event starts of ``kind`` that the rate design does not
    count (``visit_rate.not_at_risk_starts`` on the rate series' tables of the
    session, as its cohort step reads them)."""
    stops, events, experiences, excluded = tables.session(key)
    return vr.not_at_risk_starts(
        stops, events, experiences, kind=kind, excluded_intervals=excluded
    )


@functools.cache
def load_content_tables() -> ContentTables:
    """The event-arm table, the rate series' tables (for the visits) and the
    session cache's port experiences under the data root (no database); read
    once per process."""
    rate = load_tables()
    path, event_arms = read_event_arms()
    return ContentTables(
        event_arms=event_arms,
        experiences_of=rate.experiences_of,
        visits_of=rate.visits,
        not_at_risk_of=partial(session_not_at_risk, rate),
        inputs={**rate.inputs, "event_arm_table": path},
        rate_source=rate.source,
    )
