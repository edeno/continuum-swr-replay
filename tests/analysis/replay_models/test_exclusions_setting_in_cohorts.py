"""A run of analysis-only intervals pinned, one of which covers a whole visit:
the run's setting of the active analysis exclusions reaches the bins and a
simulated response's events (``rate.simulation.simulated_cohort``), and the
visit covariates the content series joins to its events
(``visit_tables.Tables.visits``) hold every visit, so that the covered visit's
events are joined before they leave."""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_definition import analysis_exclusions as ax
from continuum_swr_replay.analysis.event_definition.swr_source import (
    swr_epoch_id_of_session,
)
from continuum_swr_replay.analysis.event_tables.exclusion_labels import (
    attach_exclusion_labels,
)
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import simulation as sr
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    PORT_BELIEFS,
    PORT_VARIANCES,
    QVALS_COVARIATES,
    QVALS_TRIAL,
    VISIT_COLUMNS,
    visit_covariates,
)
from continuum_swr_replay.analysis.replay_models.visit_tables import Tables
from tests.support._event_history_simulation import simulate_session
from tests.support._swr_inventory_fixtures import (
    use_analysis_only_run,
    write_analysis_only_run,
)

#: The columns ``visit_covariates`` reads of the q values' table.
QVALS_COLUMNS = (
    "stop_id",
    QVALS_TRIAL,
    "chosen_arm",
    "trial_reward",
    *QVALS_COVARIATES,
    *PORT_BELIEFS,
    *PORT_VARIANCES,
)
KEY = ("chimi", "20200101", "02_r1")


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    """A simulated session, its events labeled as the table build labels them,
    and the visit that one interval of an active reason covers."""
    s = simulate_session(KEY, n_visits=30, seed=3)
    visit = s.port_experiences.iloc[10]
    interval = (
        float(visit["arrival_time"]) - 0.05,
        float(visit["departure_time"]) + 0.05,
        ax.DEFAULT_ACTIVE_REASONS[0],
    )
    run = write_analysis_only_run(tmp_path, {swr_epoch_id_of_session(*KEY): [interval]})
    use_analysis_only_run(monkeypatch, run)
    events = attach_exclusion_labels(s.events, "event_start_s", "event_end_s")
    return s, events, int(visit["experience_id"])


def _visits(rows) -> set[int]:
    return set(rows[rate_models.UNIT].astype(int))


def _rate_rows(s, events, kind, exclusions):
    return vc.cohort_rows(
        s.stop_table,
        events,
        s.port_experiences,
        kind=kind,
        excluded_intervals=s.excluded_intervals,
        visit_time_cap_s=None,
        active_exclusions=exclusions,
    ).rows


def test_the_visit_covariates_hold_the_visit_an_exclusion_covers(pinned):
    s, events, covered = pinned
    tables = Tables(
        stops={KEY: s.stop_table},
        events={KEY: events},
        excluded={KEY: s.excluded_intervals},
        # no behavior-model row: every visit stays, its q values missing
        qvals=pd.DataFrame(columns=list(QVALS_COLUMNS), dtype=float),
        experiences_of=lambda key: s.port_experiences,
        inputs={},
    )
    visits = tables.visits(KEY)
    cut, whole = (_rate_rows(s, events, "SWR", ex) for ex in (None, ()))
    assert _visits(cut) == _visits(whole) - {covered}
    assert _visits(visits) == _visits(whole)
    # and a visit that keeps its bins has the covariates those bins give it
    of_cut = visit_covariates(cut, s.port_experiences, tables.qvals)
    kept = visits[visits["well_visit_id"].astype(int) != covered]
    pd.testing.assert_frame_equal(
        kept[list(VISIT_COLUMNS)].reset_index(drop=True),
        of_cut[list(VISIT_COLUMNS)].reset_index(drop=True),
        check_dtype=False,
    )


def test_a_simulated_cohort_is_made_with_the_runs_exclusions(pinned):
    s, events, covered = pinned
    for exclusions, has_it in ((None, False), ((), True)):
        settings = rate_models.VisitRateSettings(
            analysis_exclusions=exclusions, visit_time_cap_s=None
        )
        rate, drawn, _ = sr.simulated_cohort(
            {KEY: (s.stop_table, s.port_experiences, s.excluded_intervals)},
            events.iloc[:0],
            None,
            "nothing_planted",
            5,
            animal=KEY[0],
            fit_bys=("animal",),
            settings=settings,
        )
        labeled = sr.table_events(drawn[KEY])
        for kind in ("SWR", "No SWR"):
            rows = rate[kind][KEY].rows
            assert (covered in _visits(rows)) is has_it
            # the rows are those the real path makes of the same events
            again = _rate_rows(s, labeled, kind, exclusions)
            assert rows.equals(again[rows.columns])
        # every drawn event is kept, labeled for its window
        inside = drawn[KEY]["well_visit_id"].astype(int) == covered
        assert (drawn[KEY].loc[inside, ax.LABEL_COLUMN] != "").all()
