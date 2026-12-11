"""The behavioral session cache (``continuum_swr_replay.session_cache``): the table
build's ``--from-cache`` skips Spyglass through it, and the well visits are read
from it (``analysis.behavior.covariates.visit_intervals``).

The only per-session Spyglass fetch (movement trials, port experiences, and
``track_graph``) is pickled per
session on every full run and read back with ``--from-cache`` so a covariate-only
rebuild avoids ``load_data``. These tests pin the seam
(:func:`load_behavioral_context`) hermetically — no Spyglass or materialized tables —
by faking ``load_data`` and pointing the cache under a temporary data root.
"""

from __future__ import annotations

import pickle

import networkx as nx
import pandas as pd
import pytest

import continuum_swr_replay.data_loaders as dl
from continuum_swr_replay import session_cache as sc
from continuum_swr_replay.analysis.behavior.covariates import visit_intervals
from continuum_swr_replay.analysis.event_tables import table_runner
from scripts.tables import prepare_replay_content_data as prepare_cli


def _bouts(experiences):
    """One real bout per visit, from its first poke-in to its final poke-out."""
    n = len(experiences)
    return pd.DataFrame(
        {
            "experience_id": experiences["experience_id"].to_numpy(),
            "port": experiences["port"].to_numpy(),
            "start_time": experiences["first_poke_in_time"].to_numpy(dtype=float),
            "end_time": experiences["final_poke_out_time"].to_numpy(dtype=float),
            "head_x_median": [0.0] * n,
            "head_y_median": [0.0] * n,
            "port_x_cm": [0.0] * n,
            "port_y_cm": [0.0] * n,
            "distance_from_port_cm": [0.0] * n,
            "angle_from_port_deg": [0.0] * n,
            "filled_in": [False] * n,
            "n_samples": [10] * n,
            "is_real": [True] * n,
            "is_ignored": [False] * n,
        }
    )


def _classify(session, experiences, graph):
    """A stand-in for ``visit_end_rule.classify_session_bouts``: no bout ignored."""
    experiences = experiences.copy()
    experiences["last_nose_poke_out_time"] = experiences["final_poke_out_time"]
    experiences["n_ignored_bouts"] = 0
    return experiences, _bouts(experiences)


@pytest.fixture
def fake_session():
    return {
        "nwb_file_name": "fake20200101_.nwb",
        "epoch_name": "02_r1",
        "session_id": "fake20200101_02_r1_HPC",
    }


@pytest.fixture
def fake_payload():
    # The outcome-clock columns are what dates a cache entry: an entry without
    # them predates the clock and is rejected, so a payload standing in for a
    # current entry has to carry them.
    trials = pd.DataFrame(
        {
            "to_well": [0, 1, 2],
            "is_reward": [1, 0, 1],
            "reward_on_time": [10.0, float("nan"), 30.0],
            "outcome_known_time": [10.0, 20.3, 30.0],
            "movement_start_time": [5.0, 15.0, 25.0],
            "destination_first_poke_in_time": [9.8, 20.0, 29.8],
            "destination_first_poke_out_time": [10.3, 20.3, 30.3],
        }
    )
    experiences = pd.DataFrame(
        {
            "experience_id": [0],
            "movement_trial_number": pd.array([pd.NA], dtype="Int64"),
            "is_initial_experience": [True],
            "is_boundary_derived": [False],
            "outcome_observed": [True],
            "port": [0],
            "patch": [1],
            "arrival_time": [0.0],
            "departure_time": [2.0],
            "first_poke_in_time": [0.0],
            "first_poke_out_time": [2.0],
            "final_poke_out_time": [2.0],
            "n_physical_poke_bouts": [1],
            "last_nose_poke_out_time": [2.0],
            "n_ignored_bouts": [0],
            "reward_on_time": [float("nan")],
            "outcome_known_time": [1.0],
            "is_reward": [False],
        }
    )
    experiences.attrs.update(
        {
            "gap_recovered_pump_count": 0,
            "unmatched_pump_event_count": 0,
            "unmatched_pump_events": (),
            "unmatched_pump_event_times": (),
        }
    )
    g = nx.Graph()
    g.add_edge(0, 6)
    return trials, experiences, g


@pytest.fixture
def patched(processed_data_root, monkeypatch, fake_payload):
    """Point the default cache under a temporary data root and count/serve
    load_data calls."""
    calls = {"n": 0}
    trials, experiences, g = fake_payload

    def _fake_load_data(nwb, epoch, include=None):
        calls["n"] += 1
        return {
            "trials": trials,
            "port_experiences": experiences,
            "track_graph": g,
        }

    # `load_behavioral_context` imports `load_data` lazily from
    # `data_loaders` (kept out of module scope so importing session_cache
    # doesn't open DataJoint). Patch the name in the `data_loaders` __dict__
    # via setitem so we don't trigger its PEP-562 __getattr__ (which would
    # import spyglass) while setting up the fake.
    monkeypatch.setitem(dl.__dict__, "load_data", _fake_load_data)
    monkeypatch.setattr(table_runner, "classify_session_bouts", _classify)
    cache_dir = sc.session_cache_dir()
    cache_dir.mkdir(parents=True)
    return calls, cache_dir


def test_cold_calls_spyglass_and_writes_cache(patched, fake_session, fake_payload):
    calls, cache_dir = patched
    trials, experiences, g, hit = sc.load_behavioral_context(
        fake_session, from_cache=False, classify_bouts=_classify
    )
    assert calls["n"] == 1  # Spyglass hit
    assert hit is False
    pd.testing.assert_frame_equal(trials, fake_payload[0])
    pd.testing.assert_frame_equal(experiences, fake_payload[1])
    assert sc.behavioral_context_cache_path(fake_session).exists()


def test_warm_reads_cache_without_spyglass(patched, fake_session, fake_payload):
    calls, _ = patched
    # Prime the cache (one Spyglass call), then read it back.
    sc.load_behavioral_context(fake_session, from_cache=False, classify_bouts=_classify)
    assert calls["n"] == 1
    trials, experiences, g, hit = sc.load_behavioral_context(
        fake_session, from_cache=True, classify_bouts=_classify
    )
    assert calls["n"] == 1  # NO additional Spyglass call — served from cache
    assert hit is True
    pd.testing.assert_frame_equal(trials, fake_payload[0])
    pd.testing.assert_frame_equal(experiences, fake_payload[1])
    assert set(g.edges) == set(fake_payload[2].edges)  # track_graph round-trips


def test_from_cache_falls_back_when_missing(patched, fake_session):
    """--from-cache on an uncached session still loads (and caches) it — never dropped."""
    calls, cache_dir = patched
    _, _, _, hit = sc.load_behavioral_context(
        fake_session, from_cache=True, classify_bouts=_classify
    )
    assert calls["n"] == 1  # fell back to Spyglass
    assert hit is False
    assert sc.behavioral_context_cache_path(fake_session).exists()  # now cached


def test_cache_entry_without_the_outcome_clock_is_not_trusted(
    patched, fake_session, fake_payload
):
    """A pre-outcome-clock entry must be re-fetched, not silently reused.

    Such an entry resolves every reward-history covariate at poke-out rather
    than pump onset, and nothing downstream reveals it -- the run simply
    reports one more session than a Spyglass pass would. This is exactly how
    three ContFrag sessions ended up on the retired clock.
    """
    calls, cache_dir = patched
    trials, _, graph = fake_payload
    stale = trials.drop(columns=["reward_on_time", "outcome_known_time"])
    cache_path = sc.behavioral_context_cache_path(fake_session)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(
            {
                "cache_schema_version": sc.BEHAVIORAL_CONTEXT_CACHE_VERSION,
                "trials": stale,
                "track_graph": graph,
            },
            f,
        )

    got_trials, _, _, hit_cache = sc.load_behavioral_context(
        fake_session, from_cache=True, classify_bouts=_classify
    )

    assert not hit_cache, "a pre-outcome-clock entry was served as a cache hit"
    assert calls["n"] == 1, "Spyglass was not consulted for the rejected entry"
    assert "outcome_known_time" in got_trials.columns


def test_cache_entry_with_the_outcome_clock_is_trusted(
    patched, fake_session, fake_payload
):
    """The rejection must key on the outcome clock, not reject every entry."""
    calls, cache_dir = patched
    trials, experiences, graph = fake_payload
    assert "outcome_known_time" in trials.columns  # the condition under test
    cache_path = sc.behavioral_context_cache_path(fake_session)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(
            {
                "cache_schema_version": sc.BEHAVIORAL_CONTEXT_CACHE_VERSION,
                "trials": trials,
                "port_experiences": experiences,
                "poke_bouts": _bouts(experiences),
                "track_graph": graph,
            },
            f,
        )

    _, _, _, hit_cache = sc.load_behavioral_context(
        fake_session, from_cache=True, classify_bouts=_classify
    )

    assert hit_cache
    assert calls["n"] == 0, "Spyglass was consulted for a current cache entry"


def test_cache_entry_without_port_experiences_is_not_trusted(
    patched, fake_session, fake_payload
):
    """Destination-only history caches cannot masquerade as current inputs."""
    calls, cache_dir = patched
    trials, _, graph = fake_payload
    cache_path = sc.behavioral_context_cache_path(fake_session)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(
            {
                "cache_schema_version": sc.BEHAVIORAL_CONTEXT_CACHE_VERSION,
                "trials": trials,
                "track_graph": graph,
            },
            f,
        )

    got_trials, got_experiences, _, hit_cache = sc.load_behavioral_context(
        fake_session, from_cache=True, classify_bouts=_classify
    )

    assert not hit_cache
    assert calls["n"] == 1
    assert got_trials is not None
    assert got_experiences is not None
    assert got_experiences["is_initial_experience"].tolist()[0] is True


def test_legacy_cache_is_preserved_and_not_reused(patched, fake_session, fake_payload):
    """A prior cache remains available for comparison but cannot drive v4 tables."""
    calls, cache_dir = patched
    trials, experiences, graph = fake_payload
    legacy_path = cache_dir / f"{fake_session['session_id']}.pkl"
    with open(legacy_path, "wb") as f:
        pickle.dump(
            {
                "trials": trials,
                "port_experiences": experiences.drop(
                    columns=["is_boundary_derived", "outcome_observed"]
                ),
                "track_graph": graph,
            },
            f,
        )

    _, _, _, hit_cache = sc.load_behavioral_context(
        fake_session, from_cache=True, classify_bouts=_classify
    )

    assert not hit_cache
    assert calls["n"] == 1
    assert legacy_path.exists(), "the old comparison cache was overwritten"
    assert sc.behavioral_context_cache_path(fake_session).exists()


def test_previous_versioned_cache_is_not_overwritten(
    patched, fake_session, fake_payload
):
    calls, cache_dir = patched
    trials, experiences, graph = fake_payload
    previous_path = (
        cache_dir / "physical_dio_poke_trials_v2" / f"{fake_session['session_id']}.pkl"
    )
    previous_path.parent.mkdir(parents=True)
    with open(previous_path, "wb") as f:
        pickle.dump(
            {
                "cache_schema_version": "physical_dio_poke_trials_v2",
                "trials": trials,
                "port_experiences": experiences,
                "track_graph": graph,
            },
            f,
        )

    sc.load_behavioral_context(fake_session, from_cache=True, classify_bouts=_classify)

    assert calls["n"] == 1
    assert previous_path.exists()
    assert sc.behavioral_context_cache_path(fake_session).exists()


def test_v4_cache_is_preserved_when_v6_is_written(patched, fake_session, fake_payload):
    """A newer cache version makes a sibling cache, not a rewrite of v4."""
    calls, cache_dir = patched
    trials, experiences, graph = fake_payload
    previous_path = (
        cache_dir / "comrie_photogate_trials_v4" / f"{fake_session['session_id']}.pkl"
    )
    previous_path.parent.mkdir(parents=True)
    with open(previous_path, "wb") as f:
        pickle.dump(
            {
                "cache_schema_version": "comrie_photogate_trials_v4",
                "trials": trials,
                "port_experiences": experiences,
                "track_graph": graph,
            },
            f,
        )

    sc.load_behavioral_context(fake_session, from_cache=True, classify_bouts=_classify)

    assert (
        sc.BEHAVIORAL_CONTEXT_CACHE_VERSION
        == "comrie_photogate_trials_v6_whole_interval"
    )
    assert calls["n"] == 1
    assert previous_path.exists()
    assert sc.behavioral_context_cache_path(fake_session).exists()
    assert sc.behavioral_context_cache_path(fake_session) != previous_path


@pytest.mark.parametrize(
    "invalid_attrs",
    [
        {},
        {
            "gap_recovered_pump_count": 0,
            "unmatched_pump_event_count": 1,
            "unmatched_pump_events": (),
            "unmatched_pump_event_times": (),
        },
    ],
)
def test_cache_entry_without_valid_pump_audit_is_not_trusted(
    patched, fake_session, fake_payload, invalid_attrs
):
    calls, _ = patched
    trials, experiences, graph = fake_payload
    stale_experiences = experiences.copy()
    stale_experiences.attrs = invalid_attrs
    cache_path = sc.behavioral_context_cache_path(fake_session)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(
            {
                "cache_schema_version": sc.BEHAVIORAL_CONTEXT_CACHE_VERSION,
                "trials": trials,
                "port_experiences": stale_experiences,
                "track_graph": graph,
            },
            f,
        )

    _, got_experiences, _, hit_cache = sc.load_behavioral_context(
        fake_session, from_cache=True, classify_bouts=_classify
    )

    assert not hit_cache
    assert calls["n"] == 1
    assert got_experiences.attrs["unmatched_pump_event_count"] == 0


def test_canonical_build_aborts_instead_of_publishing_a_partial_session_set(
    monkeypatch, tmp_path
):
    session = {
        "nwb_file_name": "rat20200101_.nwb",
        "epoch_name": "02_r1",
        "session_id": "rat20200101_02_r1_HPC",
    }
    monkeypatch.setattr(
        prepare_cli, "find_sessions", lambda max_per_animal=None: [session]
    )
    monkeypatch.setattr(prepare_cli, "load_contingency", lambda path: None)

    def fail_session(*args, **kwargs):
        raise ValueError("physical-poke chain mismatch")

    monkeypatch.setattr(prepare_cli, "build_session_tables", fail_session)

    with pytest.raises(RuntimeError, match="No scientific tables were written"):
        prepare_cli.main(["--output-dir", str(tmp_path / "candidate")])
    assert not (tmp_path / "candidate").exists()


def test_cache_only_population_reuses_valid_entries_and_writes_no_tables(
    patched, fake_session, tmp_path
):
    calls, _ = patched
    sc.load_behavioral_context(fake_session, from_cache=False, classify_bouts=_classify)
    assert calls["n"] == 1

    table_runner.populate_behavioral_context_cache([fake_session], from_cache=True)

    assert calls["n"] == 1, "a valid versioned cache should not be re-fetched"
    assert not list(tmp_path.glob("*.parquet"))


def test_cache_only_population_fails_if_any_session_is_unavailable(monkeypatch):
    sessions = [
        {
            "nwb_file_name": "rat20200101_.nwb",
            "epoch_name": "02_r1",
            "session_id": "rat20200101_02_r1_HPC",
        },
        {
            "nwb_file_name": "rat20200102_.nwb",
            "epoch_name": "02_r1",
            "session_id": "rat20200102_02_r1_HPC",
        },
    ]

    def one_missing(session, *, from_cache, cache_dir=None, classify_bouts=None):
        if "20200102" in session["nwb_file_name"]:
            return None, None, None, False
        return (
            pd.DataFrame({"trial": [0]}),
            pd.DataFrame({"visit": [0]}),
            object(),
            False,
        )

    monkeypatch.setattr(table_runner, "load_behavioral_context", one_missing)

    with pytest.raises(RuntimeError, match="1 of 2 session"):
        table_runner.populate_behavioral_context_cache(sessions, from_cache=True)


def test_well_visit_times_reads_the_visits_from_the_cache(patched, fake_session):
    calls, _ = patched
    sc.load_behavioral_context(fake_session, from_cache=False, classify_bouts=_classify)
    arrivals, departures = visit_intervals.well_visit_times(
        fake_session["session_id"], visit_end=sc.VISIT_END_FINAL_BEAM_BREAK
    )
    assert calls["n"] == 1  # served from the cache
    assert arrivals.tolist() == [0.0]
    assert departures.tolist() == [2.0]


def test_analyzed_visits_are_the_settings_visits_and_the_active_exclusions(
    patched, fake_session, monkeypatch
):
    sc.load_behavioral_context(fake_session, from_cache=False, classify_bouts=_classify)
    monkeypatch.setattr(
        visit_intervals, "active_epoch_exclusions", lambda epoch: f"of {epoch}"
    )
    epoch = fake_session["session_id"]
    for end in sc.VISIT_ENDS:
        monkeypatch.setattr(sc, "VISIT_END", end)
        arrivals, departures, exclusions = visit_intervals.analyzed_visits(epoch)
        expected = visit_intervals.well_visit_times(epoch, visit_end=end)
        assert arrivals.tolist() == expected[0].tolist()
        assert departures.tolist() == expected[1].tolist()
        assert exclusions == f"of {epoch}"


def test_well_visit_times_refuse_a_missing_entry_and_never_fetch(patched, fake_session):
    calls, cache_dir = patched
    with pytest.raises(FileNotFoundError, match="no session cache entry"):
        visit_intervals.well_visit_times(
            fake_session["session_id"], visit_end=sc.VISIT_END_FINAL_BEAM_BREAK
        )
    assert calls["n"] == 0  # Spyglass was not asked
    assert not any(cache_dir.rglob("*.pkl"))  # and nothing was written


def test_well_visit_times_refuse_an_off_contract_entry_and_leave_it(
    patched, fake_session
):
    calls, _ = patched
    sc.load_behavioral_context(fake_session, from_cache=False, classify_bouts=_classify)
    path = sc.behavioral_context_cache_path(fake_session)
    with path.open("rb") as f:
        entry = pickle.load(f)
    entry["cache_schema_version"] = "an older contract"
    with path.open("wb") as f:
        pickle.dump(entry, f)
    written = path.read_bytes()
    with pytest.raises(ValueError, match="off the current behavioral-context"):
        visit_intervals.well_visit_times(
            fake_session["session_id"], visit_end=sc.VISIT_END_FINAL_BEAM_BREAK
        )
    assert calls["n"] == 1  # only the priming call
    assert path.read_bytes() == written  # the entry is not rewritten


def test_cached_port_experiences_read_the_entry_and_refuse_a_miss(
    patched, fake_session
):
    calls, cache_dir = patched
    with pytest.raises(FileNotFoundError, match="no session cache entry"):
        sc.cached_port_experiences(fake_session["session_id"])
    assert calls["n"] == 0 and not any(cache_dir.rglob("*.pkl"))
    _, experiences, _, _ = sc.load_behavioral_context(
        fake_session, from_cache=False, classify_bouts=_classify
    )
    pd.testing.assert_frame_equal(
        sc.cached_port_experiences(fake_session["session_id"]), experiences
    )
    assert calls["n"] == 1  # served from the cache


def _write_entry(cache_dir, session, payload, departure):
    """A current cache entry under ``cache_dir`` whose one visit ends at ``departure``."""
    trials, experiences, graph = payload
    experiences = experiences.copy()
    experiences[
        [
            "departure_time",
            "first_poke_out_time",
            "final_poke_out_time",
            "last_nose_poke_out_time",
        ]
    ] = departure
    path = sc.behavioral_context_cache_path(session, cache_dir=cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(
            {
                "cache_schema_version": sc.BEHAVIORAL_CONTEXT_CACHE_VERSION,
                "trials": trials,
                "port_experiences": experiences,
                "poke_bouts": _bouts(experiences),
                "track_graph": graph,
            },
            f,
        )


def test_each_read_reads_the_folder_it_is_given_and_otherwise_the_default(
    processed_data_root, fake_session, fake_payload
):
    """Two reads in one process with two folders read their own; a read given
    no folder reads the default, also after a read that was given one."""
    epoch = fake_session["session_id"]
    first, second = processed_data_root / "first", processed_data_root / "second"
    default = sc.session_cache_dir()
    assert default == processed_data_root / "replay_content" / "_session_cache"
    for folder, departure in ((first, 2.0), (second, 3.0), (default, 4.0)):
        _write_entry(folder, fake_session, fake_payload, departure)

    assert visit_intervals.well_visit_times(
        epoch, cache_dir=first, visit_end=sc.VISIT_END_FINAL_BEAM_BREAK
    )[1].tolist() == [2.0]
    assert visit_intervals.well_visit_times(
        epoch, cache_dir=second, visit_end=sc.VISIT_END_FINAL_BEAM_BREAK
    )[1].tolist() == [3.0]
    assert visit_intervals.well_visit_times(
        epoch, visit_end=sc.VISIT_END_FINAL_BEAM_BREAK
    )[1].tolist() == [4.0]
    departures = sc.cached_port_experiences(epoch, cache_dir=first)["departure_time"]
    assert departures.tolist() == [2.0]
    assert sc.cached_port_experiences(epoch)["departure_time"].tolist() == [4.0]
    version = sc.BEHAVIORAL_CONTEXT_CACHE_VERSION
    assert sc.session_cache_record([epoch], cache_dir=first)["path"] == str(
        first / version
    )
    assert sc.session_cache_record([epoch])["path"] == str(default / version)
    assert (
        sc.session_cache_record([epoch], cache_dir=first)["sha256"]
        != sc.session_cache_record([epoch])["sha256"]
    )


def test_the_table_build_leaves_the_default_cache_folder_unchanged(
    processed_data_root, monkeypatch, tmp_path
):
    """The table driver's --behavior-cache-dir travels down its calls; a later
    read in the same process still reads the default folder."""
    session = {
        "nwb_file_name": "rat20200101_.nwb",
        "epoch_name": "02_r1",
        "session_id": "rat20200101_02_r1_HPC",
    }
    monkeypatch.setattr(
        prepare_cli, "find_sessions", lambda max_per_animal=None: [session]
    )
    monkeypatch.setattr(prepare_cli, "load_contingency", lambda path: None)
    seen = []

    def read_context(session, *, from_cache, cache_dir=None, classify_bouts=None):
        seen.append(cache_dir)
        return None, None, None, False

    monkeypatch.setattr(table_runner, "load_behavioral_context", read_context)
    default = sc.session_cache_dir()
    given = tmp_path / "given_cache"

    with pytest.raises(RuntimeError, match="1 of 1 session"):
        prepare_cli.main(
            [
                "--output-dir",
                str(tmp_path / "out"),
                "--behavior-cache-dir",
                str(given),
                "--cache-only",
            ]
        )

    assert seen == [given.resolve()]
    assert sc.session_cache_dir() == default


def test_the_entry_keeps_both_ends_and_the_classified_bouts(patched, fake_session):
    sc.load_behavioral_context(fake_session, from_cache=False, classify_bouts=_classify)
    with sc.behavioral_context_cache_path(fake_session).open("rb") as f:
        entry = pickle.load(f)
    assert entry["cache_schema_version"] == sc.BEHAVIORAL_CONTEXT_CACHE_VERSION
    assert {"last_nose_poke_out_time", "n_ignored_bouts"} <= set(
        entry["port_experiences"].columns
    )
    pd.testing.assert_frame_equal(
        sc.cached_entry(fake_session["session_id"])["poke_bouts"], entry["poke_bouts"]
    )


def test_a_fetch_without_the_bout_classifier_writes_nothing(patched, fake_session):
    with pytest.raises(ValueError, match="pass classify_bouts"):
        sc.load_behavioral_context(fake_session, from_cache=False)
    assert not sc.behavioral_context_cache_path(fake_session).exists()


def test_an_entry_of_the_previous_version_is_refused_with_rebuild(
    patched, fake_session, fake_payload
):
    """A v4 entry (no visit ends, no bouts) stamped as current is refused by the
    readers, and the message says to rebuild the cache."""
    trials, experiences, graph = fake_payload
    path = sc.behavioral_context_cache_path(fake_session)
    path.parent.mkdir(parents=True, exist_ok=True)
    for entry, problem in (
        (
            {
                "cache_schema_version": "comrie_photogate_trials_v4",
                "trials": trials,
                "port_experiences": experiences,
                "poke_bouts": _bouts(experiences),
                "track_graph": graph,
            },
            "off the current behavioral-context contract",
        ),
        (
            {
                "cache_schema_version": sc.BEHAVIORAL_CONTEXT_CACHE_VERSION,
                "trials": trials,
                "port_experiences": experiences.drop(
                    columns=["last_nose_poke_out_time", "n_ignored_bouts"]
                ),
                "poke_bouts": _bouts(experiences),
                "track_graph": graph,
            },
            "missing last_nose_poke_out_time, n_ignored_bouts",
        ),
        (
            {
                "cache_schema_version": sc.BEHAVIORAL_CONTEXT_CACHE_VERSION,
                "trials": trials,
                "port_experiences": experiences,
                "track_graph": graph,
            },
            "no classified poke bouts",
        ),
        (
            {
                "cache_schema_version": sc.BEHAVIORAL_CONTEXT_CACHE_VERSION,
                "trials": trials,
                "port_experiences": experiences,
                "poke_bouts": _bouts(experiences).assign(end_time=1.5),
                "track_graph": graph,
            },
            "disagree with its visits' final_poke_out_time",
        ),
    ):
        with path.open("wb") as f:
            pickle.dump(entry, f)
        with pytest.raises(ValueError, match=problem) as refused:
            sc.cached_port_experiences(fake_session["session_id"])
        assert "rebuild the behavioral-context cache" in str(refused.value)


def test_the_record_holds_the_entries_digest_and_a_refreshed_cache_reads_stale(
    patched, fake_session
):
    """The record is the entries' digest (the visit's end is in the record of
    the rules, ``analysis_rules``)."""
    sc.load_behavioral_context(fake_session, from_cache=False, classify_bouts=_classify)
    epochs = [fake_session["session_id"]]
    record = sc.session_cache_record(epochs)
    assert set(record) == {"path", "n_files", "sha256"}
    assert sc.session_cache_staleness({"session_cache": record}, epochs, "out") is None
    changed = {**record, "sha256": "0" * 64}
    assert "other well visits" in sc.session_cache_staleness(
        {"session_cache": changed}, epochs, "out"
    )


def test_an_entry_keeps_the_visit_end_rules_it_was_made_with(patched, fake_session):
    """The classifier's constants (its bouts' ``attrs``) are the entry's
    ``visit_end_rules``; an entry with malformed ones is off the contract and
    fetched again; one without them is read (an output made from it records
    none)."""
    calls, _ = patched
    rules = {"turned_around_distance_cm": 12.0}

    def classify(session, experiences, graph):
        experiences, bouts = _classify(session, experiences, graph)
        bouts.attrs[sc.VISIT_END_RULES] = rules
        return experiences, bouts

    sc.load_behavioral_context(fake_session, from_cache=False, classify_bouts=classify)
    path = sc.behavioral_context_cache_path(fake_session)
    entry = pickle.loads(path.read_bytes())
    assert entry[sc.VISIT_END_RULES] == rules
    assert sc.entries_visit_end_rules([fake_session["session_id"]]) == rules

    entry[sc.VISIT_END_RULES] = "twelve"
    path.write_bytes(pickle.dumps(entry))
    sc.load_behavioral_context(fake_session, from_cache=True, classify_bouts=_classify)
    assert calls["n"] == 2  # off the contract: fetched again
    entry = pickle.loads(path.read_bytes())
    assert entry[sc.VISIT_END_RULES] is None  # the stand-in records none
    sc.load_behavioral_context(fake_session, from_cache=True, classify_bouts=_classify)
    assert calls["n"] == 2  # read as usual
    assert sc.entries_visit_end_rules([fake_session["session_id"]]) is None
