"""Every detector's events against every other detector's, on a run small enough
to check by hand."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.detector_comparison import (
    agreement_matrix as agreement,
)
from continuum_swr_replay.analysis.detector_comparison import (
    nonlocal_comparison as comparison,
)

DETECTORS = ("state_space", "kay", "mua")


def _memberships() -> pd.DataFrame:
    """Kay events against MUA, as (animal, epoch, matched).

    Animal a: epoch e1 has 1 of 4 matched and e2 2 of 2, so its share is the
    mean of 0.25 and 1 (not the pooled 3 of 6). Animal b: 1 of 2 in its one
    epoch. MUA events against Kay: animal a alone, 1 of 1.
    """
    rows = [
        ("a", "e1", "kay", "mua", True),
        ("a", "e1", "kay", "mua", False),
        ("a", "e1", "kay", "mua", False),
        ("a", "e1", "kay", "mua", False),
        ("a", "e2", "kay", "mua", True),
        ("a", "e2", "kay", "mua", True),
        ("b", "e1", "kay", "mua", True),
        ("b", "e1", "kay", "mua", False),
        ("a", "e1", "mua", "kay", True),
    ]
    frame = pd.DataFrame(
        rows, columns=["animal", "epoch", "detector", "other_detector", "matched"]
    )
    return frame.assign(day=1)


def test_the_matrix_takes_each_epoch_then_each_animal_for_every_ordered_pair():
    matrix = agreement.agreement_matrix(_memberships(), DETECTORS)
    # every ordered pair, the sources in the detectors' order
    assert list(matrix.index) == [
        ("state_space", "kay"),
        ("state_space", "mua"),
        ("kay", "state_space"),
        ("kay", "mua"),
        ("mua", "state_space"),
        ("mua", "kay"),
    ]
    kay_mua = matrix.loc[("kay", "mua")]
    np.testing.assert_allclose(kay_mua["animals"], [0.625, 0.5])
    assert kay_mua["animal_mean"] == pytest.approx(0.5625)
    assert kay_mua["n_events"] == 8
    # the other direction is its own share: the matrix is not symmetric
    mua_kay = matrix.loc[("mua", "kay")]
    assert mua_kay["animal_mean"] == 1.0 and mua_kay["n_events"] == 1
    # a pair with no event has no share
    empty = matrix.loc[("state_space", "kay")]
    assert np.isnan(empty["animal_mean"])
    assert len(empty["animals"]) == 0 and empty["n_events"] == 0


def test_the_nonlocal_row_and_column_are_figure_2es_statistics():
    """The row of the non-local detector is ``nonlocal_events_overlapped`` and
    its column ``events_overlapping_nonlocal``, on the same memberships."""
    rows = [
        ("a", "e1", "state_space", "kay", True),
        ("a", "e1", "state_space", "kay", False),
        ("a", "e2", "state_space", "kay", True),
        ("b", "e1", "state_space", "kay", False),
        ("a", "e1", "kay", "state_space", True),
        ("b", "e1", "kay", "state_space", True),
        ("b", "e1", "kay", "state_space", False),
    ]
    memberships = pd.DataFrame(
        rows, columns=["animal", "epoch", "detector", "other_detector", "matched"]
    ).assign(day=1)
    matrix = agreement.agreement_matrix(memberships, ("state_space", "kay"))
    from_nonlocal = memberships[memberships["detector"] == "state_space"]
    from_kay = memberships[memberships["detector"] == "kay"]
    assert matrix.loc[("state_space", "kay"), "animal_mean"] == pytest.approx(
        comparison.nonlocal_events_overlapped(from_nonlocal, ("kay",)).loc[
            "kay", "animal_mean"
        ]
    )
    assert matrix.loc[("state_space", "kay"), "animal_mean"] == pytest.approx(0.375)
    assert matrix.loc[("kay", "state_space"), "animal_mean"] == pytest.approx(
        comparison.events_overlapping_nonlocal(from_kay, ("kay",)).loc[
            "kay", "animal_mean"
        ]
    )
    assert matrix.loc[("kay", "state_space"), "animal_mean"] == pytest.approx(0.75)


def test_the_matrix_detectors_are_the_nonlocal_detector_then_figure_2es():
    assert agreement.MATRIX_DETECTORS == (
        "state_space",
        *comparison.FIGURE_DETECTORS,
    )
    assert "memoryless_criteria" not in agreement.MATRIX_DETECTORS


def _key(detector: str, native: object) -> str:
    return f"{detector}:a1_02_r1:{native}"


def _write_run(run_dir) -> pd.DataFrame:
    """One ok epoch, ``a``, with one well visit from 10 s to 20 s, and its
    directional table.

    Non-local events 1 (starts inside the visit by its start, but not
    selected), 2 (selected) and 3 (selected); Kay events k1 (starts at 12 s,
    inside), k2 (at 25 s, outside) and k3 (inside, its membership against MUA
    unknown); MUA event m1 (inside). A failed epoch ``b`` holds one more Kay
    event, and the ok epoch a membership against a detector not asked for.
    """
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps({"epochs": {"a": {"status": "ok"}, "b": {"status": "failed"}}})
    )
    events = {
        _key("state_space", 1): ("state_space", 11.0),
        _key("state_space", 2): ("state_space", 12.0),
        _key("state_space", 3): ("state_space", 13.0),
        _key("kay", "k1"): ("kay", 12.0),
        _key("kay", "k2"): ("kay", 25.0),
        _key("kay", "k3"): ("kay", 15.0),
        _key("mua", "m1"): ("mua", 14.0),
    }
    session = {"animal": "a", "day": 1, "epoch": "02_r1"}
    pd.DataFrame(
        {
            **session,
            "detector": [detector for detector, _ in events.values()],
            "event_key": list(events),
            "event_start_s": [start for _, start in events.values()],
            "event_end_s": [start + 0.02 for _, start in events.values()],
        }
    ).to_parquet(run_dir / "a_features.parquet")
    rows = [
        # event, other detector, inside the shared exposure, membership
        (_key("state_space", 1), "kay", True, "matched"),
        (_key("state_space", 2), "kay", True, "matched"),
        (_key("state_space", 3), "kay", True, "unmatched"),
        (_key("state_space", 1), "mua", True, "unmatched"),
        (_key("state_space", 2), "mua", True, "unmatched"),
        (_key("state_space", 3), "mua", True, "matched"),
        (_key("kay", "k1"), "state_space", True, "matched"),
        (_key("kay", "k2"), "state_space", True, "unmatched"),
        (_key("kay", "k3"), "state_space", True, "matched"),
        (_key("kay", "k1"), "mua", True, "unmatched"),
        (_key("kay", "k2"), "mua", True, "matched"),
        (_key("kay", "k3"), "mua", False, "unknown"),
        (_key("mua", "m1"), "state_space", True, "matched"),
        (_key("mua", "m1"), "kay", True, "unmatched"),
        (_key("kay", "k1"), "yu", True, "matched"),
    ]
    memberships = pd.DataFrame(
        rows,
        columns=["event_key", "other_detector", "within_shared_exposure", "membership"],
    )
    memberships = memberships.assign(
        **session,
        detector=[events[key][0] for key in memberships["event_key"]],
        matched=memberships["membership"] == "matched",
        n_counterparts=0,
    )
    memberships.to_parquet(run_dir / "a_pair_membership.parquet")
    memberships.iloc[[6]].assign(event_key=_key("kay", "k9")).to_parquet(
        run_dir / "b_pair_membership.parquet"
    )
    # the directional counts of every known membership, over every event
    return pd.DataFrame(
        {
            "source_detector": ["state_space", "state_space", "kay", "kay", "mua", "mua"],
            "target_detector": ["kay", "mua", "state_space", "mua", "state_space", "kay"],
            "n_eligible": [3, 3, 3, 2, 1, 1],
            "n_matched": [2, 1, 2, 1, 1, 0],
        }
    )  # fmt: skip


VISITS = {"a": (np.array([10.0]), np.array([20.0]))}


def test_the_memberships_are_checked_over_every_event_then_cut_to_the_visits(tmp_path):
    directional = _write_run(tmp_path / "run")
    read = agreement.read_memberships(
        tmp_path / "run", directional, VISITS, [2, 3], DETECTORS
    )
    kept = {
        (key.rsplit(":", 1)[-1], other): matched
        for key, other, matched in zip(
            read["event_key"], read["other_detector"], read["matched"], strict=True
        )
    }
    # non-local event 1 is not selected; k2 starts after the visit's final
    # poke-out; k3's membership against MUA is unknown; the failed epoch's k9
    # and the membership against Yu are not read
    assert kept == {
        ("2", "kay"): True,
        ("3", "kay"): False,
        ("2", "mua"): False,
        ("3", "mua"): True,
        ("k1", "state_space"): True,
        ("k3", "state_space"): True,
        ("k1", "mua"): False,
        ("m1", "state_space"): True,
        ("m1", "kay"): False,
    }
    matrix = agreement.agreement_matrix(read, DETECTORS)
    assert matrix["animal_mean"].to_dict() == {
        ("state_space", "kay"): 0.5,
        ("state_space", "mua"): 0.5,
        ("kay", "state_space"): 1.0,
        ("kay", "mua"): 0.0,
        ("mua", "state_space"): 1.0,
        ("mua", "kay"): 0.0,
    }


def test_memberships_that_do_not_give_the_directional_counts_are_refused(tmp_path):
    directional = _write_run(tmp_path / "run")
    other = directional.copy()
    other.loc[3, "n_matched"] = 2
    with pytest.raises(ValueError, match="directional counts"):
        agreement.read_memberships(tmp_path / "run", other, VISITS, [2, 3], DETECTORS)
    # a pair the table counts and the memberships lack is refused too
    more = pd.concat(
        [
            directional,
            pd.DataFrame(
                {
                    "source_detector": ["mua"],
                    "target_detector": ["yu"],
                    "n_eligible": [1],
                    "n_matched": [0],
                }
            ),
        ]
    )
    agreement.read_memberships(tmp_path / "run", more, VISITS, [2, 3], DETECTORS)
    with pytest.raises(ValueError, match="directional counts"):
        agreement.read_memberships(
            tmp_path / "run",
            directional[directional["source_detector"] != "mua"],
            VISITS,
            [2, 3],
            DETECTORS,
        )


def test_an_event_without_a_features_row_is_refused(tmp_path):
    directional = _write_run(tmp_path / "run")
    features = pd.read_parquet(tmp_path / "run" / "a_features.parquet")
    features[features["event_key"] != _key("mua", "m1")].to_parquet(
        tmp_path / "run" / "a_features.parquet"
    )
    with pytest.raises(ValueError, match="no row in the run's features"):
        agreement.read_memberships(
            tmp_path / "run", directional, VISITS, [2, 3], DETECTORS
        )
