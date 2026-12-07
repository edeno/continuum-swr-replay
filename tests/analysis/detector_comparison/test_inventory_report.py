"""The inventory comparison report's tables: per-session values and animal pools.

The rules are checked on per-epoch tables built by hand with the runner's own
columns and dtypes: an animal pools its sessions by summing counts, never by
averaging their proportions; a session where the comparison was unavailable is
left out of the pool and listed; an ``unknown`` membership is never counted as
``unmatched``. The report run on the tables the runner itself writes is tested in
``tests/scripts/detector_comparison/test_report_inventory_comparison.py``.
"""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay.analysis.detector_comparison import (
    inventory_report as report,
)
from tests.analysis.detector_comparison.test_inventory_pooling import rows, session

TWO_SESSIONS = [
    # 9 of 10 and 9 of 90: the counts pool to 18 of 100, the proportions
    # average to 0.5
    session("02_r1", n_source_events=10, n_eligible=10, n_matched=9),
    session("04_r2", n_source_events=95, n_eligible=90, n_excluded=5, n_matched=9),
]


def directional(records: list[dict]) -> pd.DataFrame:
    return rows(
        "directional",
        [
            {
                "source_detector": "state_space",
                "target_detector": "kay",
                "proportion_matched": record["n_matched"] / record["n_eligible"],
                **record,
            }
            for record in records
        ],
    )


class TestAnAnimalPoolsItsSessions:
    def test_the_swr_matrix_fraction_is_over_the_summed_eligible(self):
        matrix = rows(
            "swr_matrix",
            [
                session(
                    epoch,
                    cohort="state_space",
                    swr_definition="kay",
                    n_eligible=eligible,
                    n_non_swr=non_swr,
                    n_swr=eligible - non_swr,
                    available=available,
                )
                for epoch, eligible, non_swr, available in (
                    ("02_r1", 4, 1, True),
                    ("04_r2", 16, 12, True),
                    ("06_r3", 0, 0, False),
                )
            ],
        )

        row = report.swr_matrix_by_animal(matrix).iloc[0]
        assert (row.n_eligible, row.n_non_swr) == (20, 13)
        assert row.non_swr_fraction == pytest.approx(13 / 20)
        assert row.unavailable_sessions == "sim20200101_06_r3"


class TestTheLabelTablesPoolOnTheMatrixPopulation:
    """Paired labels and definition disagreement pool the sessions the SWR
    matrix pools, cohort by cohort, and list the others."""

    MATRIX = rows(
        "swr_matrix",
        [
            session(
                epoch,
                cohort=cohort,
                swr_definition="kay",
                available=not (epoch == "04_r2" and cohort == "memoryless"),
            )
            for epoch in ("02_r1", "04_r2")
            for cohort in ("memoryless", "state_space")
        ],
    )

    def test_paired_labels_leave_a_session_without_both_populations(self):
        paired = rows(
            "paired_labels",
            [
                session(
                    epoch,
                    swr_definition="kay",
                    detector_a="memoryless",
                    detector_b="state_space",
                    agreement=agreement,
                )
                for epoch, agreement in (
                    ("02_r1", "agree"),
                    ("02_r1", "unknown"),
                    ("04_r2", "disagree"),
                )
            ],
        )

        by_session = report.paired_labels_by_session(paired, self.MATRIX)
        row = report.labels_by_animal(by_session, "paired_labels").iloc[0]

        assert by_session.available.tolist() == [True, False]
        assert (row.n_sessions, row.n_pairs, row.n_agree, row.n_disagree) == (
            1,
            2,
            1,
            0,
        )
        assert row.n_unknown == 1
        assert row.unavailable_sessions == "sim20200101_04_r2"

    def test_disagreement_leaves_a_session_without_the_population(self):
        labels = rows(
            "definition_disagreement",
            [
                session(epoch, cohort="memoryless", event_key=key, n_unknown=unknown)
                for epoch, key, unknown in (
                    ("02_r1", "a", 0),
                    ("04_r2", "b", 1),
                    ("04_r2", "c", 0),
                )
            ],
        )

        by_session = report.definition_disagreement_by_session(labels, self.MATRIX)
        pooled = report.labels_by_animal(
            by_session, "definition_disagreement"
        ).set_index("cohort")

        memoryless = pooled.loc["memoryless"]
        assert (memoryless.n_sessions, memoryless.n_events) == (1, 1)
        assert memoryless.n_with_unknown == 0
        assert memoryless.unavailable_sessions == "sim20200101_04_r2"
        # a population with no events is pooled with zeros
        assert (pooled.n_sessions["state_space"], pooled.n_events["state_space"]) == (
            2,
            0,
        )


def test_a_session_without_a_cohorts_matrix_row_is_refused():
    matrix = rows(
        "swr_matrix",
        [
            session("02_r1", cohort="memoryless", swr_definition="kay"),
            session("02_r1", cohort="state_space", swr_definition="kay"),
            session("04_r2", cohort="state_space", swr_definition="kay"),
        ],
    )

    with pytest.raises(ValueError, match="memoryless in sim20200101_04_r2"):
        report.paired_labels_by_session(rows("paired_labels", []), matrix)


def _pair(key_a, key_b, cover_a, cover_b, iou, onset, offset, *, within_a=True):
    return session(
        "02_r1",
        **{
            "detector_a": "kay",
            "event_key_a": key_a,
            "detector_b": "zugaro",
            "event_key_b": key_b,
            "iou": iou,
            "fraction_a_covered": cover_a,
            "fraction_b_covered": cover_b,
            "onset_difference_s": onset,
            "offset_difference_s": offset,
            "a_within_shared_exposure": within_a,
            "b_within_shared_exposure": True,
        },
    )


def _directional(source, target, n_eligible, n_matched):
    return session(
        "02_r1",
        source_detector=source,
        target_detector=target,
        available=True,
        n_eligible=n_eligible,
        n_matched=n_matched,
    )


def test_match_strength_counts_each_source_event_by_its_best_match():
    """A short zugaro event nested in a kay event is fully covered (cover 1.0)
    while the kay event is only partly covered; a kay event touched by two
    zugaro events counts once, by its best match; a kay event outside the
    shared exposure does not count. Offsets read target less source."""
    pairs = rows(
        "pairs",
        [
            # k1 wraps z1: z1 starts 30 ms later and ends 20 ms earlier
            _pair("k1", "z1", 0.4, 1.0, 0.4, 0.03, -0.02),
            # k2 touched by z2 (sliver) and z3 (most of it)
            _pair("k2", "z2", 0.1, 0.2, 0.08, 0.05, 0.1),
            _pair("k2", "z3", 0.95, 0.9, 0.86, -0.004, 0.002),
            # k3 lies outside the shared exposure
            _pair("k3", "z4", 1.0, 1.0, 1.0, 0.0, 0.0, within_a=False),
        ],
    )
    directional = pd.DataFrame(
        [_directional("kay", "zugaro", 4, 2), _directional("zugaro", "kay", 4, 4)]
    )
    out = report.match_strength_by_session(pairs, directional).set_index(
        ["source_detector", "target_detector"]
    )
    kay = out.loc[("kay", "zugaro")]
    assert (kay.n_matched, kay.n_covered_50pct, kay.n_covered_90pct) == (2, 1, 1)
    assert kay.n_iou_50pct == 1
    assert kay.p_covered_50pct == pytest.approx(0.25)
    zugaro = out.loc[("zugaro", "kay")]
    # z1, z3 and z4 are covered (z4 lies within the shared exposure); z3 and
    # z4 reach the IoU
    assert (zugaro.n_covered_50pct, zugaro.n_covered_90pct, zugaro.n_iou_50pct) == (
        3,
        3,
        2,
    )

    oriented = report.oriented_pairs(pairs)
    z1 = oriented[oriented.source_event_key == "z1"].iloc[0]
    # from z1's side, kay starts 30 ms earlier and ends 20 ms later
    assert (z1.onset_difference_s, z1.offset_difference_s) == pytest.approx(
        (-0.03, 0.02)
    )


def test_match_strength_refuses_a_directional_count_it_cannot_reproduce():
    pairs = rows("pairs", [_pair("k1", "z1", 0.4, 1.0, 0.4, 0.03, -0.02)])
    directional = pd.DataFrame(
        [_directional("kay", "zugaro", 3, 2), _directional("zugaro", "kay", 3, 1)]
    )
    with pytest.raises(ValueError, match="n_matched 2 in the directional table"):
        report.match_strength_by_session(pairs, directional)


def test_every_table_is_in_exactly_one_question_group():
    """The groups are the one declaration of the tables' order: each table the
    report writes is in one group, and the captions follow the groups."""
    members = [table for tables in report.REPORT_GROUPS.values() for table in tables]

    assert len(members) == len(set(members))
    assert set(members) == {"epochs", "unavailable_detectors", *report._TOPICS}
    expected = [
        name
        for table in members
        for name in (
            [table]
            if table in {"epochs", "unavailable_detectors"}
            else [f"{table}_by_session", f"{table}_by_animal"]
        )
    ]
    assert list(report.TABLE_CAPTIONS) == expected


def test_the_index_names_every_table_under_its_group_with_its_readers():
    lines = report.index_lines()
    text = "\n".join(lines)

    position = -1
    for group, tables in report.REPORT_GROUPS.items():
        assert text.index(group) > position
        for table, (question, read_by) in tables.items():
            line = next(line for line in lines if line.startswith(f"- `{table}`"))
            assert question in line and read_by in line
            assert text.index(line) > text.index(group)
            position = text.index(line)
    directional = report.REPORT_GROUPS["Agreement between detectors"]["directional"]
    assert "read_comparison" in directional[1]
    assert "read_directional" in directional[1]
