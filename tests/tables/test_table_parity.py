"""Tests for the shared keyed table-parity core.

`diff_table` is the one implementation of "does this table match that table, row
for row" used by both the regeneration manifest's baseline gate and the golden-
baseline refactor check. These pin the properties both callers rely on: exact
value drift is caught, NaN-vs-None does not false-positive, structural drift
raises, and a declared drift column is allowed through.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.tables.io import write_table
from continuum_swr_replay.tables.parity import (
    compare_table_roots,
    diff_table,
    table_problems,
)
from scripts.tables.write_regeneration_manifest import _BASELINE_PARITY_TABLES


def _stop_frame(value: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "animal": ["chimi", "chimi"],
            "session_date": [20200212, 20200212],
            "epoch": ["02_r1", "02_r1"],
            "stop_id": [10, 11],
            "n_selected_events": [1.0, value],
        }
    )


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": [1, 2, 3],
            "value": [1.0, 2.0, np.nan],
            "label": ["a", "b", None],
        }
    )


def test_identical_frames_report_no_drift():
    report = diff_table(_frame(), _frame(), keys=["event_id"], label="t")
    assert report == {}


def test_nan_vs_none_does_not_false_positive():
    a = _frame()
    b = _frame()
    # object column: one side stores the missing entry as np.nan, the other None
    b["label"] = np.array(["a", "b", np.nan], dtype=object)
    assert diff_table(a, b, keys=["event_id"], label="t") == {}


def test_value_drift_in_undeclared_column_raises():
    a = _frame()
    b = _frame()
    b.loc[0, "value"] = 1.5
    with pytest.raises(ValueError, match="undeclared"):
        diff_table(a, b, keys=["event_id"], label="t")


def test_value_drift_passes_when_declared():
    a = _frame()
    b = _frame()
    b.loc[0, "value"] = 1.5
    report = diff_table(
        a,
        b,
        keys=["event_id"],
        label="t",
        expected_drift_columns=frozenset({"value"}),
    )
    assert "value" in report


def test_row_count_drift_raises():
    a = _frame()
    b = _frame().iloc[:2]
    with pytest.raises(ValueError, match="rows"):
        diff_table(a, b, keys=["event_id"], label="t")


def test_column_set_drift_raises():
    a = _frame()
    b = _frame().drop(columns=["label"])
    with pytest.raises(ValueError, match="column set"):
        diff_table(a, b, keys=["event_id"], label="t")


def test_key_set_drift_raises():
    a = _frame()
    b = _frame()
    b.loc[2, "event_id"] = 99
    with pytest.raises(ValueError, match="key set"):
        diff_table(a, b, keys=["event_id"], label="t")


def test_atol_zero_catches_tiny_numeric_drift():
    a = _frame()
    b = _frame()
    b.loc[0, "value"] = 1.0 + 1e-12
    with pytest.raises(ValueError, match="undeclared"):
        diff_table(a, b, keys=["event_id"], label="t", atol=0.0)


def test_compare_table_roots_detects_drift(tmp_path):
    """Root-level compare keys each table by its registered row key."""
    base = tmp_path / "base"
    cand = tmp_path / "cand"
    base.mkdir()
    cand.mkdir()
    write_table(_stop_frame(2.0), base / "stop_table")
    write_table(_stop_frame(2.0), cand / "stop_table")
    # identical -> no drift
    report = compare_table_roots(cand, base, ("stop_table",), atol=0.0)
    assert report["stop_table"].drift == {}
    # mutate one value in the candidate -> raises on the stop row key
    write_table(_stop_frame(9.0), cand / "stop_table")
    with pytest.raises(ValueError, match="undeclared"):
        compare_table_roots(cand, base, ("stop_table",), atol=0.0)


def test_declared_added_column_passes_and_is_not_compared():
    """A candidate that gained a column matches a baseline that predates it."""
    baseline = _frame()
    candidate = _frame()
    candidate["reward_history_rcos_0"] = [0.1, 0.2, 0.3]
    report = diff_table(
        candidate,
        baseline,
        keys=["event_id"],
        label="t",
        expected_added_columns=("reward_history_rcos_0",),
        atol=0.0,
    )
    assert report == {}


def test_undeclared_added_column_raises():
    baseline = _frame()
    candidate = _frame()
    candidate["reward_history_rcos_0"] = [0.1, 0.2, 0.3]
    with pytest.raises(ValueError, match="column set differs"):
        diff_table(candidate, baseline, keys=["event_id"], label="t")


def test_declaring_an_addition_does_not_hide_drift_or_a_missing_column():
    """The declaration excuses exactly the named column and nothing else."""
    baseline = _frame()
    drifted = _frame()
    drifted["reward_history_rcos_0"] = [0.1, 0.2, 0.3]
    drifted.loc[0, "value"] = 1.5
    with pytest.raises(ValueError, match="undeclared"):
        diff_table(
            drifted,
            baseline,
            keys=["event_id"],
            label="t",
            expected_added_columns=("reward_history_rcos_0",),
            atol=0.0,
        )

    also_added = _frame()
    also_added["reward_history_rcos_0"] = [0.1, 0.2, 0.3]
    also_added["unexpected"] = [1, 2, 3]
    with pytest.raises(ValueError, match="candidate-only=\\['unexpected'\\]"):
        diff_table(
            also_added,
            baseline,
            keys=["event_id"],
            label="t",
            expected_added_columns=("reward_history_rcos_0",),
        )

    dropped = _frame().drop(columns=["label"])
    with pytest.raises(ValueError, match="baseline-only=\\['label'\\]"):
        diff_table(
            dropped,
            baseline,
            keys=["event_id"],
            label="t",
            expected_added_columns=("reward_history_rcos_0",),
        )


def test_declaring_a_column_the_candidate_lacks_is_harmless():
    """One global declaration can cover a gate where only one table gained it."""
    report = diff_table(
        _frame(),
        _frame(),
        keys=["event_id"],
        label="t",
        expected_added_columns=("reward_history_rcos_0",),
        atol=0.0,
    )
    assert report == {}


def _uint64_frame(last: int) -> pd.DataFrame:
    """Frame whose uint64 column holds values above 2**53 (stop_id is a hash)."""
    return pd.DataFrame(
        {
            "event_id": [1, 2],
            "stop_id": pd.array([8393993873049741010, last], dtype="uint64"),
        }
    )


def test_uint64_drift_of_one_unit_above_2_53_is_caught():
    """Integer columns are compared exactly, not through a lossy float cast."""
    baseline_value = 8393993873049741011
    assert baseline_value > 2**53
    # The float64 images of the two values are identical, so a float comparison
    # would report zero difference.
    assert float(baseline_value) == float(baseline_value + 1)
    with pytest.raises(ValueError, match="undeclared"):
        diff_table(
            _uint64_frame(baseline_value + 1),
            _uint64_frame(baseline_value),
            keys=["event_id"],
            label="t",
            atol=0.0,
        )


def test_identical_uint64_columns_report_no_drift():
    report = diff_table(
        _uint64_frame(8393993873049741011),
        _uint64_frame(8393993873049741011),
        keys=["event_id"],
        label="t",
        atol=0.0,
    )
    assert report == {}


def test_nullable_integer_missing_values_compare_equal():
    """Int64 with pd.NA must not raise, and NA-vs-NA must compare equal."""
    frame = pd.DataFrame(
        {"event_id": [1, 2], "trial": pd.array([7, None], dtype="Int64")}
    )
    assert diff_table(frame, frame.copy(), keys=["event_id"], label="t") == {}
    changed = frame.copy()
    changed["trial"] = pd.array([8, None], dtype="Int64")
    with pytest.raises(ValueError, match="undeclared"):
        diff_table(changed, frame, keys=["event_id"], label="t")


# ---------------------------------------------------------------------------
# With ``layout``: the column order, the dtypes and the on-disk row order too
# (``scripts/checks/table_parity.py diff``)
# ---------------------------------------------------------------------------
def _keyed_frame() -> pd.DataFrame:
    """Rows unique on every registered row key, with int, float and object data."""
    n = 4
    return pd.DataFrame(
        {
            "animal": ["chimi", "chimi", "j16", "j16"],
            "session_date": np.array([20200212, 20200212, 20210706, 20210706]),
            "epoch": ["02_r1"] * n,
            "event_id": np.arange(n, dtype=np.int64),
            "candidate_arm": np.arange(n, dtype=np.int64),
            "patch": np.arange(n, dtype=np.int64),
            "t_in_event": np.arange(n, dtype=np.int64),
            "stop_id": np.arange(10, 10 + n, dtype=np.uint64),
            "bin_in_stop": np.arange(n, dtype=np.int64),
            "event_type": ["SWR", "MUA", "SWR", "MUA"],
            "onset_time": np.arange(n, dtype=float),
            "count": np.array([1, 2, 3, 4], dtype=np.int64),
            "value": np.array([0.5, np.nan, 1.5, 2.5]),
            "label": ["a", "b", "a", None],
        }
    )


KEYS = ["event_id"]


def _layout_problems(cand: pd.DataFrame, ref: pd.DataFrame) -> list[str]:
    """``table_problems`` as ``table_parity.py diff`` calls it."""
    return table_problems(cand, ref, keys=KEYS, label="t", atol=0.0, layout=True)[1]


def _probes() -> dict[str, pd.DataFrame]:
    base = _keyed_frame()
    return {
        "int64 -> float64": base.astype({"count": "float64"}),
        "int64 -> int32": base.astype({"count": "int32"}),
        "float64 -> float32": base.astype({"value": "float32"}),
        "object -> category": base.astype({"label": "category"}),
        "reversed columns": base[base.columns[::-1]],
        "reversed rows": base.iloc[::-1].reset_index(drop=True),
        "changed value": base.assign(value=[0.5, np.nan, 1.5, 2.5000001]),
    }


def test_identical_frames_have_no_problems():
    assert _layout_problems(_keyed_frame(), _keyed_frame()) == []


@pytest.mark.parametrize("probe", list(_probes()))
def test_every_probe_is_a_difference(probe):
    problems = _layout_problems(_probes()[probe], _keyed_frame())
    assert problems, f"{probe} passed the diff"


# ---------------------------------------------------------------------------
# The regeneration manifest's baseline gate: three tables, each on its own key
# (``write_regeneration_manifest._BASELINE_PARITY_TABLES``), not the registry's
# ---------------------------------------------------------------------------
def _manifest_gate(cand: Path, base: Path, drift: set[str]) -> dict:
    """The manifest's call, as ``write_manifest`` makes it."""
    return {
        name: table.drift
        for name, table in compare_table_roots(
            cand,
            base,
            tuple(_BASELINE_PARITY_TABLES),
            keys=_BASELINE_PARITY_TABLES,
            expected_drift_columns=frozenset(drift),
        ).items()
    }


def _write_replay_bundle(
    directory: Path, *, reward_fraction: float, n_events: int = 4
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    event = pd.DataFrame(
        {
            "event_id": np.arange(n_events, dtype=np.int64),
            "peak": np.linspace(0.5, 0.9, n_events),
        }
    )
    arm = pd.DataFrame(
        {
            "event_id": np.repeat(np.arange(n_events, dtype=np.int64), 2),
            "candidate_arm": np.tile([0, 1], n_events),
            "reward_fraction_candidate_arm_last10_visits": np.full(
                n_events * 2, reward_fraction
            ),
        }
    )
    stop = pd.DataFrame(
        {
            "stop_id": np.arange(n_events, dtype=np.int64),
            "immobility_time": np.full(n_events, 1.0),
        }
    )
    write_table(event, directory / "event_table")
    write_table(arm, directory / "event_arm_table")
    write_table(stop, directory / "stop_table")


def test_manifest_gate_passes_on_identical(tmp_path: Path):
    _write_replay_bundle(tmp_path / "base", reward_fraction=0.5)
    _write_replay_bundle(tmp_path / "cand", reward_fraction=0.5)
    report = _manifest_gate(tmp_path / "cand", tmp_path / "base", set())
    assert all(drift == {} for drift in report.values())


def test_manifest_gate_raises_on_undeclared_drift(tmp_path: Path):
    _write_replay_bundle(tmp_path / "base", reward_fraction=0.5)
    _write_replay_bundle(tmp_path / "cand", reward_fraction=0.7)  # regressed column
    with pytest.raises(ValueError, match="undeclared"):
        _manifest_gate(tmp_path / "cand", tmp_path / "base", set())


def test_manifest_gate_passes_when_drift_declared(tmp_path: Path):
    _write_replay_bundle(tmp_path / "base", reward_fraction=0.5)
    _write_replay_bundle(tmp_path / "cand", reward_fraction=0.7)
    report = _manifest_gate(
        tmp_path / "cand",
        tmp_path / "base",
        {"reward_fraction_candidate_arm_last10_visits"},
    )
    assert report["event_arm_table"]["reward_fraction_candidate_arm_last10_visits"][
        "max_abs_diff"
    ] == pytest.approx(0.2)


def test_manifest_gate_raises_on_structural_drift(tmp_path: Path):
    _write_replay_bundle(tmp_path / "base", reward_fraction=0.5, n_events=4)
    _write_replay_bundle(
        tmp_path / "cand", reward_fraction=0.5, n_events=5
    )  # key set differs
    with pytest.raises(ValueError, match="row"):
        _manifest_gate(tmp_path / "cand", tmp_path / "base", set())
