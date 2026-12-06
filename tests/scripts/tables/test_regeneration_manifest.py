"""Promotion-manifest tests: the baseline parity gate, the SWR source, the file inventory.

(The model-validation bundles of the retired content ladders were checked here
until 2026-12-05.)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.tables.io import write_table
from scripts.tables.write_regeneration_manifest import _verify_baseline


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


def test_verify_baseline_passes_on_identical(tmp_path: Path):
    _write_replay_bundle(tmp_path / "base", reward_fraction=0.5)
    _write_replay_bundle(tmp_path / "cand", reward_fraction=0.5)
    report = _verify_baseline(
        tmp_path / "cand", tmp_path / "base", expected_drift_columns=set()
    )
    assert all(drift == {} for drift in report.values())


def test_verify_baseline_raises_on_undeclared_drift(tmp_path: Path):
    _write_replay_bundle(tmp_path / "base", reward_fraction=0.5)
    _write_replay_bundle(tmp_path / "cand", reward_fraction=0.7)  # regressed column
    with pytest.raises(ValueError, match="undeclared"):
        _verify_baseline(
            tmp_path / "cand", tmp_path / "base", expected_drift_columns=set()
        )


def test_verify_baseline_passes_when_drift_declared(tmp_path: Path):
    _write_replay_bundle(tmp_path / "base", reward_fraction=0.5)
    _write_replay_bundle(tmp_path / "cand", reward_fraction=0.7)
    report = _verify_baseline(
        tmp_path / "cand",
        tmp_path / "base",
        expected_drift_columns={"reward_fraction_candidate_arm_last10_visits"},
    )
    assert report["event_arm_table"]["reward_fraction_candidate_arm_last10_visits"][
        "max_abs_diff"
    ] == pytest.approx(0.2)


def test_verify_baseline_raises_on_structural_drift(tmp_path: Path):
    _write_replay_bundle(tmp_path / "base", reward_fraction=0.5, n_events=4)
    _write_replay_bundle(
        tmp_path / "cand", reward_fraction=0.5, n_events=5
    )  # key set differs
    with pytest.raises(ValueError, match="row"):
        _verify_baseline(
            tmp_path / "cand", tmp_path / "base", expected_drift_columns=set()
        )


# ---------------------------------------------------------------------------
# One SWR source per release (_require_one_swr_source)
# ---------------------------------------------------------------------------
from continuum_swr_replay.analysis.event_definition.swr_source import (  # noqa: E402
    swr_source_name,
)
from scripts.tables.write_regeneration_manifest import (  # noqa: E402
    _require_one_swr_source,
)


def _table(path: Path, table: str, swr_source: str | None) -> None:
    frame = pd.DataFrame({"x": [1]})
    frame.attrs["covariate_schema_table"] = table
    if swr_source is not None:
        frame.attrs["swr_source"] = swr_source
    write_table(frame, path)


def test_a_release_built_from_the_configured_swr_source_passes(tmp_path: Path):
    roots = {"replay": tmp_path / "replay"}
    _table(roots["replay"] / "event_table.parquet", "event", swr_source_name())
    _table(roots["replay"] / "stop_table.parquet", "stop", swr_source_name())
    _table(roots["replay"] / "qvals_table.parquet", "qvals", None)

    assert _require_one_swr_source(roots) == swr_source_name()


@pytest.mark.parametrize("stamp", [None, "kay@earlier+artifacts@none"])
def test_a_release_with_a_table_from_another_swr_source_is_refused(
    tmp_path: Path, stamp
):
    roots = {"replay": tmp_path / "replay"}
    _table(roots["replay"] / "event_table.parquet", "event", swr_source_name())
    _table(roots["replay"] / "stop_table.parquet", "stop", stamp)

    with pytest.raises(ValueError, match="stop_table"):
        _require_one_swr_source(roots)


def test_the_file_inventory_skips_a_symlink_at_an_old_path(tmp_path: Path):
    from scripts.tables.write_regeneration_manifest import _inventory_files

    root = tmp_path / "replay"
    (root / "models_per_bin_rate").mkdir(parents=True)
    (root / "qvals_standardization_reference.json").write_text("{}")
    (root / "models_per_bin_rate" / "qvals_standardization_reference.json").symlink_to(
        root / "qvals_standardization_reference.json"
    )

    files = _inventory_files({"replay": root}, output=tmp_path / "manifest.json")

    assert [record["path"] for record in files["replay"]] == [
        "qvals_standardization_reference.json"
    ]


def test_the_release_leaves_out_underscore_folders(tmp_path: Path):
    """Backups, golden baselines, staging runs and caches sit in ``_`` folders
    below a root; the inventory and the SWR-source check leave them out."""
    from scripts.tables.write_regeneration_manifest import _inventory_files

    root = tmp_path / "replay"
    (root / "models").mkdir(parents=True)
    (root / "models" / "fit.json").write_text("{}")
    _table(root / "event_table.parquet", "event", swr_source_name())
    for folder in ("_pre_v5_regen_backup_20260829", "_golden_baseline_v5"):
        _table(root / folder / "event_table.parquet", "event", "kay@earlier")
        (root / folder / "standardization_reference.json").write_text("{}")

    files = _inventory_files({"replay": root}, output=tmp_path / "manifest.json")

    assert [record["path"] for record in files["replay"]] == [
        "event_table.parquet",
        "models/fit.json",
    ]
    assert _require_one_swr_source({"replay": root}) == swr_source_name()


# ---------------------------------------------------------------------------
# The methods text states only what the run knows
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_sessions", [3, 238])
def test_the_methods_record_states_the_sessions_the_run_validated_and_no_shards(
    tmp_path: Path, monkeypatch, n_sessions: int
):
    import json

    from continuum_swr_replay.tables.versions import BEHAVIORAL_CONTEXT_CACHE_VERSION
    from scripts.tables import write_regeneration_manifest as module

    audit = {"sessions": n_sessions, "qvals_sessions": n_sessions}
    monkeypatch.setattr(module, "git_dirty", lambda repo: [])
    monkeypatch.setattr(module, "git_commit", lambda repo: "abc")
    monkeypatch.setattr(module, "git", lambda repo, *args: "")
    monkeypatch.setattr(module, "_validate_replay", lambda root, expected: audit)
    monkeypatch.setattr(module, "_require_one_swr_source", lambda roots: "src")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "uv.lock").write_text("")
    root = tmp_path / "replay"
    root.mkdir()

    module.write_manifest(
        replay_root=root,
        output=tmp_path / "manifest.json",
        baseline_replay=None,
        expected_sessions=n_sessions,
    )

    methods = json.loads((tmp_path / "manifest.json").read_text())["methods"]
    text = " ".join(methods.values())
    assert f"{n_sessions}-session" in text
    assert "218" not in text or n_sessions == 218
    assert BEHAVIORAL_CONTEXT_CACHE_VERSION in methods["replay"]
    assert "shard" not in text
