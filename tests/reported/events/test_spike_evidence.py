"""The events summary's builder ``reported/events/spike_evidence.py``: the spike evidence of the events.

Each test calls one builder function on a hand-made input whose statistics all
differ, so a value filed under a neighboring key (the other class, the other
bound, the other detector) fails.
"""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay.analysis.event_evidence.spike_evidence import (
    SPIKE_EVIDENCE_METRICS,
)
from continuum_swr_replay.data_loaders import epoch_register
from continuum_swr_replay.reported.events import (
    spike_evidence,
)
from tests.support._events_values import (
    _by_key,
    _numbers,
)


def _spike_metrics() -> pd.DataFrame:
    rows = [
        # group, animal, epoch, spikes, tetrodes, dll per spike, GPI distance
        ("baseline", "a", "a1", 10, 2, 0.0, 5.0),
        ("baseline", "a", "a2", 15, 2, 0.2, 5.0),
        ("baseline", "b", "b1", 20, 4, 1.0, 7.0),
        ("SWR-remote", "a", "a1", 30, 6, 2.0, 50.0),
        ("SWR-remote", "a", "a2", 35, 6, 2.2, 55.0),
        ("SWR-remote", "b", "b1", 40, 8, 3.0, 70.0),
        ("nonSWR-remote", "a", "a1", 12, 3, 0.5, 40.0),
        ("nonSWR-remote", "b", "b1", 14, 5, 0.5, 44.0),
        ("nonSWR-close", "a", "a1", 11, 1, -1.0, 4.0),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "group",
            "animal",
            "epoch_id",
            "n_spikes",
            "n_tetrodes",
            "dll_per_spike",
            "dist_to_gpi_peak",
        ],
    )


def test_spike_evidence_values_name_each_group_and_each_count():
    values = _by_key(spike_evidence.spike_evidence_values(_spike_metrics(), "s"))
    numbers = {key: value.value for key, value in values.items()}
    assert numbers == {
        "evidence_epochs": 3,
        "evidence_animals": 2,
        "baseline_scored": 3,
        # each epoch's median, each animal's median over its epochs, the mean
        # over animals: a (10, 15) 12.5, b 20 (pooled over the rows: 15)
        "baseline_spikes_median": pytest.approx(16.25),
        "baseline_tetrodes_median": pytest.approx(3.0),
        "baseline_dll_per_spike_median": pytest.approx(0.55),
        "baseline_gpi_distance_median_cm": pytest.approx(6.0),
        "swr_remote_scored": 3,
        "swr_remote_spikes_median": pytest.approx(36.25),
        "swr_remote_tetrodes_median": pytest.approx(7.0),
        "swr_remote_dll_per_spike_median": pytest.approx(2.55),
        "swr_remote_gpi_distance_median_cm": pytest.approx(61.25),
        "swr_remote_epochs_above_baseline": 3,
        "swr_remote_epochs_scored": 3,
        "swr_remote_animals_above_baseline": 2,
        "non_swr_remote_scored": 2,
        "non_swr_remote_spikes_median": 13.0,
        "non_swr_remote_tetrodes_median": 4.0,
        "non_swr_remote_dll_per_spike_median": 0.5,
        "non_swr_remote_gpi_distance_median_cm": 42.0,
        # a1: 0.5 against 0.0; b1: 0.5 against 1.0. a: 0.5 against 0.1
        "non_swr_remote_epochs_above_baseline": 1,
        "non_swr_remote_epochs_scored": 2,
        "non_swr_remote_animals_above_baseline": 1,
        "non_swr_close_scored": 1,
        "non_swr_close_spikes_median": 11.0,
        "non_swr_close_tetrodes_median": 1.0,
        "non_swr_close_dll_per_spike_median": -1.0,
        "non_swr_close_gpi_distance_median_cm": 4.0,
        "non_swr_close_epochs_above_baseline": 0,
        "non_swr_close_epochs_scored": 1,
        "non_swr_close_animals_above_baseline": 0,
    }
    # the quiet windows are question 2c.3's negative control; close and remote
    # events answer it alike
    assert values["baseline_dll_per_spike_median"].questions == ("2c.3",)
    assert values["non_swr_close_dll_per_spike_median"].questions == ("2c.3",)
    assert values["non_swr_remote_dll_per_spike_median"].questions == ("2c.3",)
    assert values["non_swr_close_spikes_median"].questions == ("2d.9",)
    assert values["non_swr_close_gpi_distance_median_cm"].questions == ("2c.4",)


def test_heldout_by_swr_values_read_the_immobile_per_spike_rows():
    stats = pd.DataFrame(
        [
            ("Non-Local Continuous | SWR", "immobile", "runcv_nl_anim_mark_ps")
            + (0.6, 0.4, 0.8, "5/5"),
            ("Non-Local Continuous | no SWR", "immobile", "runcv_nl_anim_mark_ps")
            + (0.2, 0.1, 0.3, "4/6"),
            # another regime and another metric of the same states
            ("Non-Local Continuous | SWR", "moving", "runcv_nl_anim_mark_ps")
            + (9.0, 9.0, 9.0, "1/1"),
            ("Non-Local Continuous | SWR", "immobile", "runcv_nl_anim_mark")
            + (19.0, 19.0, 19.0, "1/1"),
        ],
        columns=[
            "state",
            "regime",
            "metric",
            "animal_estimate",
            "animal_ci_lo",
            "animal_ci_hi",
            "animals_pos",
        ],
    )
    assert _numbers(spike_evidence.heldout_by_swr_values(stats, "s")) == {
        "heldout_swr_per_spike": 0.6,
        "heldout_swr_per_spike_ci_low": 0.4,
        "heldout_swr_per_spike_ci_high": 0.8,
        "heldout_swr_animals_positive": 5,
        "heldout_swr_animals": 5,
        "heldout_non_swr_per_spike": 0.2,
        "heldout_non_swr_per_spike_ci_low": 0.1,
        "heldout_non_swr_per_spike_ci_high": 0.3,
        "heldout_non_swr_animals_positive": 4,
        "heldout_non_swr_animals": 6,
    }


def test_spike_evidence_metrics_read_every_epoch_and_refuse_a_missing_one(
    tmp_path, monkeypatch
):
    for epoch, group in (("a1", "baseline"), ("b1", "SWR-remote")):
        (tmp_path / epoch).mkdir()
        pd.DataFrame({"epoch_id": [epoch, epoch], "group": group}).to_parquet(
            tmp_path / epoch / SPIKE_EVIDENCE_METRICS
        )
    pattern = f"*/{SPIKE_EVIDENCE_METRICS}"
    monkeypatch.setattr(epoch_register, "analyzed_epoch_ids", lambda: ["a1", "b1"])
    paths = epoch_register.analyzed_epoch_files(tmp_path, pattern)
    metrics = spike_evidence.spike_evidence_metrics(paths)
    assert list(metrics["epoch_id"]) == ["a1", "a1", "b1", "b1"]
    monkeypatch.setattr(
        epoch_register, "analyzed_epoch_ids", lambda: ["a1", "b1", "c1"]
    )
    with pytest.raises(ValueError, match=r"1 analyzed epochs missing \(c1\)"):
        epoch_register.analyzed_epoch_files(tmp_path, pattern)
    # a table that names another epoch than its folder's
    pd.DataFrame({"epoch_id": ["a1"], "group": "baseline"}).to_parquet(
        tmp_path / "b1" / SPIKE_EVIDENCE_METRICS
    )
    with pytest.raises(ValueError, match="holds epochs \\['a1'\\]"):
        spike_evidence.spike_evidence_metrics(paths)
