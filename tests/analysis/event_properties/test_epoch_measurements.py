"""The readers of per-epoch measurements in ``epoch_measurements``: a counts
table holds many rows of each epoch, a reference one, and the draft reading
(a figure's ``--draft``) leaves out the epochs outside the cohort."""

from __future__ import annotations

import pandas as pd
import pytest

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.event_properties import epoch_measurements
from tests.support._analyzed_epochs import analyze


@pytest.fixture
def current(monkeypatch):
    """The register analyzes ``a`` and ``b``; every measurement is over the
    current visits and the event features run's decodes are ``d``."""
    analyze(monkeypatch, ["a", "b"])
    monkeypatch.setattr(epoch_measurements, "time_mask_staleness", lambda *args: None)
    monkeypatch.setattr(epoch_measurements, "read_output_manifest", lambda folder: {})
    monkeypatch.setattr(
        epoch_measurements,
        "read_manifest",
        lambda folder: {
            "epochs": {e: {"decode": {"sha256": "d"}} for e in ("a", "b", "x")}
        },
    )


def _counts(tmp_path, epochs, rows_each):
    """A counts table of ``rows_each`` rows per epoch, written as
    ``counts.parquet``."""
    table = pd.DataFrame(
        {
            "epoch_id": [e for e in epochs for _ in range(rows_each)],
            "decode_sha256": "d",
            "signal_low": [k for _ in epochs for k in range(rows_each)],
        }
    )
    table.to_parquet(tmp_path / "counts.parquet")
    return table


def test_a_counts_table_of_many_rows_per_epoch_is_read(current, tmp_path):
    """A counts run holds a row per signal level of each epoch; it is read
    whole, as the events summary reads it (``add_counts``)."""
    _counts(tmp_path, ["a", "b"], 3)
    assert len(epoch_measurements.read_checked(tmp_path, "counts")) == 6


def test_a_reference_with_an_epoch_twice_is_refused(current, tmp_path):
    """A reference holds one row of each epoch."""
    _counts(tmp_path, ["a", "b"], 2)
    with pytest.raises(ValueError, match="twice"):
        epoch_measurements.read_checked(tmp_path, "reference", one_each=True)


def test_the_draft_reads_the_analyzed_epochs_rows_only(current, tmp_path):
    """An epoch outside the cohort is refused, and left out by the draft."""
    _counts(tmp_path, ["a", "b", "x"], 2)
    with pytest.raises(ValueError, match="outside the cohort"):
        epoch_measurements.read_checked(tmp_path, "counts")
    read = epoch_measurements.read_checked(tmp_path, "counts", draft=True)
    assert sorted(set(read["epoch_id"])) == ["a", "b"] and len(read) == 4


def test_the_decodes_are_the_pinned_features_runs_when_called(
    current, tmp_path, monkeypatch
):
    """The event features run is read from ``pinned_runs`` at the call, so a pin
    replaced after the import is the one whose decodes are compared."""
    monkeypatch.setattr(pinned_runs, "EVENT_FEATURES_RUN", "patched_features_run")
    read = []
    monkeypatch.setattr(
        epoch_measurements,
        "read_manifest",
        lambda folder: (
            read.append(folder)
            or {"epochs": {e: {"decode": {"sha256": "other"}} for e in ("a", "b")}}
        ),
    )
    reference = _counts(tmp_path, ["a", "b"], 1)

    with pytest.raises(ValueError, match="features run patched_features_run"):
        epoch_measurements.checked_reference(reference, tmp_path, "reference")
    assert [folder.name for folder in read] == ["patched_features_run"]
