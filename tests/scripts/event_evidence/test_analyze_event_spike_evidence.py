"""The spike-evidence driver records, per epoch, the events the CPU rebuild left
out (``event_spike_evidence_left_out.csv``); its batch (``--jobs``) scores each
epoch in its own process and never leaves a half-written epoch where the readers
look.

The epoch's metrics and context come from ``analyze_session`` on the synthetic
stand-ins of ``tests/analysis/event_evidence/test_spike_evidence_underflow.py``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

import scripts.event_evidence.analyze_event_spike_evidence as spike_evidence
from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    UNDERFLOW_OCCUPANCY_FLOOR,
)
from continuum_swr_replay.data_loaders.epoch_register import analyzed_epoch_files
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.runs.threads import BLAS_THREAD_VARIABLES
from tests.analysis.event_evidence.test_spike_evidence_underflow import (  # noqa: F401
    EPOCH_ID,
    ZONE,
    session,
)
from tests.support._analyzed_epochs import analyze as register_analyzing


def test_the_run_records_how_many_events_each_epoch_left_out(
    session,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    analyze, state, _ = session
    metrics, context = analyze()
    monkeypatch.setattr(
        spike_evidence, "analyze_session", lambda *_a, **_k: (metrics, context)
    )
    register_analyzing(monkeypatch, [EPOCH_ID])
    out = tmp_path / "out"
    spike_evidence.main(["--epoch-identifier", EPOCH_ID, "--output-dir", str(out)])

    left_out = pd.read_csv(out / "event_spike_evidence_left_out.csv")
    assert left_out.to_dict("records") == [
        {
            "epoch_id": EPOCH_ID,
            "floor": UNDERFLOW_OCCUPANCY_FLOOR,
            "n_underflowed_bins": ZONE.size,
            "n_events": 4,
            "n_events_left_out": 1,
            "n_events_map_in_flagged_bins": 1,
        }
    ]


def test_a_failed_epoch_is_reported_and_the_run_exits_with_an_error(
    session,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    """The other epochs are analyzed and written; then the run exits with an
    error naming the failed epoch."""
    analyze, state, _ = session
    metrics, context = analyze()
    other = "aa20200101_04_r2_HPC"

    def analyze_session(epoch_id, *args, **kwargs):
        if epoch_id == other:
            raise RuntimeError("simulated failure")
        return metrics, context

    monkeypatch.setattr(spike_evidence, "analyze_session", analyze_session)
    register_analyzing(monkeypatch, [EPOCH_ID, other])
    out = tmp_path / "out"

    with pytest.raises(SystemExit, match=f"1 epochs failed: {other}"):
        spike_evidence.main(
            ["--epoch-identifiers", f"{EPOCH_ID},{other}", "--output-dir", str(out)]
        )

    left_out = pd.read_csv(out / "event_spike_evidence_left_out.csv")
    assert left_out["epoch_id"].tolist() == [EPOCH_ID]


def _fake_checkout(folder: Path) -> Path:
    """A folder that ``paths.repository_root`` takes for a checkout."""
    folder.mkdir(parents=True)
    (folder / "pyproject.toml").write_text('[project]\nname = "continuum-swr-replay"\n')
    return folder


def test_the_default_folders_are_under_the_checkout_read_when_run(
    session,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    """Without ``--cache-dir`` and ``--output-dir``, the marks cache and the
    run's outputs (metrics, left-out counts, diagnostic figures) go under
    ``logs/`` of the checkout ``paths.repository_root`` names when the script
    runs, from any working directory; nothing goes under ``paper/figures/``."""
    analyze, _, _ = session
    metrics, context = analyze()
    caches = []

    def analyze_session(epoch_id, cache_dir, *args, **kwargs):
        caches.append(cache_dir)
        return metrics, context

    monkeypatch.setattr(spike_evidence, "analyze_session", analyze_session)
    register_analyzing(monkeypatch, [EPOCH_ID])
    checkout = _fake_checkout(tmp_path / "checkout")
    monkeypatch.setenv("CSR_REPOSITORY_ROOT", str(checkout))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    spike_evidence.main(["--epoch-identifier", EPOCH_ID])

    assert caches == [checkout / "logs" / "reality_marks_cache"]
    out = checkout / "logs" / "event_spike_evidence_diagnostics"
    assert (out / "event_spike_evidence_left_out.csv").is_file()
    assert not (checkout / "paper").exists()
    assert not any(elsewhere.iterdir())


def test_the_batch_passes_the_default_cache_under_the_checkout(
    batch, monkeypatch, tmp_path
):
    _, _, calls = batch
    checkout = _fake_checkout(tmp_path / "checkout")
    monkeypatch.setenv("CSR_REPOSITORY_ROOT", str(checkout))
    monkeypatch.chdir(tmp_path)

    spike_evidence.main(["--all", "--jobs", "1"])

    for arguments in calls.values():
        cache = arguments[arguments.index("--cache-dir") + 1]
        assert cache == str(checkout / "logs" / "reality_marks_cache")


# --- the batch (--jobs): one process per epoch ---------------------------------
METRICS = spike_evidence.SPIKE_EVIDENCE_METRICS
A, B = "aa20200101_02_r1_HPC", "aa20200101_04_r2_HPC"


@pytest.fixture
def batch(processed_data_root, monkeypatch):
    """The batch over the analyzed epochs ``A`` and ``B``, each epoch's process
    played by a stand-in that records its arguments and writes the metrics file,
    or not, as the epoch's play says."""
    register_analyzing(monkeypatch, [A, B])
    monkeypatch.setattr(spike_evidence, "find_sessions", lambda animal: [A, B])
    monkeypatch.setattr(
        spike_evidence, "provenance_record", lambda repo: {"commit": "abc"}
    )
    plays = {A: "writes", B: "writes"}
    calls: dict[str, list[str]] = {}
    output_dir = processed_data_root / "event_spike_evidence"

    def run_epoch_process(arguments, log_path):
        epoch_id = arguments[arguments.index("--epoch-identifiers") + 1]
        out = Path(arguments[arguments.index("--output-dir") + 1])
        calls[epoch_id] = list(arguments)
        # written under .partial first; nothing is in place yet
        assert out == output_dir / ".partial" / epoch_id
        assert not (output_dir / epoch_id).exists()
        assert log_path.name == f"{epoch_id}.log"
        play = plays[epoch_id]
        if play == "exits 1":
            return 1
        out.mkdir(parents=True)
        if play == "writes nothing":
            return 0
        (out / METRICS).write_text(epoch_id)
        return 137 if play == "dies writing" else 0

    monkeypatch.setattr(spike_evidence, "run_epoch_process", run_epoch_process)
    return output_dir, plays, calls


def test_the_batch_scores_each_epoch_with_the_shell_settings(batch, capsys):
    output_dir, _, calls = batch

    spike_evidence.main(["--all", "--jobs", "2", "--cache-dir", "/a cache"])

    lines = capsys.readouterr().out.splitlines()
    assert sorted(line.split()[:2] for line in lines[1:3]) == [[A, "ok"], [B, "ok"]]
    assert lines[-1] == "EVENT_SPIKE_EVIDENCE_DONE"
    for epoch_id in (A, B):
        assert (output_dir / epoch_id / METRICS).read_text() == epoch_id
        # the shell's command line for one epoch, with the option passed on
        assert calls[epoch_id] == [
            "--epoch-identifiers",
            epoch_id,
            "--n-sample",
            "1000000",
            "--likelihood",
            "stored",
            "--output-dir",
            str(output_dir / ".partial" / epoch_id),
            "--cache-dir",
            "/a cache",
        ]
    assert not (output_dir / ".partial").exists()


def test_the_batch_passes_the_settings_a_person_gives(batch):
    _, _, calls = batch

    spike_evidence.main(
        [
            "--all",
            "--jobs",
            "1",
            "--n-sample",
            "5",
            "--likelihood",
            "rebuild",
            "--make-figures",
        ]
    )

    arguments = calls[A]
    assert arguments[arguments.index("--n-sample") + 1] == "5"
    assert arguments[arguments.index("--likelihood") + 1] == "rebuild"
    assert arguments[-1] == "--make-figures"


def test_an_epoch_whose_metrics_are_in_place_is_skipped(batch, capsys):
    output_dir, _, calls = batch
    (output_dir / A).mkdir(parents=True)
    (output_dir / A / METRICS).write_text("before")

    spike_evidence.main(["--all", "--jobs", "1"])

    assert f"{A} skip" in capsys.readouterr().out.splitlines()
    assert list(calls) == [B]
    assert (output_dir / A / METRICS).read_text() == "before"


@pytest.mark.parametrize("play", ["exits 1", "writes nothing", "dies writing"])
def test_a_failed_epoch_is_recorded_the_others_run_and_the_run_exits_non_zero(
    batch, capsys, play
):
    output_dir, plays, _ = batch
    plays[B] = play

    with pytest.raises(SystemExit, match=f"1 epochs failed: {B}"):
        spike_evidence.main(["--all", "--jobs", "2"])

    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith(f"{B} FAILED") for line in lines)
    assert any(line.startswith(f"{A} ok") for line in lines)
    assert "EVENT_SPIKE_EVIDENCE_DONE" not in lines
    # a failed epoch is never where the readers look
    assert [path.parent.name for path in output_dir.glob(f"*/{METRICS}")] == [A]
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["epochs"][A]["status"] == "ok"
    assert manifest["epochs"][B]["status"] == "failed"


def test_an_epoch_folder_without_its_metrics_fails_and_is_not_run(batch, capsys):
    output_dir, _, calls = batch
    (output_dir / B).mkdir(parents=True)

    with pytest.raises(SystemExit, match=f"1 epochs failed: {B}"):
        spike_evidence.main(["--all", "--jobs", "1"])

    assert f"{B} FAILED: {output_dir / B} exists without {METRICS}; delete it" in (
        capsys.readouterr().out.splitlines()
    )
    assert list(calls) == [A]


def test_the_manifest_records_each_epoch_and_the_readers_skip_it(batch):
    output_dir, _, _ = batch

    spike_evidence.main(["--all", "--jobs", "2"])

    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["produced_by"] == (
        "scripts/event_evidence/analyze_event_spike_evidence.py"
    )
    assert manifest["settings"] == {
        "n_sample": 1_000_000,
        "likelihood": "stored",
        "make_figures": False,
    }
    assert manifest["inputs"] == {}
    assert manifest["provenance"] == [{"commit": "abc"}]
    assert sorted(manifest["epochs"]) == [A, B]
    record = manifest["epochs"][A]
    assert record["status"] == "ok"
    assert record["log"] == f"logs/event_spike_evidence/{A}.log"
    assert record["metrics_sha256"] == sha256_file(output_dir / A / METRICS)
    # the readers' one check of a folder of per-epoch folders
    assert analyzed_epoch_files(output_dir, f"*/{METRICS}") == [
        output_dir / A / METRICS,
        output_dir / B / METRICS,
    ]


def test_records_of_other_settings_are_refused_before_anything_runs(batch):
    output_dir, _, calls = batch
    spike_evidence.main(["--all", "--jobs", "1"])
    shutil.rmtree(output_dir / B)
    calls.clear()

    with pytest.raises(SystemExit, match="scored with other settings"):
        spike_evidence.main(["--all", "--jobs", "1", "--n-sample", "5"])

    assert calls == {}


def test_an_epoch_the_register_does_not_analyze_is_refused_before_the_batch(batch):
    _, _, calls = batch

    with pytest.raises(ValueError, match=r"not analyzed epochs: \['other_HPC'\]"):
        spike_evidence.main(["--epoch-identifiers", f"{A},other_HPC", "--jobs", "1"])

    assert calls == {}


def test_no_epoch_to_score_is_an_error(batch, monkeypatch):
    output_dir, _, calls = batch
    monkeypatch.setattr(spike_evidence, "find_sessions", lambda animal: [])

    with pytest.raises(SystemExit, match="no analyzed epoch with a decode"):
        spike_evidence.main(["--all", "--jobs", "1"])

    assert calls == {}
    assert not output_dir.exists()


@pytest.mark.parametrize(
    "argv", [["--jobs", "0"], ["--jobs", "1", "--output-dir", "elsewhere"]]
)
def test_the_batch_refuses_a_bad_job_count_and_an_output_folder(batch, argv):
    with pytest.raises(SystemExit) as refusal:
        spike_evidence.main(["--all", *argv])

    assert refusal.value.code == 2
    assert batch[2] == {}


def test_each_epoch_process_runs_on_the_cpu_with_two_threads(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("JAX_PLATFORMS", "cuda")

    environment = spike_evidence.epoch_environment()

    assert environment["JAX_PLATFORMS"] == "cpu"
    for name in BLAS_THREAD_VARIABLES:
        assert environment[name] == "2"


def test_an_epoch_process_is_this_script_with_its_output_in_the_log(tmp_path):
    log_path = tmp_path / "logs" / "epoch.log"

    status = spike_evidence.run_epoch_process(["--help"], log_path)

    assert status == 0
    assert "--epoch-identifiers" in log_path.read_text()
