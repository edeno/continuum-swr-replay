"""Where the full check of a stored fit runs (the lead's decision of
2026-12-07, B): a read stage takes a fit whose stored column sum was changed
(it does not build the matrix of the rows); the checks stage, the held-out
stage (its folds read the full-data fits) and the verify step refuse it,
naming the column sum."""

from __future__ import annotations

import json

import pytest

from continuum_swr_replay.analysis.replay_models import series_runner as rs
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.io import sha256_file
from scripts.replay_models import verify_series_fits as verify_script
from scripts.replay_models.rate import assess_rate_series as assess
from scripts.replay_models.rate import fit_rate_series as fit_script
from scripts.replay_models.rate import read_rate_series as read_script
from tests.scripts.replay_models.rate.conftest import _plan, _status


def _change_a_column_sum(run_dir) -> str:
    """Add 1 to the first column sum of chimi's stored B0 animal fit, and
    record the changed files as the fit piece's outputs (so that only the
    design check can refuse it); returns the column's name."""
    path = sp.fit_path(run_dir, "chimi", "swr", "B0", "animal")
    records = sp.part_path(path, "records.jsonl")
    lines = records.read_text().splitlines()
    first = json.loads(lines[0])
    name = next(iter(first["column_sums"]))
    first["column_sums"][name]["sum"] += 1.0
    lines[0] = json.dumps(first)
    records.write_text("\n".join(lines) + "\n")
    header = json.loads(path.read_text())
    header["parts"]["records"]["sha256"] = sha256_file(records)
    path.write_text(json.dumps(header))
    status = sp.status_path(run_dir, sp.Piece("fit", "chimi", "swr", "B0"))
    recorded = json.loads(status.read_text())
    recorded["outputs"] = [
        sp._file_record(path) if entry["path"] == str(path) else entry
        for entry in recorded["outputs"]
    ]
    status.write_text(json.dumps(recorded))
    return name


def test_the_full_check_runs_in_the_checks_and_heldout_stages_not_at_a_read(
    simulated, tmp_path
):
    run_dir = _plan(tmp_path, "--kinds", "swr", "--fit-by", "animal", models=("B0",))
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    fit_script.main(["fit", "--run-dir", str(run_dir)])
    name = _change_a_column_sum(run_dir)
    # a read does not compare the column sums
    read_script.main(["read", "--run-dir", str(run_dir)])
    assert _status(run_dir, "read")["chimi__swr__B0__animal"]["status"] == "ok"
    # the checks stage refuses the fit
    with pytest.raises(SystemExit):
        assess.main(["checks", "--run-dir", str(run_dir)])
    status = _status(run_dir, "checks")
    assert status["chimi__swr__B0__animal"]["status"] == "failed"
    assert f"column sum '{name}'" in status["chimi__swr__B0__animal"]["error"]
    assert status["j16__swr__B0__animal"]["status"] == "ok"
    # the held-out stage's folds read the full-data fit, fully checked
    models = ["--models", "B0", "--n-folds", "2", "--penalties", "held"]
    with pytest.raises(SystemExit):
        assess.main(["heldout", "--run-dir", str(run_dir), *models])
    tag = rs.heldout_tag(2, 5, "held", ["B0"])
    status = _status(run_dir, f"heldout__{tag}")
    for k in range(2):
        entry = status[f"chimi__swr__animal__fold{k}"]
        assert entry["status"] == "failed"
        assert f"column sum '{name}'" in entry["error"]
    assert status["j16__swr__animal__fold0"]["status"] == "ok"
    # the verify step records the fit as failed, the others as passed
    assert verify_script.main(["--run-dir", str(run_dir)]) == 1
    record = json.loads((run_dir / rs.VERIFIED_FITS).read_text())
    failed = {n: e for n, e in record["fits"].items() if not e["passed"]}
    assert list(failed) == ["fits/chimi__swr__B0__animal.fit.json"]
    assert (
        f"column sum '{name}'"
        in failed["fits/chimi__swr__B0__animal.fit.json"]["error"]
    )
    assert record["n_fits"] == 2 and record["n_passed"] == 1
    assert not record["all_passed"] and record["family"] == "rate"


def test_the_verify_step_records_every_fit_passed(simulated, tmp_path):
    run_dir = _plan(
        tmp_path, "--kinds", "swr", "--fit-by", "animal", "day", models=("B0",)
    )
    fit_script.main(["cohort", "--run-dir", str(run_dir)])
    fit_script.main(["fit", "--run-dir", str(run_dir)])
    assert verify_script.main(["--run-dir", str(run_dir)]) == 0
    record = json.loads((run_dir / rs.VERIFIED_FITS).read_text())
    assert sorted(record["fits"]) == [
        f"fits/{a}__swr__B0__{u}.fit.json"
        for a in ("chimi", "j16")
        for u in ("animal", "day")
    ]
    assert record["all_passed"]
    for name, entry in record["fits"].items():
        assert entry["sha256"] == sha256_file(run_dir / name)
