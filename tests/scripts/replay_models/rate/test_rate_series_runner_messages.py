"""The runner's refusals name what is wrong: a summary with no piece to
read, a folder without a plan, and a family registered with a stage it
cannot run."""

from __future__ import annotations

import dataclasses

import pytest

from continuum_swr_replay.analysis.replay_models import series_runner as rs
from tests.scripts.replay_models.rate.conftest import _plan


def test_a_partial_summary_with_no_piece_read_is_refused_naming_the_stage(
    simulated, tmp_path
):
    run_dir = _plan(tmp_path, "--fit-by", "animal", models=("B0",))
    plan = rs.read_plan(run_dir)
    with pytest.raises(RuntimeError, match=r"no planned piece of the stage cohort"):
        rs.completeness(run_dir, plan, ("cohort",), allow_partial=True)


def test_a_folder_without_a_plan_names_the_familys_plan_script(tmp_path):
    with pytest.raises(SystemExit, match="fit_content_series.py plan"):
        rs.read_plan(tmp_path, family="content")
    with pytest.raises(SystemExit, match="fit_rate_series.py plan"):
        rs.read_plan(tmp_path, family="rate")


def test_a_family_with_a_heldout_stage_and_no_compared_models_is_refused():
    with pytest.raises(ValueError, match="heldout stage needs compared_models"):
        dataclasses.replace(rs.FAMILIES["rate"], heldout=None, compared_models=None)


def test_a_family_whose_checked_models_it_does_not_have_is_refused():
    with pytest.raises(ValueError, match="C99"):
        dataclasses.replace(rs.FAMILIES["content"], check_models=("C6", "C99"))
