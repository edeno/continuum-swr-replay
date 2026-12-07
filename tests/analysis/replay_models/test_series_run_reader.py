"""The one reader of a series run refuses a run that was not read whole, a
held-out stage of other fits, and a run table without its provenance:
``analysis/replay_models/series_run_reader.py``, on the made-up tables of
``tests/support/_rate_series_summaries.py``; and a run named on the command
line has its one held-out stage (``series_run_reader.only_heldout_dir``)."""

from __future__ import annotations

import pytest

from continuum_swr_replay import paths
from continuum_swr_replay.analysis.replay_models import (
    series_run_reader as reader,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    only_heldout_dir,
    series_run,
)
from tests.support._rate_series_summaries import (
    RUN_PLAN,
    heldout_scores,
    summary_tables,
    write_heldout,
    write_plan,
    write_run,
)

CLOCK = "clock_curves"
CLOCK_OVER = "clock_curves__over_animals__animal"


@pytest.fixture
def tables():
    return summary_tables()


# --- The reader refuses a run that was not read whole ---------------------------


def test_the_complete_made_up_run_is_read(tmp_path, tables):
    run = write_run(tmp_path / "run", tables)
    assert set(reader.read_summaries(run, tables)) == set(tables)


def test_an_optional_table_is_read_when_the_run_holds_it(tmp_path, tables):
    run = write_run(tmp_path / "run", tables)
    read = reader.read_summaries(run, ["values"], [CLOCK, "not_stored"])
    assert list(read) == ["values", CLOCK]


def test_a_missing_table_is_refused_naming_the_family_s_run(tmp_path, tables):
    run = write_run(tmp_path / "models_content_series" / "run", tables)
    with pytest.raises(FileNotFoundError, match="models_content_series/run.*'nope'"):
        reader.read_summaries(run, ["nope"])


def test_a_table_marked_partial_is_refused_by_name(tmp_path, tables):
    tables[CLOCK_OVER]["partial"] = True
    run = write_run(tmp_path / "run", tables)
    with pytest.raises(ValueError, match=f"'{CLOCK_OVER}'.*partial"):
        reader.read_summaries(run, tables)


def test_a_table_missing_a_planned_animal_is_refused_by_name(tmp_path, tables):
    tables["lag_curves"]["animals_read"] = "a1,a3"
    run = write_run(tmp_path / "run", tables)
    with pytest.raises(ValueError, match="'lag_curves'.*a2"):
        reader.read_summaries(run, tables)


def test_a_table_without_the_completeness_columns_is_refused(tmp_path, tables):
    tables["values"] = tables["values"].drop(columns="partial")
    run = write_run(tmp_path / "run", tables)
    with pytest.raises(ValueError, match="partial"):
        reader.read_summaries(run, tables)


# --- The held-out stage: its scores, and the plan of its fits ------------------------


def test_the_heldout_scores_of_a_run_read_whole_are_read(tmp_path):
    folder = write_heldout(tmp_path / "run", heldout_scores())
    scores = reader.read_heldout_scores(folder)
    assert len(scores) == len(heldout_scores())


def test_heldout_scores_marked_partial_or_missing_are_refused(tmp_path):
    scores = heldout_scores()
    scores["partial"] = True
    folder = write_heldout(tmp_path / "run", scores)
    with pytest.raises(ValueError, match="partial"):
        reader.read_heldout_scores(folder)
    with pytest.raises(FileNotFoundError, match="no held-out scores"):
        reader.read_heldout_scores(tmp_path / "elsewhere")


def test_runs_with_the_same_fits_pass(tmp_path):
    """Two runs that differ only in what does not define the fits (the run
    id, the commit, when the inputs were hashed) are the same fits."""
    other = {
        **RUN_PLAN,
        "run_id": "other",
        "commit": "x",
        "inputs": {"event_table": {"sha256": "abc", "hashed_at": "now"}},
    }
    reader.check_same_fits(
        write_plan(tmp_path / "a"), write_plan(tmp_path / "b", other)
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("sessions", {"a1": [["a1", "20200101", "02_r1"]]}),
        ("kinds", ["swr", "no_swr"]),
        ("models", ["B0", "joint"]),
        ("settings", {"weak_prior_sd": 3.0}),
        ("inputs", {"event_table": {"sha256": "def", "hashed_at": "then"}}),
    ],
)
def test_a_heldout_stage_of_other_fits_is_refused_naming_what_differs(
    tmp_path, key, value
):
    run = write_plan(tmp_path / "a")
    other = write_plan(tmp_path / "b", {**RUN_PLAN, key: value})
    with pytest.raises(ValueError, match=f"differ in {key}"):
        reader.check_same_fits(run, other)


def test_a_plan_without_a_key_that_defines_the_fits_is_refused(tmp_path):
    plan = {k: v for k, v in RUN_PLAN.items() if k != "models"}
    with pytest.raises(ValueError, match="models"):
        reader.check_same_fits(
            write_plan(tmp_path / "a"), write_plan(tmp_path / "b", plan)
        )


def test_a_run_with_one_heldout_settings_folder_gives_it(tmp_path):
    run_dir = tmp_path / "run"
    settings = run_dir / "heldout" / "folds5_block5_reml_models0"
    settings.mkdir(parents=True)
    (run_dir / "heldout" / "models.json").write_text("{}")  # a file is not a setting
    assert only_heldout_dir(run_dir) == settings


def test_a_figure_reads_a_given_run_with_its_stage_or_the_pinned_one(
    tmp_path, processed_data_root
):
    run_dir = tmp_path / "run"
    settings = run_dir / "heldout" / "folds5_block5_reml_models0"
    settings.mkdir(parents=True)
    assert series_run("rate", run_dir) == (run_dir, settings)
    assert series_run("content") == (
        paths.content_series_run_dir(),
        paths.series_heldout_dir("content"),
    )


def test_a_run_without_one_heldout_settings_folder_is_refused(tmp_path):
    run_dir = tmp_path / "run"
    with pytest.raises(FileNotFoundError, match="has 0 held-out settings"):
        only_heldout_dir(run_dir)
    for name in ("folds5_block5_held_models0", "folds5_block5_reml_models0"):
        (run_dir / "heldout" / name).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="has 2 held-out settings"):
        only_heldout_dir(run_dir)


# --- A figure's record names the commit of every run table it read --------------


def test_a_figure_record_refuses_a_run_table_without_its_provenance(tmp_path, tables):
    """A run's summary table is written by a stage, with a provenance sidecar: a
    table without one was not made by the run, and a figure does not record it
    with no commit."""
    from continuum_swr_replay.runs.fit_provenance import fit_provenance_path

    run = write_run(tmp_path / "run", tables)
    table = run / "summaries" / f"{CLOCK}.parquet"
    assert reader.summary_paths(run, [CLOCK], require_provenance=True) == [table]
    fit_provenance_path(table).unlink(missing_ok=True)
    assert reader.summary_paths(run, [CLOCK]) == [table]
    with pytest.raises(FileNotFoundError, match=CLOCK):
        reader.summary_paths(run, [CLOCK], require_provenance=True)
