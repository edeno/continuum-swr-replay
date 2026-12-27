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


# --- The rules of a finished run ---------------------------------------------------


def _stored_run(root, settings=None):
    """A run folder with one stored cohort (the store's writer) and one fit
    header holding ``settings`` (the store's entry) and its cohort's rules, as
    a run made now."""
    import json

    from continuum_swr_replay.analysis.event_definition.analysis_rules import (
        analysis_rules,
    )
    from continuum_swr_replay.analysis.replay_models import series_io
    from continuum_swr_replay.analysis.replay_models.series_form import (
        VisitRateSettings,
    )
    from continuum_swr_replay.runs import series_pieces as sp

    settings = settings or VisitRateSettings()
    run = root / "run"
    rules = analysis_rules(settings)
    series_io.save_cohort(
        sp.cohort_path(run, "rat", "swr"), series_io.StoredCohort({}, {}, {}), rules
    )
    fit = sp.fit_path(run, "rat", "swr", "B1", "animal")
    fit.parent.mkdir(parents=True)
    entry = series_io.settings_entry(settings)
    fit.write_text(
        json.dumps({"format": series_io.FIT_FORMAT, "settings": entry, "rules": rules})
    )
    return run


def test_a_run_under_the_papers_rules_is_current(tmp_path):
    assert reader.rules_staleness_of_run(_stored_run(tmp_path)) is None


@pytest.mark.parametrize(
    "change, reason",
    [
        (
            "visit_end",
            "visit_end: 'last_nose_poke', now 'final_beam_break' "
            "(session_cache.VISIT_END)",
        ),
        (
            "pin",
            "intervals_run: None, now 'another_run' "
            "(pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN)",
        ),
        ("default_set", "selection.active_reasons: ["),
        (
            "cap",
            "selection.visit_time_cap_s: 60.0, now 45.0 "
            "(analysis.constants.VISIT_TIME_CAP_S)",
        ),
        (
            "arrival_range",
            "selection.arrival_range_s: 20.0, now 60.0 "
            "(analysis.constants.ARRIVAL_RANGE_S)",
        ),
    ],
)
def test_a_run_under_other_rules_is_stale_naming_them(
    tmp_path, monkeypatch, change, reason
):
    """A code-only change of the visit end, the pin of the analysis-only
    intervals, the default set of exclusions or the cap, or a run made with
    another arrival range (a sensitivity run), makes a finished run stale,
    each rule named with its constant, and the advice to refit."""
    from continuum_swr_replay import pinned_runs, session_cache
    from continuum_swr_replay.analysis import constants
    from continuum_swr_replay.analysis.event_definition import (
        analysis_exclusions,
    )
    from continuum_swr_replay.analysis.event_definition import (
        analysis_rules as ar,
    )
    from continuum_swr_replay.analysis.replay_models.series_form import (
        VisitRateSettings,
    )

    if change == "arrival_range":
        run = _stored_run(tmp_path, VisitRateSettings(arrival_range_s=20.0))
    else:
        run = _stored_run(tmp_path)
    if change == "visit_end":
        monkeypatch.setattr(session_cache, "VISIT_END", "final_beam_break")
    elif change == "pin":
        monkeypatch.setattr(pinned_runs, "ANALYSIS_ONLY_INTERVALS_RUN", "another_run")
        monkeypatch.setattr(ar, "_pinned_intervals", lambda run: {})
        monkeypatch.setattr(ar, "intervals_run_staleness", lambda: None)
    elif change == "default_set":
        monkeypatch.setattr(analysis_exclusions, "DEFAULT_ACTIVE_REASONS", ())
    elif change == "cap":
        monkeypatch.setattr(constants, "VISIT_TIME_CAP_S", 45.0)
    note = reader.rules_staleness_of_run(run)
    assert note.startswith(
        "the series run 'run' was made under other rules than the paper's: "
    )
    assert reason in note and note.endswith("refit before citing")


def test_a_run_is_stale_when_the_pinned_intervals_run_has_other_rules(
    tmp_path, monkeypatch
):
    """A pinned analysis-only intervals run made by other rules than the
    code's makes a finished run stale, with that run's own reason."""
    from continuum_swr_replay import pinned_runs
    from continuum_swr_replay.analysis.event_definition import analysis_rules

    monkeypatch.setattr(pinned_runs, "ANALYSIS_ONLY_INTERVALS_RUN", "run_old")
    monkeypatch.setattr(analysis_rules, "_pinned_intervals", lambda run: {})
    run = _stored_run(tmp_path)
    monkeypatch.setattr(
        analysis_rules,
        "intervals_run_staleness",
        lambda: "the analysis-only intervals run run_old was made with other rules",
    )
    note = reader.rules_staleness_of_run(run)
    assert "run_old was made with other rules" in note
    assert note.endswith("refit before citing")


def test_a_run_from_before_the_rules_is_stale_to_refit(tmp_path):
    """A run whose store predates the record (no headers, as the pickled draft
    runs; or a header without its rules) is stale, to be refitted, as a fit
    without a provenance record is; a fit header whose rules disagree with its
    settings is stale too (read, not raised)."""
    import json

    empty = tmp_path / "pickled"
    (empty / "cohorts").mkdir(parents=True)
    note = reader.rules_staleness_of_run(empty)
    assert "stores no cohort or fit header" in note
    assert note.endswith("refit before citing")

    run = _stored_run(tmp_path)
    (fit,) = (run / "fits").glob("*.fit.json")
    header = json.loads(fit.read_text())
    header["rules"]["selection"]["visit_time_cap_s"] = 20.0
    fit.write_text(json.dumps(header))
    note = reader.rules_staleness_of_run(run)
    assert "does not agree with its settings: selection.visit_time_cap_s" in note

    (cohort,) = (run / "cohorts").glob("*.cohort.json")
    header = json.loads(cohort.read_text())
    del header["rules"]
    cohort.write_text(json.dumps(header))
    note = reader.rules_staleness_of_run(run)
    assert note == (
        "the series run 'run' was made before the rules were recorded; refit "
        "before citing"
    )


# --- The verify record of a finished run's fits ------------------------------------


def _verified(run, edit=None):
    """Write the run's verify record as ``series_runner.verify_fits`` writes
    it (every stored fit, its header's sha256 now, passed), changed by
    ``edit(fits)``."""
    import json

    from continuum_swr_replay.analysis.replay_models.series_run_reader import (
        VERIFIED_FITS,
        stored_fit_files,
    )
    from continuum_swr_replay.runs.io import sha256_file

    fits = {
        str(p.relative_to(run)): {"sha256": sha256_file(p), "passed": True, "error": ""}
        for p in stored_fit_files(run)
    }
    if edit is not None:
        edit(fits)
    (run / VERIFIED_FITS).write_text(json.dumps({"fits": fits}))


def test_a_run_is_pending_until_every_fit_is_verified_as_it_is_now(tmp_path):
    """A run's values are pending unless verified_fits.json lists every fit
    header of the run with the sha256 it has now and every one passed: no
    record, a failed fit, a fit missing from the record and a fit changed
    since are each named in words; a complete record leaves the run current."""
    from continuum_swr_replay.analysis.replay_models.series_run_reader import (
        series_run_staleness,
        verified_fits_staleness,
    )

    run = _stored_run(tmp_path)
    (fit,) = (run / "fits").glob("*.fit.json")
    name = str(fit.relative_to(run))

    note = series_run_staleness(run)
    assert "the run's fits were not verified (the series run 'run' has no " in note
    assert note.endswith(
        "run scripts/replay_models/verify_series_fits.py before citing"
    )

    _verified(run)
    assert verified_fits_staleness(run) is None
    assert series_run_staleness(run) is None

    _verified(run, lambda fits: fits[name].update(passed=False, error="mismatch"))
    assert f"the fits ['{name}'] failed the full check" in series_run_staleness(run)

    _verified(run, lambda fits: fits.clear())
    assert f"does not list the fits ['{name}']" in verified_fits_staleness(run)

    _verified(run, lambda fits: fits[name].update(sha256="0" * 64))
    assert f"the run's fits were verified before fit {name} changed" in (
        series_run_staleness(run)
    )
    # the fit changed after a complete record
    _verified(run)
    fit.write_text(fit.read_text() + " ")
    assert f"verified before fit {name} changed" in verified_fits_staleness(run)


def test_a_pickled_draft_run_has_one_reason_not_two(tmp_path):
    """A run that stores no headers (a pickled draft) reads stale to refit,
    and is not also said to lack a verify record."""
    from continuum_swr_replay.analysis.replay_models.series_run_reader import (
        series_run_staleness,
    )

    empty = tmp_path / "pickled"
    (empty / "cohorts").mkdir(parents=True)
    note = series_run_staleness(empty)
    assert "stores no cohort or fit header" in note
    assert "verified" not in note


# --- Another family's headers ---------------------------------------------------------


def test_a_run_of_another_family_is_read_by_its_record_of_the_rules(tmp_path):
    """The mPFC series' headers have other formats and the same ``rules`` and
    ``settings``: the run is read by its record, whatever its format; one whose
    headers hold no record (made before) is stale."""
    import json

    from continuum_swr_replay.analysis.event_definition.analysis_rules import (
        analysis_rules,
    )
    from continuum_swr_replay.analysis.replay_models import series_io
    from continuum_swr_replay.analysis.replay_models.series_form import (
        VisitRateSettings,
    )
    from continuum_swr_replay.analysis.replay_models.series_run_reader import (
        series_run_staleness,
    )
    from continuum_swr_replay.runs import series_pieces as sp

    run = tmp_path / "run"
    cohort = sp.cohort_path(run, "rat", "20200101")
    cohort.parent.mkdir(parents=True)
    cohort.write_text(
        json.dumps({"format": "mpfc_cohort_7", "rules": analysis_rules()})
    )
    fit = sp.fit_path(run, "rat", "20200101", "M1", "day")
    fit.parent.mkdir(parents=True)
    fit.write_text(
        json.dumps(
            {
                "format": "mpfc_day_fit_6",
                "settings": series_io.settings_entry(VisitRateSettings()),
                "rules": analysis_rules(),
            }
        )
    )
    assert reader.rules_staleness_of_run(run) is None
    assert "the run's fits were not verified" in series_run_staleness(run)
    _verified(run)
    assert series_run_staleness(run) is None
    cohort.write_text(json.dumps({"format": "mpfc_cohort_6"}))
    assert "made before the rules were recorded" in series_run_staleness(run)


def test_a_runs_models_are_compared_with_the_tables_now(tmp_path):
    """``model_terms_staleness``: None when each model read has the terms the
    plan recorded; the names of those that changed or were not in the run;
    and a plan without the record."""
    import json

    from continuum_swr_replay.analysis.replay_models.content.models import MODELS
    from continuum_swr_replay.analysis.replay_models.series_run_reader import (
        model_terms_staleness,
    )

    read = {m: MODELS[m] for m in ("C6", "joint")}
    terms = {m: list(spec.terms) for m, spec in read.items()}

    def note(plan):
        (tmp_path / "run.json").write_text(json.dumps(plan))
        return model_terms_staleness(tmp_path, read)

    assert note({"model_terms": terms}) is None
    assert "['joint']" in note({"model_terms": {**terms, "joint": terms["C6"]}})
    assert "['C6']" in note({"model_terms": {"joint": terms["joint"]}})
    assert "does not record its models' terms" in note({})
