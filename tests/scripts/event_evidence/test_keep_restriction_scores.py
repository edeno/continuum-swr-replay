"""Keeping the stored restriction scores on remade decode frames
(``scripts/event_evidence/keep_restriction_scores.py``): what is kept, what each
check refuses, an epoch taken from a rerun, and the manifest the readers take.

One hand-made epoch (the frame, trials and SWRs of
``test_nonlocal_restriction_epoch``), its stored run and its old and new frames on
disk; the loader, the SWR source, the encoding's refit and the run's header are
replaced at their boundaries, and the pool is a thread."""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.analysis.event_evidence import epoch_folds
from continuum_swr_replay.analysis.event_evidence import heldout_runs as hr
from continuum_swr_replay.analysis.event_evidence import restriction_contrasts as rc
from continuum_swr_replay.analysis.event_evidence.per_event_run import (
    EpochInputs,
    file_input,
    trials_input,
)
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.decoding.results import ENCODING_KEY
from continuum_swr_replay.paths import (
    NONLOCAL_RESTRICTION_BINS_NAME,
    NONLOCAL_RESTRICTION_NAME,
)
from continuum_swr_replay.runs.epoch_records import (
    gather_manifest,
    record_path,
    write_record,
)
from continuum_swr_replay.runs.io import output_path, read_complete_run, sha256_file
from scripts.event_evidence import keep_restriction_scores as keep
from tests.analysis.event_evidence.test_nonlocal_restriction_epoch import (
    CATEGORY,
    EPOCH,
    EVENTS,
    FOLDS,
    IN_SWR,
    TIME,
    TRIALS,
    _frame,
    _scores,
)

NAME, BINS = NONLOCAL_RESTRICTION_NAME, NONLOCAL_RESTRICTION_BINS_NAME
SWR_FILES = {
    "events": {"path": "events.parquet", "sha256": "e"},
    "observed": {"path": "observed.parquet", "sha256": "o"},
}


def _new_frame() -> pd.DataFrame:
    """A decode frame with what the script compares; NaN speed at bin 6."""
    return _frame().assign(
        nwb_file_name="wilbur20210329_.nwb",
        animal="wilbur",
        day=20210329,
        epoch="02_r1",
        MUA_zscore=np.linspace(-1, 2, len(TIME)),
        non_local_event=0,
    )


def _encoding() -> dict:
    return {
        "encoding_spike_waveform_features": [np.ones((2, 4)), np.zeros((1, 4))],
        "encoding_positions": [np.zeros((2, 2)), np.ones((1, 2))],
    }


class Setting:
    """The epoch on disk and what its loader returns; a test changes a part of it
    and calls :meth:`run`."""

    def __init__(self, root):
        self.data, self.old, self.stored, self.output = (
            root / name for name in ("data", "old", "stored", "kept")
        )
        for folder in (self.data, self.old, self.stored):
            folder.mkdir()
        self.frame, self.trials, self.encoding = _new_frame(), TRIALS, _encoding()
        self.events = EVENTS
        self.is_training = ~IN_SWR
        self.paths = decode_paths(EPOCH, self.data)
        self.paths.detector.write_bytes(b"detector")
        # the old frame: other labels of the non-local events only
        old_path = decode_paths(EPOCH, self.old).data_over_time
        _new_frame().assign(non_local_event=1).to_pickle(old_path)
        _, self.margin, self.counts = epoch_folds.epoch_folds(TIME, TRIALS)
        self.write_run(
            self.stored,
            file_input(old_path),
            {"commit": "scored", "non_local_detector_version": "1"},
            {"fit_source": "stored"},
            {"stored_fit": {"sha256": "f", "path": "stored fit"}},
        )

    def header(self, produced_by="runner"):
        return {
            "produced_by": produced_by,
            "provenance": {"commit": "now", "non_local_detector_version": "1"},
            "settings": {
                "fit": rc.FIT,
                "fold_design": epoch_folds.TRIAL_DESIGN,
                "swr_source": keep.swr_source.swr_source_name(),
                "models": list(rc.ALL_MODELS),
            },
            "inputs": {},
        }

    def write_run(self, folder, frame_input, provenance, settings, inputs, full=0.0):
        """A run of the epoch as the runner writes it."""
        scores = _scores().assign(block=FOLDS, category=pd.Categorical(CATEGORY))
        scores["full"] += np.float32(full)
        bins_path = output_path(EPOCH, folder, BINS)
        scores.to_parquet(bins_path)
        rc.restriction_sums(scores, scores["category"]).reset_index().assign(
            epoch_id=EPOCH
        ).to_parquet(output_path(EPOCH, folder, NAME))
        masks = epoch_folds.fold_training_masks(~IN_SWR, FOLDS, 5, self.margin)
        record = {
            "status": "ok",
            "folds": [{"n_training_bins": int(m.sum())} for m in masks],
            "margin_bins": self.margin,
            **self.counts,
            "n_missing": 0,
            "n_in_swr_label": 99,
            "bins_table_bytes": bins_path.stat().st_size,
            "epoch_inputs": {
                "data_over_time": frame_input,
                "detector": file_input(self.paths.detector),
                "trials": trials_input(TRIALS),
                **{f"swr_{k}": v for k, v in SWR_FILES.items()},
            },
        }
        header = self.header()
        header["settings"] |= settings
        header |= {"provenance": provenance, "inputs": inputs}
        write_record(folder, EPOCH, NAME, header, record)
        gather_manifest(folder, NAME, header)

    def edit_stored(self, **changes):
        path = record_path(self.stored, EPOCH, NAME)
        path.write_text(json.dumps(json.loads(path.read_text()) | changes))

    def epoch_inputs(self, epoch_id, data_dir, *, trials):
        assert (epoch_id, data_dir, trials) == (EPOCH, self.data, True)
        loaded = {
            "spike_times": [],
            "marks": [],
            "is_training": self.is_training,
            "is_missing": np.zeros(len(TIME), dtype=bool),
            "trials": self.trials,
        }
        detector = SimpleNamespace(encoding_model_={ENCODING_KEY: _encoding()})
        time = self.frame.index.to_numpy()
        return EpochInputs(self.paths, self.frame, time, loaded, detector)

    def run(self, *extra):
        self.frame.to_pickle(self.paths.data_over_time)
        keep.main(
            ["--stored-dir", str(self.stored), "--old-decode-dir", str(self.old)]
            + ["--output-dir", str(self.output), "--epochs", EPOCH, *extra]
        )
        return self.record()

    def record(self):
        return json.loads(record_path(self.output, EPOCH, NAME).read_text())

    def refused(self, match):
        """The run exits naming the epoch, whose record names what differs and
        whose tables are not written."""
        with pytest.raises(SystemExit, match=f"1 epochs failed: {EPOCH}"):
            self.run()
        record = self.record()
        assert record["status"] == "failed"
        assert match in record["error"]
        assert not output_path(EPOCH, self.output, NAME).exists()
        manifest = json.loads((self.output / "manifest.json").read_text())
        assert manifest["epochs"][EPOCH]["status"] == "failed"


@pytest.fixture
def setting(tmp_path, monkeypatch):
    setting = Setting(tmp_path)
    monkeypatch.setattr(keep, "processed_data_dir", lambda: setting.data)
    monkeypatch.setattr(keep, "run_header", setting.header)
    monkeypatch.setattr(keep, "epoch_inputs", setting.epoch_inputs)
    monkeypatch.setattr(keep, "refit_encoding", lambda *args: setting.encoding)
    monkeypatch.setattr(
        keep, "ProcessPoolExecutor", lambda jobs, **options: ThreadPoolExecutor(jobs)
    )
    monkeypatch.setattr(
        keep.swr_source,
        "epoch_source",
        lambda epoch_id: SimpleNamespace(events=setting.events),
    )
    monkeypatch.setattr(keep.swr_source, "swr_source_files", lambda epoch_id: SWR_FILES)
    return setting


def test_an_epoch_whose_labels_alone_changed_is_kept(setting):
    old = json.loads(record_path(setting.stored, EPOCH, NAME).read_text())
    record = setting.run()
    assert record["status"] == "ok"
    for name in (NAME, BINS):
        new, stored = (
            output_path(EPOCH, d, name) for d in (setting.output, setting.stored)
        )
        assert not new.is_symlink() and not new.samefile(stored)
        assert sha256_file(new) == sha256_file(stored)
    new_frame = sha256_file(setting.paths.data_over_time)
    assert record["epoch_inputs"]["data_over_time"]["sha256"] == new_frame
    kept = record["kept_scores"]
    assert kept["epoch_inputs"] == old["epoch_inputs"]
    assert kept["epoch_inputs"]["data_over_time"]["sha256"] != new_frame
    assert kept["scores"] == "not recomputed"
    assert kept["stored_run"]["path"] == str(setting.stored)
    assert (kept["fit_source"], kept["inputs"]) == ("stored", old["inputs"])
    assert {"frame head_speed", "category", "block", "detector"} <= set(
        kept["checked_equal"]
    )
    # the code that made the scores, and the label count of the new frame
    assert record["provenance"]["commit"] == "scored"
    assert kept["provenance"]["commit"] == "now"
    assert record["n_in_swr_label"] == 2
    assert record["folds"] == old["folds"]


def test_the_readers_take_the_kept_run(setting, monkeypatch):
    setting.run()
    manifest = hr.read_output_manifest(setting.output)
    hr.require_fold_fit(manifest, "the kept run")
    features = {
        "epochs": {
            EPOCH: {"decode": {"sha256": sha256_file(setting.paths.data_over_time)}}
        }
    }
    assert hr.restriction_inputs_note(setting.output, [EPOCH], None, features) is None
    # the stored run is the stale one
    note = hr.restriction_inputs_note(setting.stored, [EPOCH], None, features)
    assert "record another decode frame" in note
    table = read_complete_run(setting.output, NAME, [EPOCH])
    assert set(table["epoch_id"]) == {EPOCH} and len(table) == 4
    monkeypatch.setattr(pinned_runs, "SWR_INVENTORY_RUN", "another")
    assert hr.restriction_inputs_note(setting.output, [EPOCH], None, features)


@pytest.mark.parametrize("column", keep.FRAME_COLUMNS)
def test_a_changed_frame_column_is_refused(setting, column):
    values = setting.frame[column].copy()
    values.iloc[3] = values.iloc[3] + values.iloc[3]
    if column == "head_position_x":  # a missing value is a difference too
        values.iloc[3] = np.nan
    setting.frame[column] = values
    setting.refused(f"the frame's {column}")


def test_a_changed_dtype_is_refused(setting):
    setting.frame["linear_position"] = setting.frame["linear_position"].astype("f4")
    setting.refused("the frame's linear_position")


def test_another_time_axis_is_refused(setting):
    time = TIME.copy()
    time[1] += 1e-9
    setting.frame.index = pd.Index(time, name="time")
    setting.refused("time axis")


def test_a_changed_category_is_refused(setting):
    """Excluded time is not a column of the stored frame: the category is."""
    setting.frame["in_excluded_time"] = False
    setting.refused("category at 1 bins")


def test_another_swr_is_refused(setting):
    setting.events = EVENTS.iloc[:2]
    setting.refused("in_swr at 1 bins")


def test_changed_folds_are_refused(setting):
    setting.trials = TRIALS.drop(index=2)
    setting.refused("folds at ")


def test_another_trials_digest_with_the_same_folds_is_kept(setting):
    """A trial before the time axis, read now, does not enter the folds."""
    before = TRIALS.iloc[[0]].assign(
        movement_start_time=TIME[0] - 10, end_time=TIME[0] - 5
    )
    setting.trials = pd.concat([before, TRIALS], ignore_index=True)
    record = setting.run()
    assert record["epoch_inputs"]["trials"] == trials_input(setting.trials)
    assert record["kept_scores"]["epoch_inputs"]["trials"] == trials_input(TRIALS)


def test_other_training_bins_are_refused(setting):
    setting.edit_stored(folds=[{"n_training_bins": 7}] * 5)
    setting.refused("n_training_bins")


def test_other_spikes_are_refused(setting):
    setting.encoding["encoding_spike_waveform_features"][1][0, 2] = 0.5
    setting.refused("the spikes")


def test_another_detector_is_refused(setting):
    setting.paths.detector.write_bytes(b"another detector")
    setting.refused("made from other inputs: ['detector']")


def test_an_old_frame_that_is_not_the_recorded_one_is_refused(setting):
    _new_frame().to_pickle(decode_paths(EPOCH, setting.old).data_over_time)
    setting.refused("is not the run's")


def test_another_setting_is_refused(setting):
    setting.edit_stored(
        settings=setting.header()["settings"] | {"swr_source": "another"}
    )
    setting.refused("setting swr_source: another stored")


def _rerun(setting, root, **record_changes):
    rerun = root / "rerun"
    rerun.mkdir()
    setting.frame.to_pickle(setting.paths.data_over_time)
    provenance = {"commit": "rerun", "non_local_detector_version": "1"}
    frame = file_input(setting.paths.data_over_time)
    setting.write_run(rerun, frame, provenance, {}, {}, full=0.5)
    path = record_path(rerun, EPOCH, NAME)
    path.write_text(json.dumps(json.loads(path.read_text()) | record_changes))
    return rerun


def test_a_refused_epoch_is_taken_from_the_rerun(setting, tmp_path):
    """A second call into the same folder, with the rerun of the refused epoch."""
    setting.edit_stored(n_groups=3)
    setting.refused("n_groups: 3 stored")
    rerun = _rerun(setting, tmp_path)
    record = setting.run("--rerun-dir", str(rerun))
    assert record["status"] == "ok" and "kept_scores" not in record
    assert record["taken_from_rerun"] == str(rerun)
    assert record["provenance"]["commit"] == "rerun"
    assert sha256_file(output_path(EPOCH, setting.output, BINS)) == sha256_file(
        output_path(EPOCH, rerun, BINS)
    )
    assert len(read_complete_run(setting.output, NAME, [EPOCH])) == 4


def test_a_rerun_of_other_inputs_or_settings_is_refused(setting, tmp_path):
    rerun = _rerun(setting, tmp_path, settings={"fit": "another"})
    with pytest.raises(SystemExit):
        setting.run("--rerun-dir", str(rerun))
    assert "other settings" in setting.record()["error"]
    shutil.rmtree(rerun)
    rerun = _rerun(setting, tmp_path)
    setting.frame["MUA_zscore"] += 1.0  # a newer frame than the rerun's
    with pytest.raises(SystemExit):
        setting.run("--rerun-dir", str(rerun))
    assert "other inputs: ['data_over_time']" in setting.record()["error"]


def test_a_folder_of_another_run_is_not_written_into(setting):
    shutil.copytree(setting.stored, setting.output)
    before = sorted(p.name for p in setting.output.iterdir())
    with pytest.raises(SystemExit, match="not this script's"):
        setting.run()
    assert sorted(p.name for p in setting.output.iterdir()) == before
