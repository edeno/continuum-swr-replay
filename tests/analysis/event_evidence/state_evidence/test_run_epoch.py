"""One epoch of the state-evidence runner (``state_evidence.epoch.run_epoch``), on a
synthetic decode (``tests/support/_state_evidence_decode.py``): the checks that
fail or skip an epoch, the bins left out for a subnormal occupancy, the epochs
listed (``canonical_epochs``), when an epoch is reused (``reuse_reason``), and the
loader of the marks and the decode's masks."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import joblib
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from non_local_detector.likelihoods.clusterless_kde import (
    predict_clusterless_kde_log_likelihood,
)

from continuum_swr_replay.analysis.event_definition import analyzed_time
from continuum_swr_replay.analysis.event_definition.immobility import (
    EventDefinitionError,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    UNDERFLOW_OCCUPANCY_FLOOR,
    interior_bin_mask,
    nearest_interior_bins,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    epoch as state_evidence_epoch,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.epoch import (
    canonical_epochs,
    output_paths,
    reuse_reason,
    run_epoch,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.terms import (
    load_marks_and_training_mask,
)
from continuum_swr_replay.decoding.encoding_model import CLUSTERLESS_LIKELIHOOD_KEYS
from continuum_swr_replay.decoding.results import ENCODING_KEY
from continuum_swr_replay.tables.io import read_table
from tests.support import _state_evidence_decode
from tests.support._state_evidence_decode import (
    EPOCH,
    TIME,
    decode_copy,
    run,
)

# the decode's fixtures, autouse ones included
source = _state_evidence_decode.source
short_blocks = _state_evidence_decode.short_blocks
simulated = _state_evidence_decode.simulated

ZONE_SIZE = 3


def give_exact_zero_occupancy(
    decode_dir: Path, inputs: dict, real_bin: int, stored_offset: float = 0.0
) -> None:
    """Make one real bin one the decode saw with an occupancy of exactly 0.

    A bin the animal never reached and the KDE put no weight on. The decode (GPU
    or CPU) reads ``occupancy > 0`` as False there and takes the library's floor,
    so its stored likelihood and ground intensity are what a CPU rebuild gives
    (D1: they agree to 2e-14 per spike). The detector and ``results.nc`` are
    rewritten that way; ``stored_offset`` then moves the stored likelihood off it.
    """
    from non_local_detector.likelihoods.common import EPS

    path = decode_dir / f"{EPOCH}_detector.pkl"
    detector = joblib.load(path)
    encoding = detector.encoding_model_[ENCODING_KEY]
    occupancy = np.array(encoding["occupancy"], dtype=np.float32)
    occupancy[real_bin] = 0.0
    encoding["occupancy"] = occupancy
    ground = np.array(encoding["summed_ground_process_intensity"])
    ground[real_bin] = np.clip(
        np.asarray(encoding["mean_rates"]) * EPS, EPS, None
    ).sum()
    encoding["summed_ground_process_intensity"] = ground
    joblib.dump(detector, path)

    dot = pd.read_pickle(decode_dir / f"{EPOCH}_80_data_over_time.pkl")
    non_local = np.asarray(
        predict_clusterless_kde_log_likelihood(
            inputs["time"], inputs["time"],
            dot[["head_position_x", "head_position_y"]].to_numpy(),
            inputs["spike_times"], inputs["marks"],
            **{key: encoding[key] for key in CLUSTERLESS_LIKELIHOOD_KEYS},
            is_local=False, disable_progress_bar=True,
        )
    )  # fmt: skip
    results_path = decode_dir / f"{EPOCH}_results.nc"
    with xr.open_dataset(results_path, engine="h5netcdf") as results:
        results = results.load()
    first = int(np.flatnonzero(results["state"].values == "Non-Local Continuous")[0])
    interior = interior_bin_mask(encoding["environment"])
    column = first + int(np.flatnonzero(interior)[real_bin])
    values = results["log_likelihood"].values.copy()
    values[:, column] = non_local[:, real_bin] + stored_offset
    values[inputs["is_missing"], column] = 0.0
    results["log_likelihood"] = (("time", "state_bins"), values)
    results.to_netcdf(results_path, engine="h5netcdf")


def underflowing_copy(
    simulated, tmp_path: Path, *, zero_offset: float = 0.0
) -> tuple[Path, np.ndarray, int]:
    """A copy of the decode with an unreached arm tip: three subnormal bins, one zero.

    As in chimi20200221_08_r4 (D1): the animal never reached the third arm's tip.
    The stored occupancy of its three bins before the last is a float32 subnormal.
    ``results.nc`` stays as the library wrote it, with ordinary numbers there (the
    GPU decode kept the subnormals and so was close to exact arithmetic), while a
    CPU rebuild flushes the subnormal to zero and gets the library's floor. The
    last bin has an occupancy of exactly 0 and a stored likelihood that agrees
    with the CPU rebuild (``give_exact_zero_occupancy``); it comes after the
    others, so that in the CPU rebuild, where all four are alike, the first of
    the three is the one an unrestricted choice takes.

    Returns the decode folder, the subnormal real bins (indices into the real
    place bins) and the exact-zero real bin.
    """
    assert not bool(jnp.asarray(np.float32(1e-42)) > 0), (
        "this test needs a CPU that flushes float32 subnormals to zero, as XLA's "
        "does (D1); the premise of the rule is gone"
    )
    decode_dir = decode_copy(simulated, tmp_path)
    detector = joblib.load(decode_dir / f"{EPOCH}_detector.pkl")
    encoding = detector.encoding_model_[ENCODING_KEY]
    environment = encoding["environment"]
    environment._is_fitted = True
    n_real = int(interior_bin_mask(environment).sum())
    zero_bin = n_real - 1
    zone = np.arange(zero_bin - ZONE_SIZE, zero_bin)
    # the animal shuttles on the first two arms: the third arm's tip is never visited
    animal = nearest_interior_bins(
        environment, pd.read_pickle(decode_dir / f"{EPOCH}_80_data_over_time.pkl")
        .linear_position.to_numpy(),
    )  # fmt: skip
    assert not np.isin(np.r_[zone, zero_bin], animal).any()
    occupancy = np.array(encoding["occupancy"], dtype=np.float32)
    occupancy[zone] = np.float32(1e-42)
    assert (occupancy[zone] < np.finfo(np.float32).tiny).all()
    encoding["occupancy"] = occupancy
    joblib.dump(detector, decode_dir / f"{EPOCH}_detector.pkl")
    give_exact_zero_occupancy(decode_dir, simulated[1], zero_bin, zero_offset)
    return decode_dir, zone, zero_bin


def test_bins_with_a_subnormal_occupancy_are_left_out_of_the_checks_and_the_evidence(
    simulated, tmp_path
):
    decode_dir, zone, zero_bin = underflowing_copy(simulated, tmp_path)

    record = run(decode_dir, tmp_path / "out", simulated[1])

    assert record["status"] == "ok", record.get("traceback")
    # recorded: the floor, the count and the bins; the exact-zero bin is not one
    assert record["underflowed_bins"] == {
        "floor": UNDERFLOW_OCCUPANCY_FLOOR, "n": ZONE_SIZE, "bins": zone.tolist(),
    }  # fmt: skip
    # the stored-likelihood check and the library check pass on the other bins,
    # the exact-zero bin among them
    assert record["stored_log_likelihood"]["max_rel"] < 1e-5
    for name in ("can", "run", "runcv0", "runcv1"):
        assert record["library_log_likelihood"][name]["max_rel"] < 1e-5
    # no encoding chose a left-out bin as the selecting half's best bin
    table = read_table(output_paths(EPOCH, tmp_path / "out")["windows"])
    for prefix in ("can", "run", "runcv"):
        for column in ("run0_mapS", "run0_mapSr"):
            assert not table[f"{prefix}_{column}"].isin(zone).any(), (prefix, column)
    # the exact-zero bin stays a candidate: a silent window still chooses it
    assert (table.can_run0_mapS == zero_bin).any()
    # and the windows that would have chosen a left-out bin are marked and counted,
    # not dropped
    marked = table.can_mapS_left_out_runs + table.can_mapSr_left_out_runs
    assert (marked > 0).any()
    counted = record["windows"]["left_out_selection"]
    assert counted["can"]["windows"] == int((marked > 0).sum())
    assert counted["can"]["bouts"] == int(((marked > 0) & (table.kind == "bout")).sum())
    assert set(counted) == {"runcv", "run", "can"}
    # every window is still scored
    assert len(table) == sum(record["windows"]["n"].values())


def test_the_stored_likelihood_check_fails_as_before_when_the_bins_are_not_left_out(
    simulated, tmp_path, monkeypatch
):
    decode_dir, _, _ = underflowing_copy(simulated, tmp_path)
    monkeypatch.setattr(state_evidence_epoch, "UNDERFLOW_OCCUPANCY_FLOOR", 0.0)

    record = run(decode_dir, tmp_path / "out", simulated[1])

    assert record["status"] == "failed"
    assert "do not reproduce results.nc" in record["error"]


def test_a_bin_with_an_exact_zero_occupancy_is_still_checked_against_the_stored_one(
    simulated, tmp_path
):
    """Both devices agree at an exact zero, so a disagreement there is a real one."""
    decode_dir, _, _ = underflowing_copy(simulated, tmp_path, zero_offset=50.0)

    record = run(decode_dir, tmp_path / "out", simulated[1])

    assert record["status"] == "failed"
    assert "do not reproduce results.nc" in record["error"]


def test_a_running_nonlocal_label_is_refused_before_anything_is_fit(
    simulated, tmp_path
):
    """The review's probe, a running non-local event at 10.2-10.3 s, breaks the
    decoder's own definition (every sampled speed below 4 cm/s; every bin above
    the probability threshold). No decode makes one, so the read refuses the
    frame as stale (analyzed_time.with_swr_source) and nothing is fit on it."""
    decode_dir = decode_copy(simulated, tmp_path)
    path = decode_dir / f"{EPOCH}_80_data_over_time.pkl"
    dot = pd.read_pickle(path)
    offset = TIME - TIME[0]
    event = (offset >= 10.2) & (offset <= 10.3)
    assert (dot.head_speed.to_numpy()[event] >= 4.0).all()  # running
    dot.iloc[np.flatnonzero(event), dot.columns.get_loc("non_local_event")] = 1
    dot.to_pickle(path)
    with pytest.raises(EventDefinitionError):
        analyzed_time.read_dot_with_swr_source(path)

    record = run(decode_dir, tmp_path / "out", simulated[1])

    assert record["status"] == "failed"
    assert "non_local_event labels violate" in record["error"]


def test_a_decode_without_the_sources_masks_fails_before_the_marks_load(
    simulated, tmp_path
):
    """A decode made before R11 (no decode_masks) is refused before load_data:
    the message says to rerun on the R11 decodes."""
    decode_dir = decode_copy(simulated, tmp_path)
    path = decode_dir / f"{EPOCH}_results.nc"
    with xr.open_dataset(path, engine="h5netcdf") as results:
        unstamped = results.load()
    unstamped.attrs = {}
    unstamped.to_netcdf(path, engine="h5netcdf")

    def load_inputs(_epoch_id):
        raise AssertionError("the marks were loaded")

    record = run_epoch(
        EPOCH,
        decode_dir=decode_dir,
        output_dir=tmp_path / "out",
        load_inputs=load_inputs,
        log=lambda _message: None,
    )

    assert record["status"] == "failed"
    assert "no decode_masks" in record["error"] and "R11" in record["error"]
    assert "--overwrite" in record["error"]  # ... does not help


def test_a_decode_missing_a_file_is_skipped_with_its_reason(simulated, tmp_path):
    decode_dir = decode_copy(simulated, tmp_path)
    (decode_dir / f"{EPOCH}_results.nc").unlink()

    record = run(decode_dir, tmp_path / "out", simulated[1])

    assert record["status"] == "skipped"
    assert record["reason"] == f"no results in {decode_dir}"
    # the files it found, and the code that looked
    assert set(record["decode_files"]) == {"data_over_time", "detector"}
    assert set(record["code"]) == {"commit", "dirty"}


def test_marks_that_are_not_the_decodes_fail_the_epoch(simulated, tmp_path):
    decode_dir = decode_copy(simulated, tmp_path)
    inputs = dict(simulated[1])
    inputs["spike_times"] = [st[1:] for st in inputs["spike_times"]]
    inputs["marks"] = [mk[1:] for mk in inputs["marks"]]

    record = run(decode_dir, tmp_path / "out", inputs)

    assert record["status"] == "failed"
    assert "does not reproduce the stored encoding model" in record["error"]
    paths = output_paths(EPOCH, tmp_path / "out")
    assert not paths["windows"].exists() and not paths["validation"].exists()


def test_the_loader_builds_the_decodes_masks_from_the_swr_source(
    simulated, monkeypatch
):
    """As the decoder built them (hpc_decode_masks): the inventory's event and
    the artifact mask leave encoding, the mask is missing, and the stored
    ripples are not read."""
    import continuum_swr_replay.data_loaders as data_loaders

    inputs = simulated[1]
    stored_ripple = pd.DataFrame({"start_time": [TIME[4000]], "end_time": [TIME[4050]]})

    def load_data(nwb_file_name, epoch_name, include=None):
        assert (nwb_file_name, epoch_name) == ("aa20200101_.nwb", "02_r1")
        return {
            "position_info": pd.DataFrame(index=pd.Index(TIME, name="time")),
            "spike_times": {"HPC": inputs["spike_times"]},
            "spike_waveform_features": {"HPC": inputs["marks"]},
            "ripple_times": stored_ripple,
        }

    # Set in the package's namespace directly: ``monkeypatch.setattr`` reads the
    # old value first, and the lazy ``data_loaders.load_data`` would import
    # ``bandit_task`` for nothing.
    monkeypatch.setitem(vars(data_loaders), "load_data", load_data)

    loaded = load_marks_and_training_mask(EPOCH)

    np.testing.assert_array_equal(loaded["time"], TIME)
    np.testing.assert_array_equal(loaded["is_training"], inputs["is_training"])
    np.testing.assert_array_equal(loaded["is_missing"], inputs["is_missing"])
    assert loaded["is_missing"].any() and loaded["is_training"][4000:4051].all()


def test_every_analyzed_hpc_decode_is_listed_even_an_incomplete_one(
    tmp_path, monkeypatch
):
    """Only epochs the register analyzes: a pending epoch's decode in the folder
    is not one."""
    from continuum_swr_replay.data_loaders import epoch_register

    register = tmp_path / "epoch_register.csv"
    pd.DataFrame(
        [
            ["aa20200101_.nwb", "02_r1", "analyzed", "", "", "False"],
            ["bb20200101_.nwb", "04_r2", "analyzed", "", "", "False"],
            [
                "bb20200101_.nwb",
                "06_r3",
                "pending",
                "PENDING_POPULATE",
                "no PIM",
                "False",
            ],
        ],
        columns=list(epoch_register.COLUMNS),
    ).to_csv(register, index=False)
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", register)
    decodes = tmp_path / "decodes"
    decodes.mkdir()
    for name in [
        "aa20200101_02_r1_HPC_detector.pkl",
        "aa20200101_02_r1_HPC_results.nc",
        "aa20200101_02_r1_HPC_80_data_over_time.pkl",
        "bb20200101_04_r2_HPC_detector.pkl",  # no results or data_over_time
        "bb20200101_06_r3_HPC_detector.pkl",  # pending
        "aa20200101_02_r1_HPC_contfrag_detector.pkl",  # another decoder's
        "aa20200101_02_r1_mPFC_detector.pkl",
    ]:
        (decodes / name).touch()

    assert canonical_epochs(decodes) == [
        "aa20200101_02_r1_HPC",
        "bb20200101_04_r2_HPC",
    ]


def test_reuse_reason_names_what_changed():
    settings, code = {"seed": 1}, {"commit": "a" * 40, "dirty": False}
    stats = {"detector": {"path": "/decode/x.pkl", "size": 10, "mtime_ns": 20}}
    previous = {
        "status": "ok",
        "settings": settings,
        "code": code,
        "decode_files": stats,
    }

    def reason(earlier=previous, **change):
        current = {"settings": settings, "code": code, "decode_stats": stats,
                   "windows_written": True} | change  # fmt: skip
        return reuse_reason(earlier, **current)

    assert reason() is None
    assert reason(None) == "not written before"
    assert reason({**previous, "status": "failed"}) == "no complete earlier output"
    assert reason(windows_written=False) == "no complete earlier output"
    assert reason(settings={"seed": 2}) == "the run settings differ"
    assert reason(code={"commit": "b" * 40, "dirty": False}) == (
        "code commit aaaaaaaaa -> bbbbbbbbb"
    )
    assert reason(code={**code, "dirty": True}).startswith("uncommitted changes")
    assert reason({**previous, "code": {**code, "dirty": True}}).startswith(
        "uncommitted changes"
    )
    for field, value in [("size", 11), ("mtime_ns", 21), ("path", "/elsewhere/x.pkl")]:
        changed = {"detector": {**stats["detector"], field: value}}
        assert reason(decode_stats=changed) == (
            "a decode file's path, size or mtime_ns differs"
        )
