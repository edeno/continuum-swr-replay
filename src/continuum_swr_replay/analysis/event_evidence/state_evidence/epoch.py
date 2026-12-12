"""One epoch's held-out spike evidence: its per-window table and validation record.

The composition of the state-evidence method (``state_evidence``) over one
canonical HPC decode, from its saved files and the marks ``load_inputs`` gives:
the windows, the running-only encodings, the per-tetrode terms and their two
likelihood checks, and every encoding's evidence (:func:`epoch_table`).

:func:`run_epoch` is one epoch of ``scripts/event_evidence/run_state_evidence.py``:
it checks that JAX is held to the CPU (:func:`require_cpu`), makes the table,
writes it and its validation record (:func:`output_paths`) and returns the
epoch's manifest record, stamped with the code and the decode files
(:func:`decode_file_stats`) and the run's settings (:func:`run_settings`). The
runner lists the epochs (:func:`canonical_epochs`), reuses an epoch written
before only when nothing changed (:func:`reuse_reason`), runs the rest on dask
and writes the manifest.
"""

import os
import resource
import time as clock
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay.analysis.event_definition import analyzed_time
from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    CV_BLOCK_S,
    ENCODING_LABELS,
    EVENT_MARGIN_BINS,
    HALVES_SEED,
    PRIMARY_ENCODING,
    STATES,
    UNDERFLOW_OCCUPANCY_FLOOR,
    analyzed_regimes,
    build_windows,
    code_version,
    encoding_comparison,
    encoding_inputs,
    event_likelihood,
    held_out_evidence,
    interior_bin_mask,
    keyed_rng,
    load_detector,
    nearest_interior_bins,
    per_tetrode_terms,
    running_only_masks,
    saved_decode_masks,
    spikes_in_bins,
    subnormal_occupancy_bin_mask,
    tetrode_halves,
    time_folds,
    training_spike_bins,
    window_evidence,
    window_folds,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.terms import (
    load_marks_and_training_mask,
    refit_encoding,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    analyzed_epoch_ids,
)
from continuum_swr_replay.decoding.encoding_model import (
    interior_bin_distances_cm,
)
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.decoding.identifiers import (
    parse_epoch_identifier,
)
from continuum_swr_replay.decoding.results import (
    ENCODING_KEY,
    open_results,
)
from continuum_swr_replay.intervals import sample_step
from continuum_swr_replay.parameters import DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC
from continuum_swr_replay.paths import repository_root
from continuum_swr_replay.runs.batch import peak_rss_gib
from continuum_swr_replay.runs.io import json_ready, write_json
from continuum_swr_replay.runs.provenance import provenance_record
from continuum_swr_replay.tables.io import write_table

SEED = 20261004
"""Names every window and partner draw, with the epoch id."""
N_STORED_CHECK_BINS = 2000
LIBRARY_CHECK_BINS = 200
STORED_MAX_REL = 1e-3
"""The decode's float32 GPU log-likelihood against these CPU terms: 3.6e-5 at
most on the prototype's pilot; a mark the decode did not use moves it by far more."""
LIBRARY_MAX_REL = 1e-3
"""The library's likelihood reads the decode's stored summed ground intensity,
computed on its GPU; the terms recompute it on the CPU. On the pilot they
differ by up to 7.9e-5 (canonical encoding; 2e-7 for the CPU-fit running-only
one), so a tighter bound would fail an epoch on float error alone."""
PROBABILITY_SUM_TOLERANCE = 1e-3
PROBABILITY_COLUMNS = [f"{state.replace(' ', '_')}_prob" for state in STATES]
SHARED_COLUMNS = ["n_spikes", "n_tetrodes", "animal_center_bin", "has_loc_partner"]
ENCODINGS = tuple(ENCODING_LABELS)
"""The evidence column prefixes, the primary (time-held-out) encoding first."""


def decode_files(epoch_id: str, decode_dir: Path) -> dict[str, Path]:
    """The canonical decode's three files for an epoch (``decode_paths``)."""
    paths = decode_paths(epoch_id, decode_dir)
    return {
        "data_over_time": paths.data_over_time,
        "detector": paths.detector,
        "results": paths.results,
    }


def stored_log_likelihood(
    path: Path, time_bins: NDArray, interior: NDArray[np.bool_]
) -> NDArray:
    """The decode's stored Non-Local Continuous log-likelihood on some bins.

    Returns
    -------
    ndarray, shape (n_bins, n_interior_bins)
        The prior-excluded clusterless log-likelihood the decode used.
    """
    with open_results(path) as results:
        state = results["state"].values
        idx = np.flatnonzero(state == "Non-Local Continuous")
        if idx.size != interior.size or not (np.diff(idx) == 1).all():
            raise ValueError(f"unexpected state_bins layout in {path}")
        stored = (
            results["log_likelihood"]
            .isel(time=np.asarray(time_bins), state_bins=slice(idx[0], idx[-1] + 1))
            .values
        )
    return np.asarray(stored, dtype=np.float64)[:, interior]


def relative_error(mine: NDArray, reference: NDArray) -> dict:
    """Max absolute and relative (to max(1, |reference|)) difference."""
    diff = np.abs(mine - reference)
    return {
        "max_abs": float(diff.max()),
        "max_rel": float((diff / np.maximum(1.0, np.abs(reference))).max()),
    }


def time_held_out_record(
    windows: pd.DataFrame, cv: pd.DataFrame, in_span: dict[int, NDArray]
) -> dict:
    """How much of each window the time-held-out model that scores it was fit on."""
    s, e = windows.s.to_numpy(), windows.e.to_numpy()
    scoring = 1 - cv.cv_fold.to_numpy()
    touching = np.where(scoring == 0, in_span[0][e + 1] - in_span[0][s],
                        in_span[1][e + 1] - in_span[1][s]) > 0  # fmt: skip
    straddling = cv.cv_insample_share.to_numpy() > 0
    return {
        "block_s": CV_BLOCK_S,
        "windows": len(windows),
        "straddling_windows": int(straddling.sum()),
        "straddling_share": float(straddling.mean()),
        "windows_with_bins_in_the_scoring_models_spikes": int(touching.sum()),
    }


def epoch_table(
    epoch_id: str,
    decode_dir: Path,
    load_inputs: Callable[[str], dict],
    log: Callable[[str], None],
) -> tuple[pd.DataFrame, dict]:
    """One epoch's per-window table and its validation record.

    The windows are labeled by the canonical decode's state probabilities and
    scored by the seeded tetrode partitions in both directions. The record
    holds ``time_held_out`` and ``windows`` at its top level.

    Raises
    ------
    ValueError
        A check failed; the message says which.
    """
    checks: dict[str, Any] = {}
    files = decode_files(epoch_id, decode_dir)
    # a decode made with the configured source's masks, before anything loads
    decode_masks = saved_decode_masks(files["results"])
    saved = pd.read_pickle(files["data_over_time"])
    # every event the decoder labeled, the ones the analyzed-time rule drops
    # too: decoded non-local content stays out of the running-only encodings
    in_event = (
        analyzed_time.with_swr_source(saved, drop_masked_events=False)[
            "non_local_event"
        ].to_numpy()
        > 0
    )
    dot = analyzed_time.with_swr_source(saved)
    del saved
    excluded = analyzed_time.excluded_intervals_of(dot)
    time = dot.index.to_numpy(dtype=float)
    speed = dot["head_speed"].to_numpy(dtype=float)
    linear = dot["linear_position"].to_numpy(dtype=float)
    position = dot[["head_position_x", "head_position_y"]].to_numpy(dtype=float)
    probabilities = dot[PROBABILITY_COLUMNS].to_numpy(dtype=float)
    del dot
    worst = float(np.max(np.abs(probabilities.sum(1) - 1.0)))
    if not np.isfinite(probabilities).all() or worst > PROBABILITY_SUM_TOLERANCE:
        raise ValueError(f"state probabilities are invalid (max |sum - 1| {worst})")
    bin_s = sample_step(time)
    checks["decode"] = {
        "decode_dir": str(decode_dir),
        "decode_masks": decode_masks,
        "n_time": int(time.size),
        "bin_s": bin_s,
        "max_abs_probability_sum_error": worst,
    }

    # windows: a bin with no finite position, or in excluded time, is in no regime
    regime, in_excluded = analyzed_regimes(time, speed, linear, excluded)
    checks["decode"]["excluded_bins"] = int(in_excluded.sum())
    windows = build_windows(probabilities, regime, seed=(SEED, epoch_id))
    log(f"{len(windows)} windows")

    detector = load_detector(epoch_id, decode_dir)
    stored = detector.encoding_model_[ENCODING_KEY]
    environment = stored["environment"]
    interior = interior_bin_mask(environment)
    centers = np.asarray(environment.place_bin_centers_)[interior]
    distance = interior_bin_distances_cm(environment)
    no_spike_rate = float(detector.no_spike_rate)
    # real bins whose stored occupancy is a float32 subnormal or tiny: the CPU
    # rebuild is not the decode there (D1), so no check compares them and no
    # encoding picks them (an exact 0 is not one: both devices agree)
    left_out = subnormal_occupancy_bin_mask(
        stored["occupancy"], environment, floor=UNDERFLOW_OCCUPANCY_FLOOR
    )
    kept = ~left_out
    checks["underflowed_bins"] = {
        "floor": UNDERFLOW_OCCUPANCY_FLOOR,
        "n": int(left_out.sum()),
        "bins": np.flatnonzero(left_out).tolist(),
    }
    if left_out.any():
        log(f"{left_out.sum()} real place bins left out: stored occupancy above 0 "
            f"and below {UNDERFLOW_OCCUPANCY_FLOOR:g}")  # fmt: skip
    checks["decode"].update(
        no_spike_rate=no_spike_rate,
        sampling_frequency=float(detector.sampling_frequency),
        n_place_bins=int(interior.size),
        n_real_place_bins=int(interior.sum()),
    )

    # every bin a window scores, and its animal position
    scored = np.zeros(time.size + 1, dtype=np.int64)
    np.add.at(scored, windows.s.to_numpy(), 1)
    np.add.at(scored, windows.e.to_numpy() + 1, -1)
    in_window = np.cumsum(scored[:-1]) > 0
    animal = np.full(time.size, -1, dtype=np.int64)
    animal[in_window] = nearest_interior_bins(environment, linear[in_window])

    # the decode's marks: same axis, and the stored encoding model refits exactly
    inputs = load_inputs(epoch_id)
    if not np.array_equal(inputs["time"], time):
        raise ValueError("the loader's time axis is not the decode's (a stale decode?)")
    spike_times, marks = inputs["spike_times"], inputs["marks"]
    same = encoding_comparison(
        refit_encoding(
            detector, time, position, spike_times, marks, inputs["is_training"]
        ),
        stored,
    )
    checks["canonical_refit"] = same
    if not same["same_n_encoding_spikes"] or any(
        same[k] != 0.0
        for k in (
            "max_abs_encoding_positions",
            "max_abs_encoding_marks",
            "max_abs_mean_rates",
        )
    ):
        raise ValueError(
            "refitting with the decode's training bins (hpc_decode_masks) does not "
            f"reproduce the stored encoding model, so the marks are not the "
            f"decode's, or it was decoded under other masks: {same}"
        )

    # the running-only encodings, checked against the library's padding
    folds = time_folds(time, CV_BLOCK_S)
    masks, checks["running_only"] = running_only_masks(
        time, speed, position, in_event, folds, is_missing=inputs["is_missing"]
    )
    in_span = {
        f: np.r_[0, np.cumsum(training_spike_bins(time, position, masks[f"runcv{f}"]))]
        for f in (0, 1)
    }
    cv = window_folds(windows, folds)
    checks["time_held_out"] = time_held_out_record(windows, cv, in_span)

    # the spikes of every scored bin, of the stored-likelihood sample and of
    # the library check's block
    stream = keyed_rng((SEED, epoch_id), "checks")
    block_start = int(stream.integers(0, time.size - LIBRARY_CHECK_BINS))
    block = np.arange(block_start, block_start + LIBRARY_CHECK_BINS)
    needed = in_window.copy()
    needed[block] = True
    kept_times, kept_marks = spikes_in_bins(spike_times, marks, time, needed)
    checks["terms"] = {
        "n_tetrodes": len(spike_times),
        "n_spikes_in_epoch": [int(np.asarray(x).size) for x in spike_times],
    }

    # each encoding in turn: its terms, their checks and its evidence; the
    # canonical one first, as the stored likelihood checks the marks
    halves = tetrode_halves(len(spike_times), seed=HALVES_SEED)
    evidence: dict[str, pd.DataFrame] = {}
    checks["library_log_likelihood"] = {}
    for name in ("can", "run", "runcv0", "runcv1"):
        if name == "can":
            encoding = stored
        else:
            encoding = refit_encoding(
                detector, time, position, spike_times, marks, masks[name]
            )
            checks["running_only"][name]["n_encoding_spikes"] = [
                len(x) for x in encoding["encoding_positions"]
            ]
        started = clock.perf_counter()
        terms = per_tetrode_terms(encoding, kept_times, kept_marks, time, centers)
        log(f"{name} terms: {terms.time_bin.size} spikes, "
            f"{clock.perf_counter() - started:.0f} s")  # fmt: skip
        if name == "can":
            checks["terms"]["n_spikes_scored"] = int(terms.time_bin.size)
            # check 1: the summed canonical terms are the decode's stored likelihood
            spiky = np.unique(terms.time_bin[in_window[terms.time_bin]])
            sample = np.sort(
                stream.choice(
                    spiky, min(N_STORED_CHECK_BINS, spiky.size), replace=False
                )
            )
            stored_check = relative_error(
                terms.log_likelihood(sample)[:, kept],
                stored_log_likelihood(files["results"], sample, interior)[:, kept],
            )
            checks["stored_log_likelihood"] = {
                "n_bins": int(sample.size),
                **stored_check,
            }
            if stored_check["max_rel"] > STORED_MAX_REL:
                raise ValueError(
                    "the summed per-tetrode terms do not reproduce results.nc: "
                    f"{stored_check}"
                )
        # check 2: the terms are the library's likelihood under this encoding
        # (the final row of a window's own decode holds no spike, so it is left out)
        library, _, _ = event_likelihood(
            int(block[0]), int(block[-1]), time, linear, spike_times, marks,
            encoding_inputs(encoding)["encargs"],
        )  # fmt: skip
        error = relative_error(
            terms.log_likelihood(block)[:-1][:, kept], library[:-1][:, kept]
        )
        checks["library_log_likelihood"][name] = {
            "n_bins": int(block.size - 1),
            **error,
        }
        if error["max_rel"] > LIBRARY_MAX_REL:
            raise ValueError(
                f"{name} terms differ from the library's likelihood: {error}"
            )
        started = clock.perf_counter()
        evidence[name] = window_evidence(
            terms, windows, animal, distance, halves, both_directions=True,
            left_out_bins=left_out, no_spike_rate=no_spike_rate,
            seed=(SEED, epoch_id),
        )  # fmt: skip
        log(f"{name} evidence: {clock.perf_counter() - started:.0f} s")
        del terms, encoding

    table, checks["windows"] = epoch_rows(
        epoch_id,
        windows,
        cv,
        evidence,
        halves=halves,
        time=time,
        speed=speed,
        centers_cm=np.asarray(environment.place_bin_centers_).ravel()[interior],
        rho=no_spike_rate * bin_s,
    )
    return table, checks


def epoch_rows(
    epoch_id: str,
    windows: pd.DataFrame,
    cv: pd.DataFrame,
    evidence: dict[str, pd.DataFrame],
    *,
    halves: Sequence[tuple[NDArray, NDArray]],
    time: NDArray,
    speed: NDArray,
    centers_cm: NDArray,
    rho: float,
) -> tuple[pd.DataFrame, dict]:
    """The epoch's rows, and what its windows are.

    The primary ``runcv`` evidence takes each window from the fold model
    without its center bin (``held_out_evidence``). Two identities the evidence
    must meet are recorded: every encoding scored the same spikes and partners,
    and a silent window's No-Spike log-ratio is E_C minus the scoring halves'
    silence rate (their mean size over the runs times rho times the bins).
    """
    evidence["runcv"] = held_out_evidence(
        [evidence.pop("runcv0"), evidence.pop("runcv1")], cv.cv_fold.to_numpy()
    )
    shared = evidence[PRIMARY_ENCODING][SHARED_COLUMNS]
    if any(not shared.equals(evidence[name][SHARED_COLUMNS]) for name in ENCODINGS):
        raise ValueError("the encodings scored different spikes or partners")
    columns = [
        evidence[name].drop(columns=SHARED_COLUMNS).add_prefix(f"{name}_")
        for name in ENCODINGS
    ]
    table = pd.concat([windows, cv, shared, *columns], axis=1)
    s, e = windows.s.to_numpy(), windows.e.to_numpy()
    cumulative_speed = np.r_[0.0, np.cumsum(np.where(np.isfinite(speed), speed, 0.0))]
    table.insert(0, "epoch_id", epoch_id)
    table.insert(1, "animal", parse_epoch_identifier(epoch_id).animal)
    table["start_time"], table["end_time"] = time[s], time[e]
    table["mean_speed"] = (cumulative_speed[e + 1] - cumulative_speed[s]) / (e - s + 1)
    table["animal_center_cm"] = centers_cm[table.animal_center_bin.to_numpy()]

    # what the windows are, and the No-Spike identity
    scoring_sizes = [len(second) for _, second in halves]
    scoring_sizes += [len(first) for first, _ in halves]
    silent = table.n_spikes == 0
    identity = table[f"{PRIMARY_ENCODING}_ns_logratio"] - (
        table[f"{PRIMARY_ENCODING}_ns_expected"]
        - np.mean(scoring_sizes) * rho * table.n_bins
    )
    no_spike_bouts = table[(table.kind == "bout") & (table.state == "No-Spike")]
    record = {
        "n": table.groupby(["kind", "state", "regime"]).size().to_dict(),
        "n_found": (
            table[table.kind == "bout"]
            .groupby(["state", "regime"])
            .n_found.first()
            .to_dict()
        ),
        "without_loc_partner": int((~table.has_loc_partner).sum()),
        "no_spike_bouts": len(no_spike_bouts),
        "no_spike_bouts_with_any_spike": int((no_spike_bouts.n_spikes > 0).sum()),
        "silent_ns_logratio_identity_max_abs": (
            float(identity[silent].abs().max()) if silent.any() else None
        ),
    }
    record["n"] = {"|".join(k): v for k, v in record["n"].items()}
    record["n_found"] = {"|".join(k): v for k, v in record["n_found"].items()}
    if f"{PRIMARY_ENCODING}_mapS_left_out_runs" in table:
        # windows whose selecting half would have chosen a left-out bin in some
        # run: scored on the remaining bins, marked here and in the table
        record["left_out_selection"] = {}
        for name in ENCODINGS:
            marked = (
                table[f"{name}_mapS_left_out_runs"]
                + table[f"{name}_mapSr_left_out_runs"]
            ) > 0
            record["left_out_selection"][name] = {
                "windows": int(marked.sum()),
                "bouts": int((marked & (table.kind == "bout")).sum()),
            }
    return table, record


def require_cpu() -> None:
    """Refuse to compute unless JAX is held to the CPU.

    Raises
    ------
    RuntimeError
        ``JAX_PLATFORMS`` is not "cpu" or ``CUDA_VISIBLE_DEVICES`` is not
        empty (the module sets both on import), or JAX's default backend is
        not the CPU.
    """
    if (
        os.environ.get("JAX_PLATFORMS") != "cpu"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise RuntimeError(
            "this runner computes on the CPU only: JAX_PLATFORMS must be 'cpu' and "
            "CUDA_VISIBLE_DEVICES empty"
        )
    import jax

    if jax.default_backend() != "cpu":
        raise RuntimeError(f"JAX's default backend is {jax.default_backend()!r}")


def decode_file_stats(epoch_id: str, decode_dir: Path) -> dict[str, dict]:
    """Each present decode file's path, size and ``mtime_ns``, by file name."""
    stats = {}
    for name, path in decode_files(epoch_id, decode_dir).items():
        if path.exists():
            info = path.stat()
            stats[name] = {
                "path": str(path.resolve()),
                "size": info.st_size,
                "mtime_ns": info.st_mtime_ns,
            }
    return stats


def reuse_reason(
    previous: dict | None,
    *,
    settings: dict,
    code: dict,
    decode_stats: dict,
    windows_written: bool,
) -> str | None:
    """Why an epoch written before must be recomputed, or None to reuse it.

    It is reused only when its record is "ok" with its windows table present,
    and its run settings, code commit and decode files (path, size and
    ``mtime_ns``) all match this run's, with no uncommitted changes in either
    tree (then the commit does not identify the code).

    It is not ``runs.epoch_records.same_run``, which compares the run settings
    and the inputs' SHA-256 and ignores the code: this rule asks for the same
    commit on clean trees, and reads the decode files by path, size and
    ``mtime_ns``, not by their contents.
    """
    if previous is None:
        return "not written before"
    if previous.get("status") != "ok" or not windows_written:
        return "no complete earlier output"
    if previous.get("settings") != settings:
        return "the run settings differ"
    earlier = previous.get("code") or {}
    if earlier.get("commit") != code["commit"]:
        return f"code commit {str(earlier.get('commit'))[:9]} -> {code['commit'][:9]}"
    if code["dirty"] or earlier.get("dirty", True):
        return "uncommitted changes, so the commit does not identify the code"
    if previous.get("decode_files") != decode_stats:
        return "a decode file's path, size or mtime_ns differs"
    return None


def canonical_epochs(decode_dir: Path) -> list[str]:
    """Every analyzed HPC epoch with any canonical decode file in ``decode_dir``.

    The epoch register's analyzed epochs (``analyzed_epoch_ids``), never a
    glob, so a pending epoch's decode there is not read. An epoch missing one of
    its files is still listed, so that the run records why it skips it.
    """
    return [
        epoch_id
        for epoch_id in analyzed_epoch_ids()
        if any(path.exists() for path in decode_files(epoch_id, decode_dir).values())
    ]


def output_paths(epoch_id: str, output_dir: Path) -> dict[str, Path]:
    return {
        "windows": output_dir / "per_epoch" / f"{epoch_id}_windows.parquet",
        "validation": output_dir / "per_epoch" / f"{epoch_id}_validation.json",
    }


def run_settings() -> dict:
    """What every epoch of a run shares; a rerun reuses an epoch only on a match."""
    return {
        "seed": SEED,
        "halves_seed": HALVES_SEED,
        "n_partitions": 10,
        # frozen: recorded in run manifests and compared on resume; do not
        # rename (``swr_source.excluded_intervals`` is now
        # ``analyzed_time.excluded_intervals``).
        "regimes": "immobile head_speed <= 4 cm/s, running > 4 cm/s; none in "
        "excluded time (swr_source.excluded_intervals)",
        "bouts": "P(state) > 0.8, >= 5 bins, <= 1500 per state x regime, "
        "scored on a seeded <= 50-bin sub-window",
        "calibration": "2000 random 10-bin windows per regime",
        "partners": "20 per window from its pool; Local partners >= 20 cm away",
        "left_out_bins": "real place bins whose stored occupancy is above 0 and "
        f"below {UNDERFLOW_OCCUPANCY_FLOOR:g} (float32 subnormals: a CPU rebuild "
        "flushes them): no stored-likelihood or library comparison, and no MAP_S "
        "or remote-bin choice, of any encoding",
        "encodings": {
            "runcv": f"running-only (head_speed > {DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC} "
            f"cm/s) refit on each fold of alternating {CV_BLOCK_S:g} s blocks; a "
            "window is scored by the fold without its center bin",
            "run": "running-only refit on every running bin",
            "can": "the decode's own (hpc_decode_masks' no_ripple training bins)",
            "running_only_leaves_out": f"running bins within {EVENT_MARGIN_BINS} "
            "bins of a decoded non-local event bin (the decoder's own labels, "
            "before the analyzed-time rule), and the decode's missing bins",
        },
    }


def run_epoch(
    epoch_id: str,
    *,
    decode_dir: Path,
    output_dir: Path,
    code: dict | None = None,
    load_inputs: Callable[[str], dict] = load_marks_and_training_mask,
    log: Callable[[str], None] = print,
) -> dict:
    """Compute and write one epoch; return its record (strict JSON types).

    ``status`` is ``"skipped"`` with ``reason`` when a decode file is missing,
    ``"failed"`` with ``error`` and ``traceback`` when any step or check fails
    (its outputs are then removed), else ``"ok"`` with the validation record.
    Every record holds ``code`` (the commit and dirty flag; default this
    work tree's) and ``decode_files`` (``decode_file_stats``, taken before the
    files are read).
    """
    require_cpu()
    if code is None:
        code = code_version(provenance_record(repository_root()))
    stamp = {"code": code, "decode_files": decode_file_stats(epoch_id, decode_dir)}
    paths = output_paths(epoch_id, output_dir)
    missing = [name for name, path in decode_files(epoch_id, decode_dir).items()
               if not path.exists()]  # fmt: skip
    if missing:
        for path in paths.values():
            path.unlink(missing_ok=True)
        return {
            "status": "skipped",
            "reason": f"no {', '.join(missing)} in {decode_dir}",
            **stamp,
        }
    started = clock.perf_counter()
    before = resource.getrusage(resource.RUSAGE_SELF)
    try:
        table, checks = epoch_table(epoch_id, decode_dir, load_inputs, log)
        write_table(table, paths["windows"])
        record = {"status": "ok", "settings": run_settings(), **stamp, **checks}
    except Exception as error:  # recorded; the run goes on
        for path in paths.values():
            path.unlink(missing_ok=True)
        record = {
            "status": "failed",
            "error": repr(error),
            "traceback": traceback.format_exc(),
            **stamp,
        }
    usage = resource.getrusage(resource.RUSAGE_SELF)
    record["wall_clock_s"] = clock.perf_counter() - started
    record["cpu_s"] = (usage.ru_utime - before.ru_utime) + (
        usage.ru_stime - before.ru_stime
    )
    # the worker's peak resident set over its life so far, so an epoch it ran
    # before counts too
    record["peak_rss_gib"] = peak_rss_gib()
    ready: dict = json_ready(record)
    if ready["status"] == "ok":
        write_json(paths["validation"], ready, indent=1, default=str)
    return ready
