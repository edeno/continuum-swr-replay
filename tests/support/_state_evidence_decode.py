"""A synthetic canonical HPC decode for the state-evidence tests.

A real ``NonLocalClusterlessDetector`` is fitted on simulated spikes over a Y
track and saved beside a ``results.nc`` holding the library's own non-local
log-likelihood and a ``data_over_time`` table, under a made-up epoch id. It is
made as an HPC decode under the SWR source is: one inventory event and an
artifact mask leave encoding, and the mask's bins are missing (their stored
log-likelihood 0). The source is a synthetic run folder (``source``). The
marks come from a stand-in for the database loader, so nothing here touches
Spyglass.

Used by the tests of one epoch (``state_evidence.epoch.run_epoch``,
``tests/analysis/event_evidence/state_evidence/test_run_epoch.py``) and of the
runner (``tests/scripts/event_evidence/test_run_state_evidence.py``), which
import its fixtures.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from non_local_detector import NonLocalClusterlessDetector
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.clusterless_kde import (
    predict_clusterless_kde_log_likelihood,
)
from track_linearization import get_linearized_position

from continuum_swr_replay.analysis.event_definition.artifact_masks import (
    artifact_intervals,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence import STATES
from continuum_swr_replay.analysis.event_evidence.state_evidence import (
    epoch as state_evidence_epoch,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.epoch import (
    run_epoch,
)
from continuum_swr_replay.decoding.encoding_model import CLUSTERLESS_LIKELIHOOD_KEYS
from continuum_swr_replay.decoding.results import ENCODING_KEY
from continuum_swr_replay.intervals import interval_mask
from tests.support._memoryless_clusterless_epoch import _y_track
from tests.support._swr_inventory_fixtures import (
    ARTIFACT_RUN_ID,
    RUN_ID,
    artifact_cores,
    stamp_event_rules,
    use_swr_source,
    write_artifact_run,
    write_swr_inventory,
)

EPOCH = "aa20200101_02_r1_HPC"
FS = 500.0
EDGE_ORDER = [(0, 3), (3, 1), (3, 2)]
N_TIME = 6000
TIME = 1000.0 + np.arange(N_TIME) / FS
RIPPLE = (1000, 1100)
"""Bins (first, last + 1) of the Kay inventory's one event."""
ARTIFACT_CORES = [("spk", TIME[3000], TIME[3000]), ("spk", TIME[5000], TIME[5000])]
"""Spike-only lines at 6 s (while the animal runs) and at 10 s: the mask pads
each by 0.1 s (about bins 2950-3050 and 4950-5050, [9.9, 10.1] s into the
epoch) and excluded time by 0.3 s more."""


SAVED_DECODE_MASKS = {
    "swr_inventory_run_id": RUN_ID,
    "artifact_run_id": ARTIFACT_RUN_ID,
    "training_type": "no_ripple",
}
"""The run ids of the source the simulated decode was made under (``source``)."""


def simulated_is_missing() -> np.ndarray:
    """The decode's missing bins: the mask, as ``hpc_decode_masks`` builds it."""
    return interval_mask(
        TIME, artifact_intervals(artifact_cores(ARTIFACT_CORES), (0.0, 1e6))
    )


@pytest.fixture(autouse=True)
def source(tmp_path, monkeypatch):
    """The SWR source the simulated decode was made under."""
    inventory = write_swr_inventory(
        tmp_path,
        {EPOCH: [(TIME[RIPPLE[0]], TIME[RIPPLE[1] - 1])]},
        artifact_run_id=ARTIFACT_RUN_ID,
    )
    artifacts = write_artifact_run(tmp_path, {EPOCH: ARTIFACT_CORES})
    use_swr_source(monkeypatch, inventory, artifacts)


def simulate_decode(directory: Path) -> dict:
    """Write a decode's three files for EPOCH; return what the loader would give."""
    rng = np.random.default_rng(0)
    n_time = N_TIME
    time = TIME
    # the animal shuttles along the bottom of the Y and pauses at both ends
    phase = np.clip(1.6 * np.sin(2 * np.pi * np.arange(n_time) / FS / 3.0), -1, 1)
    position = np.c_[20.0 + 18.0 * phase, np.zeros(n_time)]
    speed = np.abs(np.gradient(position[:, 0], 1 / FS))
    graph = _y_track()
    linear = get_linearized_position(
        position, graph, edge_order=EDGE_ORDER, edge_spacing=8.0
    ).linear_position.to_numpy()

    spike_times, marks = [], []
    for k, center in enumerate([5.0, 15.0, 33.0, 43.0]):
        rate = 60.0 * np.exp(-0.5 * ((linear - center) / 5.0) ** 2) + 1.0
        sample = np.repeat(np.arange(n_time), rng.poisson(rate / FS))
        spike_times.append(np.sort(time[sample] + rng.uniform(0, 1 / FS, sample.size)))
        marks.append(rng.normal(100.0 + 30.0 * k, 10.0, (sample.size, 2)))
    is_missing = simulated_is_missing()
    is_training = np.ones(n_time, dtype=bool)
    is_training[RIPPLE[0] : RIPPLE[1]] = False  # the inventory's event
    is_training &= ~is_missing

    detector = NonLocalClusterlessDetector(
        environments=Environment(
            place_bin_size=4.0,
            track_graph=graph,
            edge_order=EDGE_ORDER,
            edge_spacing=8.0,
        ),
        clusterless_algorithm="clusterless_kde",
        clusterless_algorithm_params={
            "position_std": 3.5,
            "waveform_std": 24.0,
            "block_size": 100,
            "disable_progress_bar": True,
        },
    )
    detector.initialize_environments(position)
    detector.fit_encoding_model(
        time, position, spike_times, marks, is_training=is_training
    )
    joblib.dump(detector, directory / f"{EPOCH}_detector.pkl")

    encoding = detector.encoding_model_[ENCODING_KEY]
    environment = encoding["environment"]
    interior = np.asarray(environment.is_track_interior_).ravel()
    non_local = np.asarray(
        predict_clusterless_kde_log_likelihood(
            time, time, position, spike_times, marks,
            **{key: encoding[key] for key in CLUSTERLESS_LIKELIHOOD_KEYS},
            is_local=False, disable_progress_bar=True,
        )
    )  # fmt: skip
    n_bins = interior.size
    state = (
        ["Local"] * n_bins
        + ["No-Spike"]
        + ["Non-Local Continuous"] * n_bins
        + ["Non-Local Fragmented"] * n_bins
    )
    log_likelihood = np.zeros((n_time, len(state)), dtype=np.float32)
    log_likelihood[:, n_bins + 1 : 2 * n_bins + 1][:, interior] = non_local
    log_likelihood[is_missing] = 0.0  # as the library's predict leaves them
    centers = np.arange(n_bins, dtype=float)
    # each state bin's place (NaN for No-Spike's one), as the decoders save it
    bin_position = np.concatenate([centers, [np.nan], centers, centers])
    xr.Dataset(
        {"log_likelihood": (("time", "state_bins"), log_likelihood)},
        coords={
            "time": time,
            "state": ("state_bins", state),
            "position": ("state_bins", bin_position),
        },
        # the masks' record an HPC decode stamps (hpc_decode_masks)
        attrs={"decode_masks": json.dumps(SAVED_DECODE_MASKS, sort_keys=True)},
    ).to_netcdf(directory / f"{EPOCH}_results.nc", engine="h5netcdf")

    raw = np.clip(rng.normal(0.0, 1.0, (n_time, len(STATES))), 0, None) ** 3 + 1e-3
    raw = np.apply_along_axis(np.convolve, 0, raw, np.ones(9) / 9, mode="same")
    probabilities = raw / raw.sum(1, keepdims=True)
    dot = pd.DataFrame(
        {
            "animal": "aa",
            "day": 20200101,
            "epoch": "02_r1",
            "MUA_event": 0,
            "head_position_x": position[:, 0],
            "head_position_y": position[:, 1],
            "head_speed": speed,
            "linear_position": linear,
            "non_local_event": 0,
            **{
                column: probabilities[:, j]
                for j, column in enumerate(state_evidence_epoch.PROBABILITY_COLUMNS)
            },
        },
        index=pd.Index(time, name="time"),
    )
    stamp_event_rules(dot).to_pickle(directory / f"{EPOCH}_80_data_over_time.pkl")
    return {
        "time": time,
        "spike_times": spike_times,
        "marks": marks,
        "is_training": is_training,
        "is_missing": is_missing,
    }


@pytest.fixture(autouse=True)
def short_blocks(monkeypatch):
    """2 s time-held-out blocks: the simulated epoch is 12 s long."""
    monkeypatch.setattr(state_evidence_epoch, "CV_BLOCK_S", 2.0)


@pytest.fixture(scope="module")
def simulated(tmp_path_factory) -> tuple[Path, dict]:
    directory = tmp_path_factory.mktemp("decode")
    return directory, simulate_decode(directory)


def decode_copy(simulated: tuple[Path, dict], tmp_path: Path) -> Path:
    """This test's own copy of the simulated decode."""
    source, _ = simulated
    target = tmp_path / "decode"
    shutil.copytree(source, target)
    return target


def run(decode_dir: Path, output_dir: Path, inputs: dict) -> dict:
    return run_epoch(
        EPOCH,
        decode_dir=decode_dir,
        output_dir=output_dir,
        load_inputs=lambda _epoch_id: inputs,
        log=lambda _message: None,
    )
