"""A memoryless detection run's settings, and what is known of its reproducibility.

``run_settings`` is what every epoch of one run of
``scripts/detection/run_memoryless_detection.py`` shares, recorded in the run's
``manifest.json`` (``settings``); a rerun under the same run id must match it.
``KNOWN_LIMITS`` is the measured reproducibility it records there
(``settings.known_limits``). The runner writes the manifest and records each
epoch.
"""

from dataclasses import asdict
from importlib.metadata import version

from continuum_swr_replay.analysis.detection.memoryless_sequence.config import (
    MemorylessSequenceConfig,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.encoding import (
    PAPER,
    encoding_settings,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.shuffle import (
    SIGNIFICANCE_LEVEL,
)
from continuum_swr_replay.analysis.event_definition.swr_source import swr_source_name
from continuum_swr_replay.paths import repository_root
from continuum_swr_replay.runs.device import xla_flags
from continuum_swr_replay.runs.provenance import provenance_record

__all__ = ["KNOWN_LIMITS", "run_settings"]

KNOWN_LIMITS = {
    "bit_reproducible": {
        "value": True,
        "measured": "R12 Triton spike, 2026-10-11, on breeze, one epoch per GPU, "
        "seed 20260922, canonical R11 decodes. The flags were "
        "XLA_FLAGS=--xla_gpu_enable_triton_gemm=false exported and "
        "--xla_gpu_deterministic_ops=true appended by the runner; the runner now "
        "sets both itself. (1) chimi20200224_08_r4_HPC, which failed with "
        "deterministic ops alone (4:34 to the error), runs with Triton GEMM off: "
        "233 candidates, 11 replay, 7 passing the shuffle (the 2026-10-05 run, "
        "with neither flag, had 232, 11 and 7). Two such runs are bit-for-bit "
        "equal; only run_id differs. This is the only epoch run twice with "
        "Triton GEMM off. (2) On one passing epoch, chimi20200225_02_r1_HPC, the "
        "output with Triton GEMM off differs from the R12 smoke test's "
        "(deterministic, Triton GEMM on): the counts are the same (237 "
        "candidates, 4 replay, 3 passing the shuffle); 38 spread and 73 jump "
        "gates flip out of about 291,000 windows that have a spread (295,369 "
        "windows in all); one event's bounds move by a window; decisions "
        "spread_cm differs in all 291,301 windows with a finite spread, max "
        "relative 3.5e-3; jump_cm differs in 2,769 windows (max relative 1.0); "
        "the null spread differs by at most 1.7e-4 relative and null_jump_cm in "
        "7 values (max relative 1.8e-2); wall time is 4:56 against 4:20. (3) On "
        "the same epoch, the output with Triton GEMM off is much closer to the "
        "2026-10-10 run with neither flag than the R12 smoke test's output is. "
        "Against the 2026-10-10 run there are 0 gate flips, the spread differs by "
        "at most 4.2e-4 relative, and the event bounds are the same. The 38 "
        "spread and 73 jump flips against the R12 smoke test's output are the "
        "same windows as the 111 flips the 2026-10-10 run showed against it",
        "history": "R12 smoke test, 2026-10-10, with XLA_FLAGS="
        "--xla_gpu_deterministic_ops=true only (the Triton GEMM flag not set, "
        "Triton GEMM on). "
        "chimi20200225_02_r1_HPC, seed 20260922, decodes read from the R11 "
        "staging folder, on breeze: two runs are bit-for-bit equal (every column "
        "of the events, shuffle draws, observed and candidates outputs; only "
        "run_id differs), 4:20 wall clock each against 5:10 without the flag. A "
        "run without the flag differs from them: 111 of 295,369 windows flip a "
        "gate, spread differs by up to 0.35 % relative, one event's bounds move "
        "by a window; the counts are equal (237 candidates, 4 replay, 3 passing "
        "the shuffle). Task 17a, 2026-10-09, with neither flag: two runs were not "
        "bit-for-bit equal. chimi20200225_02_r1, two runs at identical settings, "
        "one thread on one GPU: 19,199 windows differ, max relative difference "
        "1.2e-4, one window's gate flips (no event-level comparison reported). "
        "j1620210706_02_r1, the runner before and after its thread fix: 6,326 of "
        "631,632 windows differ (max relative 1.3e-5), one window's gate flips, "
        "every event-level output equal",
        "runs_before_this_change": "R12 (run c55cf318d199-seed20260922) "
        "ran with --xla_gpu_deterministic_ops=true and Triton GEMM on, and lost "
        "3 of 242 epochs: chimi20200224_08_r4_HPC, "
        "chimi20200227_04_r2_HPC and chimi20200228_02_r1_HPC. Each failed in the "
        "shuffle with JaxRuntimeError('CANCELLED: Too small divisible part of the "
        "contracting dimension.'), at non_local_detector/likelihoods/"
        "clusterless_kde.py:89 (spike_waveform_feature_distance.T @ "
        "position_distance). All three ran without error on 2026-10-05, with "
        "neither flag. Of these three, only chimi20200224_08_r4_HPC has been run "
        "with Triton GEMM "
        "off so far (it runs); chimi20200227_04_r2_HPC and "
        "chimi20200228_02_r1_HPC have not been run yet, and the full rerun will "
        "run them. Why Triton GEMM is off (the working explanation; not "
        "confirmed): deterministic ops turn off XLA's autotuning, and the default "
        "Triton GEMM setup then fails on some shapes; the spike tested the fix, "
        "not the mechanism. Runs before this change used Triton GEMM. On "
        "chimi20200225_02_r1_HPC, the one epoch compared, the R12 smoke test's "
        "output differs from a run made under the new flags (see measured); R12's "
        "own outputs and other epochs have not been compared",
    }
}
"""What is known of a run's reproducibility, recorded in every manifest's
settings: two runs are bit-for-bit equal with ``runs.device.DETERMINISTIC_XLA_FLAG`` and
``TRITON_GEMM_OFF_XLA_FLAG``, which the runner sets (``runs.device.xla_flags``), and
were not without them. ``history`` keeps the earlier measurements, each with the
flags it used; ``runs_before_this_change`` says that R12 used Triton GEMM and lost
3 epochs to an XLA error. See the design note
(``docs/design/replay_detection_comparison/02-memoryless-sequence.md``,
"Run-to-run reproducibility")."""


def run_settings(
    run_seed: int,
    shuffle: bool,
    n_shuffles: int,
    config: MemorylessSequenceConfig,
    git_commit: str,
    encoding: str = PAPER,
) -> dict:
    """What every epoch of one run must share; a resume must match it.

    ``environment`` is the decoders' provenance record (``provenance_record``)
    without ``dirty``, which the run id and ``git_commit`` already carry: it
    holds ``uv.lock``'s sha256, the commit ``ripple_detection`` was installed
    from and the CUDA plugin's version. ``swr_source`` names the SWR source
    the labels come from (``swr_source_name()``), so a new inventory or
    artifact run is a new run. ``xla_flags`` are the ``XLA_FLAGS`` every
    process that runs JAX gets (:func:`xla_flags`), so a rerun under other
    flags is refused. ``known_limits`` states what is known of a run's
    reproducibility: with those flags (deterministic ops on, Triton GEMM off) two
    runs at identical settings are bit-for-bit equal (:data:`KNOWN_LIMITS`;
    design note, "Run-to-run reproducibility"). ``encoding`` is the
    encoding rule (``memoryless_sequence.encoding.encoding_settings``): the
    paper's running-only refit, or the decoder's model.
    """
    return {
        "git_commit": git_commit,
        "swr_source": swr_source_name(),
        "libraries": {
            name: version(name) for name in ("non_local_detector", "numpy", "pandas")
        },
        "environment": {
            name: value
            for name, value in provenance_record(repository_root()).items()
            if name != "dirty"
        },
        "config": asdict(config),
        "encoding": encoding_settings(encoding),
        "xla_flags": xla_flags(),
        "known_limits": KNOWN_LIMITS,
        "shuffle": {
            "run": shuffle,
            "definition": "encoding-pair: within each electrode, encoding "
            "positions permuted against their waveform marks",
            "n_shuffles": n_shuffles if shuffle else 0,
            "run_seed": run_seed,
            "seeded_by": "run seed, epoch_id, candidate's first window, draw, electrode",
            "tested": "every candidate meeting the replay criteria, as the reference",
            "statistics": "mean posterior spread and mean forward jump over every "
            "window; the jump of a pair no spike entered or left set aside, which "
            "is the reference's jumps(jumps==0)=nan on a continuous center; NaN "
            "skipped",
            "p_value": "(1 + count(null < observed)) / (n_shuffles + 1), as the reference",
            "passes": f"both p-values at or below {SIGNIFICANCE_LEVEL}, as the reference",
        },
    }
