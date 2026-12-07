"""The memoryless runner's run settings (``memoryless_sequence.run_settings``): what
a run records of its environment, its XLA flags and its known reproducibility."""

import pytest

from continuum_swr_replay.analysis.detection.memoryless_sequence import (
    MemorylessSequenceConfig,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.run_settings import (
    run_settings,
)
from tests.support._xla_flags import (
    DETERMINISTIC,
    TRITON_OFF,
    XLA_FLAGS_CASES,
    set_xla_flags,
)

N_SHUFFLES = 19
"""The fewest draws at which p <= 0.05 is possible."""
CONFIG = MemorylessSequenceConfig()


def test_settings_record_that_runs_are_bit_reproducible():
    """What a run states about itself: with deterministic XLA and Triton GEMM
    off two runs are bit-for-bit equal (R12 Triton spike). The earlier
    measurements are kept as history, each with the flags it used."""
    settings = run_settings(7, True, N_SHUFFLES, CONFIG, "test")

    known = settings["known_limits"]["bit_reproducible"]
    assert known["value"] is True
    measured = known["measured"]
    # the spike's flags, in the order they were set
    assert measured.index(TRITON_OFF) < measured.index(DETERMINISTIC)
    assert "appended by the runner" in measured
    # the epoch R12 lost runs, twice, with equal outputs
    assert "chimi20200224_08_r4_HPC" in measured
    assert "233 candidates, 11 replay, 7 passing" in measured
    assert "bit-for-bit equal" in measured
    assert "only epoch run twice with Triton GEMM off" in measured
    # a passing epoch, against the R12 smoke test's output (Triton on)
    assert "On one passing epoch" in measured
    assert "chimi20200225_02_r1_HPC" in measured
    assert "237 candidates, 4 replay, 3 passing" in measured
    assert "38 spread and 73 jump" in measured
    assert "about 291,000 windows" in measured
    assert "4:56" in measured
    assert "4:20" in measured
    # the candidates' spread differs as much as the earlier no-flag run's did
    assert "spread_cm differs in all 291,301 windows" in measured
    assert "max relative 3.5e-3" in measured
    assert "jump_cm differs in 2,769 windows" in measured
    assert "1.7e-4" in measured
    assert "null_jump_cm in 7 values (max relative 1.8e-2)" in measured
    # and the Triton-off output is close to the earlier run with neither flag
    assert "2026-10-10 run with neither flag" in measured
    assert "0 gate flips" in measured
    assert "4.2e-4" in measured
    assert "the event bounds are the same" in measured
    assert "the same windows as the 111 flips" in measured


def test_settings_keep_the_earlier_measurements_with_their_flags():
    history = run_settings(7, True, N_SHUFFLES, CONFIG, "test")["known_limits"][
        "bit_reproducible"
    ]["history"]

    # R12 smoke test: deterministic ops only, so Triton GEMM was on
    assert "2026-10-10" in history
    assert "Triton GEMM on" in history
    assert "111 of 295,369 windows" in history
    assert "5:10" in history
    # Task 17a: neither flag
    assert "2026-10-09" in history
    assert "neither flag" in history
    assert "1.2e-4" in history
    assert "j1620210706_02_r1" in history
    assert "every event-level output equal" in history


def test_settings_say_that_r12_ran_with_triton_gemm_and_lost_epochs():
    before = run_settings(7, True, N_SHUFFLES, CONFIG, "test")["known_limits"][
        "bit_reproducible"
    ]["runs_before_this_change"]

    assert "c55cf318d199-seed20260922" in before
    assert "Triton GEMM on" in before
    assert "3 of 242 epochs" in before
    for epoch_id in (
        "chimi20200224_08_r4_HPC",
        "chimi20200227_04_r2_HPC",
        "chimi20200228_02_r1_HPC",
    ):
        assert epoch_id in before
    assert "CANCELLED: Too small divisible part of the contracting dimension" in before
    assert "clusterless_kde.py:89" in before
    # the claim is as wide as the evidence: one epoch of three, one compared
    assert (
        "Of these three, only chimi20200224_08_r4_HPC has been run with Triton GEMM off"
        in before
    )
    assert "chimi20200227_04_r2_HPC and chimi20200228_02_r1_HPC" in before
    assert "have not been run yet" in before
    assert "the one epoch compared" in before


def test_settings_give_the_reason_for_triton_off_as_unconfirmed():
    """The mechanism is the working explanation, so the record says so; the
    hedge must not be lost when the text is edited."""
    before = run_settings(7, True, N_SHUFFLES, CONFIG, "test")["known_limits"][
        "bit_reproducible"
    ]["runs_before_this_change"]

    assert "the working explanation; not confirmed" in before
    assert "turn off XLA's autotuning" in before
    assert "the spike tested the fix, not the mechanism" in before


@pytest.mark.parametrize(("inherited", "expected"), XLA_FLAGS_CASES)
def test_settings_record_the_xla_flags(monkeypatch, inherited, expected):
    """The XLA_FLAGS every process that runs JAX gets: the user's, with the
    deterministic flag appended once."""
    set_xla_flags(monkeypatch, inherited)

    settings = run_settings(7, True, N_SHUFFLES, CONFIG, "test")

    assert settings["xla_flags"] == expected


def test_settings_record_both_flags_by_the_last_token_rule(monkeypatch):
    """Whatever the user gave, the last occurrence of each required flag in
    the record has the required value."""
    set_xla_flags(
        monkeypatch,
        "--xla_gpu_deterministic_ops=false --xla_gpu_enable_triton_gemm=true",
    )

    recorded = run_settings(7, True, N_SHUFFLES, CONFIG, "test")["xla_flags"].split()

    assert [f for f in recorded if f.startswith("--xla_gpu_deterministic_ops=")][
        -1
    ] == DETERMINISTIC
    assert [f for f in recorded if f.startswith("--xla_gpu_enable_triton_gemm=")][
        -1
    ] == TRITON_OFF
