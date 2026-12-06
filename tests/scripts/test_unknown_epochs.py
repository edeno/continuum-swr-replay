"""A requested epoch that the epoch register does not analyze is refused
before anything runs, with the one message every runner gives
(``runs.io.requested_analyzed``)."""

from __future__ import annotations

import pytest

from scripts.decoding import measure_decoder_quality as quality
from scripts.event_evidence import analyze_event_spike_evidence as spike_evidence
from scripts.event_properties import measure_event_gamma as gamma
from tests.support._analyzed_epochs import analyze

ANALYZED, OTHER = "j1620210706_02_r1_HPC", "other20200101_02_r1_HPC"


def _never(*args, **kwargs):
    raise AssertionError("the runner ran before refusing the requested epoch")


@pytest.mark.parametrize(
    ("module", "argv", "first_step"),
    [
        (gamma, ["--epoch-id", OTHER], "read_swr_table"),
        (quality, ["--epochs", OTHER], "analyzed_decode_files"),
        (spike_evidence, ["--epoch-identifier", OTHER], "analyze_session"),
        (
            spike_evidence,
            ["--epoch-identifiers", f"{ANALYZED},{OTHER}"],
            "analyze_session",
        ),
    ],
)
def test_an_epoch_the_register_does_not_analyze_is_refused(
    module, argv, first_step, processed_data_root, monkeypatch, tmp_path
):
    analyze(monkeypatch, [ANALYZED])
    monkeypatch.setattr(module, first_step, _never)
    if module is spike_evidence:
        argv = [*argv, "--output-dir", str(tmp_path)]

    with pytest.raises(ValueError, match=rf"not analyzed epochs: \['{OTHER}'\]"):
        module.main(argv)
