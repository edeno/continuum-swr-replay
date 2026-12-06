"""The mgcv comparisons find their ``Rscript`` without a path of one machine."""

from __future__ import annotations

import pytest

from continuum_swr_replay.analysis.regression.validation import mgcv_data_sets as mgcv


def test_the_variable_names_the_rscript(tmp_path, monkeypatch):
    rscript = tmp_path / "Rscript"
    rscript.write_text("")
    monkeypatch.setenv(mgcv.RSCRIPT_ENV, str(rscript))
    assert mgcv.find_rscript() == rscript


def test_a_variable_that_names_no_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(mgcv.RSCRIPT_ENV, str(tmp_path / "absent"))
    with pytest.raises(FileNotFoundError, match=mgcv.RSCRIPT_ENV):
        mgcv.find_rscript()


def test_without_the_variable_the_rscript_on_the_path_is_taken(tmp_path, monkeypatch):
    rscript = tmp_path / "Rscript"
    rscript.write_text("#!/bin/sh\n")
    rscript.chmod(0o755)
    monkeypatch.delenv(mgcv.RSCRIPT_ENV, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert mgcv.find_rscript() == rscript


def test_without_the_variable_or_an_rscript_it_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv(mgcv.RSCRIPT_ENV, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="No Rscript"):
        mgcv.find_rscript()
