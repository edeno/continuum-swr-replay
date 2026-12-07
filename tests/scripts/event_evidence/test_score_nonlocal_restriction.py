"""The non-local restriction runner's driver: the header's settings of the
fit, and where a run and a run from a stored fit write. One epoch is tested
beside ``nonlocal_restriction_epoch``
(``tests/analysis/event_evidence/test_nonlocal_restriction_epoch.py``).
"""

import pytest

from continuum_swr_replay.analysis.event_evidence import nonlocal_restriction as nr
from continuum_swr_replay.analysis.event_evidence import restriction_contrasts as rc
from scripts.event_evidence import score_nonlocal_restriction as runner


def test_the_header_names_the_fit():
    """The header's settings name the fit and its EM settings, as the finished
    fold-fit run's do, so its records still gather and resume, and a run of
    the earlier design (no fit setting) is not gathered with them."""
    assert runner.fit_settings() == {
        "fit": "folds",
        "em": nr.em_settings(),
    }


def test_the_run_writes_to_the_canonical_folder(tmp_path, monkeypatch):
    """The gather reads and writes ``EVENT_NONLOCAL_RESTRICTION_DIR``, with
    ``"fit": "folds"`` and the EM settings after ``n_folds`` in the settings."""
    gathered = {}
    monkeypatch.setattr(
        runner,
        "gather",
        lambda output, name, header: gathered.update(output=output, header=header),
    )
    runner.main(["--gather", "--data-dir", str(tmp_path)])
    assert gathered["output"] == tmp_path / "event_nonlocal_restriction"
    assert list(gathered["header"]["settings"])[:4] == [
        "n_folds",
        "fit",
        "em",
        "fold_design",
    ]


def test_a_run_from_a_stored_fit_writes_only_into_a_folder_of_its_own(
    tmp_path, monkeypatch
):
    """A pass from a stored fit needs ``--output-dir`` and refuses the stored
    run's folder and the restriction run's; a default run scores all four
    models into the restriction run's folder."""
    gathered = {}
    monkeypatch.setattr(
        runner,
        "gather",
        lambda output, name, header: gathered.update(output=output, header=header),
    )
    stored = tmp_path / "stored_run"
    stored.mkdir()
    (stored / "manifest.json").write_text("{}")
    arguments = ["--gather", "--data-dir", str(tmp_path), "--from-stored-fit"]
    arguments += [str(stored)]
    for output in (None, stored, tmp_path / "event_nonlocal_restriction"):
        with pytest.raises(SystemExit):
            runner.main(
                arguments + ([] if output is None else ["--output-dir", str(output)])
            )
    runner.main(arguments + ["--output-dir", str(tmp_path / "new")])
    assert gathered["output"] == tmp_path / "new"
    header = gathered["header"]
    assert header["settings"]["models"] == list(rc.ALL_MODELS)
    assert header["settings"]["fit"] == "folds"
    assert header["settings"]["fit_source"] == "stored"
    assert header["inputs"]["stored_fit"]["path"] == str(stored)
    runner.main(["--gather", "--data-dir", str(tmp_path)])
    assert gathered["output"] == tmp_path / "event_nonlocal_restriction"
    assert gathered["header"]["settings"]["models"] == list(rc.ALL_MODELS)
    assert "fit_source" not in gathered["header"]["settings"]
    assert gathered["header"]["inputs"] == {}
    with pytest.raises(SystemExit):
        runner.main(["--gather", "--data-dir", str(tmp_path), "--models", "full"])
    with pytest.raises(SystemExit):
        runner.main(
            arguments + ["--output-dir", str(tmp_path / "new"), "--models", "none"]
        )
