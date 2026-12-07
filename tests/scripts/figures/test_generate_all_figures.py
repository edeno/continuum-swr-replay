"""``generate_all_figures`` runs each figure script with this interpreter and,
when one fails, logs that script's whole stderr."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

from scripts.figures import generate_all_figures


def _config(script, tmp_path) -> dict:
    return {"script": str(script), "output_dir": str(tmp_path / "out")}


def test_a_figure_script_runs_with_this_interpreter(tmp_path):
    seen = tmp_path / "executable.txt"
    script = tmp_path / "figure.py"
    script.write_text(f"import sys\nopen({str(seen)!r}, 'w').write(sys.executable)\n")

    succeeded, _ = generate_all_figures.run_figure_script(
        "figure", _config(script, tmp_path), None
    )

    assert succeeded
    assert seen.read_text() == sys.executable


def test_a_failing_figure_script_logs_its_whole_stderr(tmp_path, caplog):
    lines = "\n".join(f"stderr line {i:03d}" for i in range(100))  # ~1.7 kB
    script = tmp_path / "figure.py"
    script.write_text(f"import sys\nsys.stderr.write({lines!r})\nsys.exit(3)\n")

    with caplog.at_level(logging.ERROR):
        succeeded, _ = generate_all_figures.run_figure_script(
            "figure", _config(script, tmp_path), None
        )

    assert not succeeded
    assert lines in caplog.text


def test_a_figure_script_is_given_its_own_options(tmp_path):
    seen = tmp_path / "argv.txt"
    script = tmp_path / "figure.py"
    script.write_text(
        f"import sys\nopen({str(seen)!r}, 'w').write(' '.join(sys.argv))\n"
    )

    succeeded, _ = generate_all_figures.run_figure_script(
        "figure", {**_config(script, tmp_path), "args": ["--draft"]}, None
    )

    assert succeeded
    assert seen.read_text().split()[1:] == [
        "--output-dir",
        str(tmp_path / "out"),
        "--draft",
    ]


def test_the_figures_that_refuse_without_draft_are_run_with_it():
    """Figures 2, 3 and 4 read event inputs made before the table rebuild and
    refuse them without ``--draft``; the list gives them the option, and no
    other figure."""
    repo = Path(generate_all_figures.__file__).resolve().parents[2]
    with_draft = {
        name
        for name, config in generate_all_figures.FIGURE_SCRIPTS.items()
        if "--draft" in config.get("args", ())
    }
    takes_draft = {
        name
        for name, config in generate_all_figures.FIGURE_SCRIPTS.items()
        if '"--draft"' in (repo / config["script"]).read_text()
    }
    assert with_draft == takes_draft == {"figure02", "figure03"}


def _names_run(monkeypatch, argv) -> list[str]:
    """The figures ``main`` runs for ``argv``, in order, with no script run."""
    ran = []

    def record(name, config, data_dir, extra_args=()):
        ran.append(name)
        return True, 0.0

    monkeypatch.setattr(generate_all_figures, "run_figure_script", record)
    generate_all_figures.main(argv)
    return ran


def test_the_supplements_run_after_the_main_figures_only_when_asked(monkeypatch):
    main_figures = list(generate_all_figures.FIGURE_SCRIPTS)
    supplements = [f"supp_figure0{i}" for i in range(1, 6)]

    assert _names_run(monkeypatch, []) == main_figures
    assert _names_run(monkeypatch, ["--include-supp"]) == main_figures + supplements
    assert _names_run(monkeypatch, ["--include-supp", "--only", "supp_figure04"]) == [
        "supp_figure04"
    ]


def test_each_supplement_is_given_only_the_options_its_script_takes():
    """Every supplement takes ``--output-dir``; only Supplementary Figures S2 and
    S3 refuse their event inputs without ``--draft``, as Figures 2 and 3 do."""
    repo = Path(generate_all_figures.__file__).resolve().parents[2]
    scripts = generate_all_figures.SUPPLEMENTARY_FIGURE_SCRIPTS
    for name, config in scripts.items():
        text = (repo / config["script"]).read_text()
        assert config["script"] == f"scripts/figures/generate_{name}.py"
        assert config["output_dir"] == f"paper/figures/{name}"
        assert '"--output-dir"' in text
        for option in config.get("args", ()):
            assert f'"{option}"' in text
    with_draft = {
        name for name, config in scripts.items() if "--draft" in config.get("args", ())
    }
    takes_draft = {
        name
        for name, config in scripts.items()
        if '"--draft"' in (repo / config["script"]).read_text()
    }
    assert with_draft == takes_draft == {"supp_figure02", "supp_figure03"}


def test_the_panel_options_are_given_to_every_script(monkeypatch, tmp_path):
    """``--panels-dir`` and the other export options reach every script;
    ``--output-root`` moves each figure and S1's recording numbers there."""
    seen = {}

    def record(name, config, data_dir, extra_args=()):
        seen[name] = (config, list(extra_args))
        return True, 0.0

    monkeypatch.setattr(generate_all_figures, "run_figure_script", record)
    generate_all_figures.main(
        [
            "--include-supp", "--output-root", str(tmp_path), "--panels-dir",
            str(tmp_path / "panels"), "--panels-transparent", "--presentation", "1.3",
        ]
    )  # fmt: skip
    for name, (config, extra) in seen.items():
        assert config["output_dir"] == str(tmp_path / name)
        assert extra == [
            "--panels-dir", str(tmp_path / "panels"), "--panels-transparent",
            "--presentation", "1.3",
        ]  # fmt: skip
    numbers = str(tmp_path / "supp_figure01" / "recording_numbers.csv")
    assert seen["supp_figure01"][0]["args"] == ["--recording-numbers", numbers]
    assert (
        "args" not in generate_all_figures.SUPPLEMENTARY_FIGURE_SCRIPTS["supp_figure01"]
    )


def test_a_presentation_render_needs_another_output_root():
    with pytest.raises(SystemExit):
        generate_all_figures.main(["--presentation", "1.3"])
