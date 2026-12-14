"""``generate_all_figures`` runs each figure script with this interpreter and,
when one fails, logs that script's whole stderr."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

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


def _names_run(monkeypatch, argv) -> list[str]:
    """The figures ``main`` runs for ``argv``, in order, with no script run."""
    ran = []

    def record(name, config, data_dir):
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


def test_each_supplement_is_run_with_its_output_folder():
    """Every supplement's script is named for it, writes to its own folder and
    takes ``--output-dir``, the one option the runner gives it."""
    repo = Path(generate_all_figures.__file__).resolve().parents[2]
    scripts = generate_all_figures.SUPPLEMENTARY_FIGURE_SCRIPTS
    for name, config in scripts.items():
        assert config["script"] == f"scripts/figures/generate_{name}.py"
        assert config["output_dir"] == f"paper/figures/{name}"
        assert '"--output-dir"' in (repo / config["script"]).read_text()
