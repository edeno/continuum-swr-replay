"""``paths``: each output location equals the inline spelling it replaced.

A migrated location that resolved to a different ``Path`` would silently read a
stale artifact, so every root is pinned to the literal it replaced, and
``table_path`` is checked over the whole canonical-table registry. Every root is
resolved when called, from ``$CSR_PROCESSED_DATA_DIR``: the suite points it at a
sentinel (``tests/conftest.py``), and these tests at a root of their own.
"""

from __future__ import annotations

import ast
import re
from dataclasses import fields
from pathlib import Path

import pytest

from continuum_swr_replay import parameters, paths, pinned_runs
from continuum_swr_replay.paths import repository_root

#: The data root these tests point ``$CSR_PROCESSED_DATA_DIR`` at.
DATA_ROOT = Path("/a/data/root")
RC = DATA_ROOT / "replay_content"

ROOT_LITERALS = {
    "replay_content_dir": "replay_content",
    "detection_comparison_dir": "replay_detection_comparison",
    "swr_inventory_root": "replay_detection_comparison/swr",
    "memoryless_root": "replay_detection_comparison/memoryless",
    "carey_root": "replay_detection_comparison/carey",
    "inventory_comparison_root": "replay_detection_comparison/inventory",
    "event_features_root": "replay_detection_comparison/event_features",
    "artifact_intervals_root": "artifact_intervals",
    "event_spike_evidence_dir": "event_spike_evidence",
    "rate_series_root": "replay_content/models_rate_series",
    "content_series_root": "replay_content/models_content_series",
}
"""Each root's accessor -> its spelling under the data root."""


@pytest.fixture(autouse=True)
def data_root(monkeypatch):
    monkeypatch.setenv(paths.PROCESSED_DATA_DIR_ENV, str(DATA_ROOT))


def test_roots_equal_the_literals_they_replaced():
    assert paths.processed_data_dir() == DATA_ROOT
    for accessor, literal in ROOT_LITERALS.items():
        assert getattr(paths, accessor)() == DATA_ROOT / literal, accessor


def test_every_root_follows_the_environment_when_called(monkeypatch, tmp_path):
    """No root is bound at import: moving the variable moves every root."""
    monkeypatch.setenv(paths.PROCESSED_DATA_DIR_ENV, str(tmp_path))

    assert paths.processed_data_dir() == tmp_path
    for accessor, literal in ROOT_LITERALS.items():
        assert getattr(paths, accessor)() == tmp_path / literal, accessor
    assert (
        paths.table_path("stop_table") == tmp_path / "replay_content/stop_table.parquet"
    )


def test_each_familys_pinned_heldout_stage_is_its_pins_settings_folder():
    """The one way a figure or a builder finds a family's pinned held-out
    stage: ``<root>/<run>/heldout/<settings>`` from the family's pin."""
    for family, root, pin in (
        ("rate", "models_rate_series", pinned_runs.RATE_SERIES_HELDOUT),
        ("content", "models_content_series", pinned_runs.CONTENT_SERIES_HELDOUT),
        ("mpfc", "models_mpfc_series", pinned_runs.MPFC_SERIES_HELDOUT),
    ):
        run, settings = pin
        assert paths.series_heldout_dir(family) == (
            RC / root / run / "heldout" / settings
        ), family
    with pytest.raises(KeyError):
        paths.series_heldout_dir("choice")


def test_without_the_variable_the_root_is_the_checkouts(monkeypatch):
    monkeypatch.delenv(paths.PROCESSED_DATA_DIR_ENV)

    assert paths.processed_data_dir() == repository_root() / "Processed-Data"


def test_the_upper_case_names_resolve_when_read(monkeypatch, tmp_path):
    """Kept for notebooks: ``paths.REPLAY_CONTENT_DIR`` and the rest, and
    ``parameters.PROCESSED_DATA_DIR``, are the accessors' values at the read."""
    names = {
        "REPLAY_CONTENT_DIR": "replay_content_dir",
        "DETECTION_COMPARISON_DIR": "detection_comparison_dir",
        "SWR_INVENTORY_ROOT": "swr_inventory_root",
        "MEMORYLESS_ROOT": "memoryless_root",
        "CAREY_ROOT": "carey_root",
        "INVENTORY_COMPARISON_ROOT": "inventory_comparison_root",
        "EVENT_FEATURES_ROOT": "event_features_root",
        "ARTIFACT_INTERVALS_DIR": "artifact_intervals_root",
    }
    for root in (DATA_ROOT, tmp_path):
        monkeypatch.setenv(paths.PROCESSED_DATA_DIR_ENV, str(root))
        assert parameters.PROCESSED_DATA_DIR == root
        for name, accessor in names.items():
            assert getattr(paths, name) == getattr(paths, accessor)(), name
    from continuum_swr_replay.analysis.event_definition import swr_source

    for root in (DATA_ROOT, tmp_path):
        monkeypatch.setenv(paths.PROCESSED_DATA_DIR_ENV, str(root))
        assert (
            swr_source.SWR_INVENTORY_ROOT == root / ROOT_LITERALS["swr_inventory_root"]
        )
        assert swr_source.ARTIFACT_INTERVALS_DIR == (
            root / ROOT_LITERALS["artifact_intervals_root"]
        )
    with pytest.raises(AttributeError):
        swr_source.NOT_A_ROOT  # noqa: B018
    with pytest.raises(AttributeError):
        paths.NOT_A_ROOT  # noqa: B018
    with pytest.raises(AttributeError):
        parameters.NOT_A_PARAMETER  # noqa: B018


# The modules that may name the upper-case roots (``paths``', ``parameters``' and
# ``swr_source``'s ``SWR_INVENTORY_ROOT`` / ``ARTIFACT_INTERVALS_DIR``): their definitions, and the
# unsupported one-off scripts (``scripts/exploratory``), which notebooks resemble.
_ROOT_NAME = re.compile(
    r"\b(PROCESSED_DATA_DIR|REPLAY_CONTENT_DIR|"
    r"DETECTION_COMPARISON_DIR|SWR_INVENTORY_ROOT|MEMORYLESS_ROOT|CAREY_ROOT|"
    r"INVENTORY_COMPARISON_ROOT|EVENT_FEATURES_ROOT|ARTIFACT_INTERVALS_DIR)\b"
)


def test_no_supported_module_binds_a_root_by_its_upper_case_name():
    """A module that imported a root by name would hold it from its import on,
    and a test would have to patch that module to move it."""
    root = repository_root()
    allowed = {
        root / "src/continuum_swr_replay/paths.py",
        root / "src/continuum_swr_replay/parameters.py",
        root / "src/continuum_swr_replay/analysis/event_definition/swr_source.py",
    }
    offenders = []
    for folder in ("src", "scripts"):
        for path in sorted((root / folder).rglob("*.py")):
            if path in allowed or "exploratory" in path.parts:
                continue
            tree = ast.parse(path.read_text())
            names = (
                {
                    alias.name
                    for node in ast.walk(tree)
                    if isinstance(node, ast.ImportFrom)
                    for alias in node.names
                }
                | {
                    node.attr
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Attribute)
                }
                | {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            )
            hits = sorted(name for name in names if _ROOT_NAME.fullmatch(name))
            if hits:
                offenders.append(f"{path.relative_to(root)}: {hits}")

    assert offenders == []


def test_registry_is_the_one_parity_reads():
    from continuum_swr_replay.tables import parity

    assert parity.BASENAME_TO_TABLE is paths.BASENAME_TO_TABLE
    assert parity.CANONICAL_TABLE_BASENAMES is paths.CANONICAL_TABLE_BASENAMES
    assert paths.CANONICAL_TABLE_BASENAMES == (
        "event_table",
        "event_arm_table",
        "event_patch_table",
        "event_sequence_table",
        "stop_table",
        "qvals_table",
    )


def test_the_one_table_list_names_the_registry_row_keys_and_swr_tables():
    from continuum_swr_replay.tables import covariate_registry
    from continuum_swr_replay.tables.io import SWR_SOURCE_TABLES

    assert set(covariate_registry._ROW_KEYS) == set(paths.CANONICAL_TABLES)
    assert SWR_SOURCE_TABLES == {
        "event",
        "event_arm",
        "event_patch",
        "event_sequence",
        "stop",
    }


@pytest.mark.parametrize("name", paths.CANONICAL_TABLE_BASENAMES)
def test_table_path_for_every_registry_name(name):
    # Every canonical table, qvals_table included, sits at the root it names.
    file = f"{name}.parquet"
    assert paths.table_path(name) == RC / file
    root = Path("/staging/root")
    assert paths.table_path(name, root) == root / file


def test_table_path_defaults_to_parquet_under_replay_content():
    assert paths.table_path("stop_table") == RC / "stop_table.parquet"
    assert paths.table_path("qvals_table") == RC / "qvals_table.parquet"


@pytest.mark.parametrize(
    "name", ["events", "stop_table.parquet", "event_arm_table_swr_HPC", ""]
)
def test_table_path_refuses_a_name_outside_the_registry(name):
    with pytest.raises(KeyError, match="not a canonical table"):
        paths.table_path(name)


def test_the_qvals_builder_writes_beside_the_other_canonical_tables(monkeypatch):
    from continuum_swr_replay.analysis.behavior.covariates import qvals_table as builder

    written = {}
    monkeypatch.setattr(
        builder,
        "publish_canonical",
        lambda frame, path, *, table, basename: written.setdefault(
            "table", Path(path) / f"{basename}.parquet"
        ),
    )
    monkeypatch.setattr(
        builder, "save_reference", lambda ref, path: written.setdefault("ref", path)
    )
    root = Path("/staging/root")

    builder.write_qvals_outputs(None, {}, root)

    assert written == {
        "table": paths.table_path("qvals_table", root),
        "ref": root / "qvals_standardization_reference.json",
    }


def test_all_lists_every_public_name_the_module_defines():
    """``paths.__all__`` is the module's public names: none missing, none stale."""
    tree = ast.parse(Path(paths.__file__).read_text())
    defined = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            defined += [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.append(node.target.id)
        elif isinstance(node, ast.FunctionDef | ast.ClassDef):
            defined.append(node.name)
    public = {name for name in defined if not name.startswith("_")}
    assert set(paths.__all__) == public
    assert len(paths.__all__) == len(public)


def test_every_input_is_read_from_the_data_root(processed_data_root):
    """A fresh checkout holds none of the inputs: all are under the data root."""
    inputs = paths.default_inputs()

    outside = [
        field.name
        for field in fields(inputs)
        if not getattr(inputs, field.name).is_relative_to(paths.processed_data_dir())
    ]

    assert paths.processed_data_dir() == processed_data_root
    assert outside == []


def test_default_inputs_reads_the_pins_when_called(monkeypatch):
    """``default_inputs`` reads ``pinned_runs.<PIN>`` at the call, so a pin
    replaced after ``paths`` was imported is the one it names."""
    monkeypatch.setattr(pinned_runs, "EVENT_FEATURES_RUN", "patched_features_run")
    monkeypatch.setattr(pinned_runs, "STATE_EVIDENCE_RUN", "patched_evidence_run")

    inputs = paths.default_inputs()

    assert inputs.event_features_run == (
        DATA_ROOT / ROOT_LITERALS["event_features_root"] / "patched_features_run"
    )
    assert inputs.heldout_by_swr.relative_to(DATA_ROOT).parts[0] == (
        "patched_evidence_run"
    )


# --- the repository's checkout -----------------------------------------------


def _checkout(folder: Path, name: str = paths.PROJECT_NAME) -> Path:
    """``folder``, made to hold a ``pyproject.toml`` whose project is ``name``."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pyproject.toml").write_text(f'[project]\nname = "{name}"\n')
    return folder


@pytest.fixture
def installed_outside(tmp_path, monkeypatch):
    """``paths`` as a wheel installs it: its file in a ``site-packages`` that is
    no checkout; no ``$CSR_REPOSITORY_ROOT``."""
    monkeypatch.delenv(paths.REPOSITORY_ROOT_ENV, raising=False)
    site = tmp_path / "site" / "continuum_swr_replay"
    site.mkdir(parents=True)
    monkeypatch.setattr(paths, "__file__", str(site / "paths.py"))


def test_the_variable_names_the_checkout(tmp_path, monkeypatch):
    first = _checkout(tmp_path / "first")
    second = _checkout(tmp_path / "second")

    monkeypatch.setenv(paths.REPOSITORY_ROOT_ENV, str(first))
    assert paths.repository_root() == first
    monkeypatch.setenv(paths.REPOSITORY_ROOT_ENV, str(second))
    assert paths.repository_root() == second
    assert paths.summary_dir() == second / "paper" / "reported"
    assert paths.reported_values_tex() == second / "paper" / "reported_values.tex"
    assert paths.manuscript_path() == second / "paper" / "main.tex"
    assert paths.figure_dir() == second / "paper" / "figures"


def test_the_variable_must_name_a_checkout(tmp_path, monkeypatch):
    _checkout(tmp_path / "other", name="another-project")
    for folder in (tmp_path / "empty", tmp_path / "other"):
        folder.mkdir(exist_ok=True)
        monkeypatch.setenv(paths.REPOSITORY_ROOT_ENV, str(folder))
        with pytest.raises(paths.RepositoryNotFoundError, match="CSR_REPOSITORY_ROOT"):
            paths.repository_root()


def test_an_editable_install_is_its_own_checkout_wherever_run(tmp_path, monkeypatch):
    """The package's own checkout comes before the working directory's, as the
    root always was: here, the checkout these tests run from."""
    monkeypatch.delenv(paths.REPOSITORY_ROOT_ENV, raising=False)
    package_checkout = Path(paths.__file__).parent.parent.parent
    for cwd in (tmp_path, _checkout(tmp_path / "another_checkout")):
        monkeypatch.chdir(cwd)
        assert paths.repository_root() == package_checkout


def test_an_installed_package_finds_the_checkout_it_is_run_in(
    tmp_path, monkeypatch, installed_outside
):
    checkout = _checkout(tmp_path / "checkout")
    inside = checkout / "scripts" / "reported"
    inside.mkdir(parents=True)

    for cwd in (checkout, inside):
        monkeypatch.chdir(cwd)
        assert paths.repository_root() == checkout
    monkeypatch.delenv(paths.PROCESSED_DATA_DIR_ENV)
    assert paths.processed_data_dir() == checkout / "Processed-Data"


def test_a_pyproject_of_another_project_is_passed_over(
    tmp_path, monkeypatch, installed_outside
):
    checkout = _checkout(tmp_path / "checkout")
    nested = _checkout(checkout / "vendored", name="another-project") / "src"
    nested.mkdir()

    monkeypatch.chdir(nested)
    assert paths.repository_root() == checkout


def test_outside_any_checkout_the_root_is_an_error_at_the_call(
    tmp_path, monkeypatch, installed_outside
):
    """Only what needs the repository fails; the data root still works when
    ``$CSR_PROCESSED_DATA_DIR`` names it."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    with pytest.raises(paths.RepositoryNotFoundError, match="CSR_REPOSITORY_ROOT"):
        paths.repository_root()
    with pytest.raises(paths.RepositoryNotFoundError):
        paths.summary_dir()
    assert paths.replay_content_dir() == DATA_ROOT / "replay_content"
    monkeypatch.delenv(paths.PROCESSED_DATA_DIR_ENV)
    with pytest.raises(paths.RepositoryNotFoundError):
        paths.processed_data_dir()
