"""Fixes to the figure scripts found in the R7a figure run (tasks 26b and 26c).

- The event gallery selects the same events in every process.
- The pipeline data-flow figure reads its frame through the SWR source, has a
  default event that has every arm indicator, refuses one that does not with a
  clear error, and fits its panel E headers in their cells.
- Figure 3 panel a's relative-time ticks sit on round steps and each label is
  its tick's exact relative time (task 26c).
- Figure 3 panels c and e draw the events summary's ripple and speed values.
- The contrast coefficient figures keep their titles and x labels inside the
  figure (task 26d).
"""

from __future__ import annotations

import ast
import importlib
import json
import os
import pickle
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay.analysis.event_definition import (  # noqa: E402
    analyzed_time,
)
from continuum_swr_replay.visualization.palettes import EVENT_KINDS  # noqa: E402
from scripts.figures import generate_supp_pipeline_data_flow as flow  # noqa: E402
from tests.support._figure02_tables import figure02_events  # noqa: E402
from tests.support._swr_inventory_fixtures import (  # noqa: E402
    use_swr_source,
    write_artifact_run,
    write_swr_inventory,
)

REPO = Path(__file__).resolve().parents[3]


# --------------------------------------------------------------------------
# Event gallery: a stable sample
# --------------------------------------------------------------------------

_SELECT = textwrap.dedent(
    """
    import json

    import pandas as pd

    from continuum_swr_replay.analysis.event_definition import gallery_sample as gallery

    rows = [
        {
            "animal": animal,
            "category": category,
            "event_id": 1000 * a + 100 * c + k,
            "ambiguity": (k * 37) % 41 / 41,
        }
        for a, animal in enumerate(("chimi", "j16", "peanut"))
        for c, category in enumerate(gallery.CATEGORIES)
        for k in range(40)
    ]
    selected = gallery.select_events(pd.DataFrame(rows), n_per_category=5)
    print(json.dumps(sorted(int(i) for i in selected["event_id"])))
    """
)


def _selection_in_a_new_process(hash_seed: str) -> list[int]:
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    done = subprocess.run(
        [sys.executable, "-c", _SELECT],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_gallery_selects_the_same_events_in_two_processes():
    """``hash()`` of a string is salted per process (``PYTHONHASHSEED``); the
    selection must not depend on it."""
    first = _selection_in_a_new_process("1")
    second = _selection_in_a_new_process("2")

    assert len(first) == 3 * 4 * 5
    assert first == second


# --------------------------------------------------------------------------
# Pipeline data-flow figure
# --------------------------------------------------------------------------


def test_the_data_flow_figure_defaults_to_an_event_with_every_indicator():
    assert flow.build_parser().parse_args([]).event_id == 275


def _event_rows(**indicators) -> pd.DataFrame:
    rows = pd.DataFrame(
        {
            "event_id": 5548608985892833789,
            "candidate_arm": np.arange(9),
            "arm_count_hard": [20, 21, 0, 14, 3, 0, 0, 0, 0],
            "is_current_arm": 0.0,
            "is_prev_arm": 0.0,
            "is_next_arm": 0.0,
            "is_last_rewarded_arm": 0.0,
        }
    )
    return rows.assign(**indicators)


def test_an_event_with_a_missing_indicator_is_refused_by_name():
    """The old default, event 14, is off-well: its ``is_current_arm`` is NaN
    under the covariate contract, and the cast to int raised
    ``IntCastingNaNError``."""
    rows = _event_rows(is_current_arm=np.nan, is_prev_arm=np.nan)

    with pytest.raises(ValueError, match=r"event 14.*is_current_arm.*is_prev_arm"):
        flow.indicator_table(rows, event_id=14)


def test_an_event_with_every_indicator_gives_its_integer_table():
    rows = _event_rows(is_current_arm=(np.arange(9) == 5).astype(float))

    table = flow.indicator_table(rows, event_id=275)

    assert list(table.columns) == flow.INDICATOR_COLUMNS
    assert (table.dtypes == np.int64).all()
    assert table["is_current_arm"].tolist() == [0, 0, 0, 0, 0, 1, 0, 0, 0]


def test_the_panel_e_headers_fit_their_cells():
    import matplotlib.pyplot as plt

    fig, axes = flow.figure_axes()
    table = flow.draw_indicator_table(
        axes["E"], flow.indicator_table(_event_rows(), event_id=275)
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    headers = [cell for (row, _), cell in table.get_celld().items() if row == 0]
    assert len(headers) == len(flow.INDICATOR_COLUMNS)
    for cell in headers:
        text = cell.get_text().get_window_extent(renderer)
        box = cell.get_window_extent(renderer)
        assert box.x0 <= text.x0 and text.x1 <= box.x1, cell.get_text().get_text()
        assert box.y0 <= text.y0 and text.y1 <= box.y1, cell.get_text().get_text()
    # every column is named, in full, across the wrapped lines
    names = [cell.get_text().get_text().replace("\n", "") for cell in headers]
    assert sorted(names) == sorted(flow.INDICATOR_COLUMNS)
    plt.close(fig)


def test_panel_f_prints_each_term_s_median_over_the_sessions_its_gate_keeps():
    """Panel F printed the median over every fitted session. Session 4's
    ``is_current_arm`` is separated and session 3's ``is_prev_arm`` ran away
    (|coef| >= 10): the gate leaves each out of its term."""
    import matplotlib.pyplot as plt

    terms = flow.COEFFICIENT_TERMS
    fits = pd.DataFrame(
        {
            "animal": ["a", "a", "b", "b", "c"],
            "session_date": [1, 2, 1, 2, 1],
            "epoch": "02_r1",
            f"coef_{terms[0]}": [0.1, 0.2, 0.4, 0.8, 5.0],
            f"coef_{terms[1]}": [-0.3, -0.1, 0.2, 12.0, 0.0],
            f"coef_{terms[2]}": [0.5, 0.25, 0.75, 1.0, -1.0],
            "separated_terms": ["", "", "", "", terms[0]],
        }
    )
    fig, ax = plt.subplots()

    flow.draw_coefficients(ax, fits)

    # medians of the kept sessions: (0.2 + 0.4) / 2, (-0.1 + 0.0) / 2 and the
    # median of all five; over every session they were 0.4, 0.0 and 0.5
    assert [text.get_text() for text in ax.texts] == ["+0.30", "−0.050", "+0.50"]
    labels = [label.get_text() for label in ax.get_xticklabels()]
    assert [label.split("\n")[1] for label in labels] == [
        "(4 sessions)",
        "(4 sessions)",
        "(5 sessions)",
    ]
    plt.close(fig)


EPOCH_ID = "chimi20200213_02_r1_HPC"
TIME = np.round(100.0 + np.arange(2000) / 500.0, 6)


def test_the_data_flow_figure_reads_its_frame_through_the_source(tmp_path, monkeypatch):
    """An artifact core at 102.15 s (a spike line, padded by 0.1 s and widened
    by 0.3 s) puts [101.75, 102.55] in excluded time."""
    inventory = write_swr_inventory(tmp_path, {EPOCH_ID: []})
    artifacts = write_artifact_run(tmp_path, {EPOCH_ID: [("spk", 102.15, 102.15)]})
    use_swr_source(monkeypatch, inventory, artifacts)
    pd.DataFrame(
        {
            "animal": "chimi",
            "day": 20200213,
            "epoch": "02_r1",
            "nwb_file_name": "chimi20200213_.nwb",
            "head_speed": 0.0,
            "map_estimate": 0.0,
            "non_local_event": 0,
            "SWR_event": 0,
            "MUA_event": 0,
            "Non-Local_Continuous_prob": 0.0,
            "Non-Local_Fragmented_prob": 0.0,
        },
        index=pd.Index(TIME, name="time"),
    ).to_pickle(tmp_path / f"{EPOCH_ID}_80_data_over_time.pkl")
    (tmp_path / f"{EPOCH_ID}_environment.pkl").write_bytes(
        pickle.dumps({"environment": "stand-in"})
    )
    monkeypatch.setattr(
        flow, "map_estimate_to_arm", lambda values, env: np.full(len(values), np.nan)
    )

    dot, _ = flow.load_session("chimi", 20200213, "02_r1")

    ((start, end),) = analyzed_time.excluded_intervals(EPOCH_ID).to_numpy()
    np.testing.assert_array_equal(
        dot["in_excluded_time"].to_numpy(), (TIME >= start) & (TIME <= end)
    )
    assert dot["in_excluded_time"].any()


# --------------------------------------------------------------------------
# Drawing on matplotlib's defaults
# --------------------------------------------------------------------------


@pytest.fixture
def default_style():
    """Draw with matplotlib's defaults, whatever an earlier test leaked.

    ``generate_figure02`` and ``generate_figure03`` call
    ``set_figure_defaults("paper")`` when they are imported, which sets font size
    7, dpi 450 and constrained layout for the rest of the process. The figure
    scripts these tests draw run on the defaults, and a test of text that must
    fit inside a figure passes for the wrong reason on the paper style.
    """
    with matplotlib.rc_context(matplotlib.rcParamsDefault):
        yield


# --------------------------------------------------------------------------
# Contrast coefficient figures: titles and x labels inside the figure (task 26d)
# --------------------------------------------------------------------------

CONTRAST_SCRIPT = REPO / "scripts" / "figures" / "plot_swr_contrast_coefs.py"
# The statements of the script's top level the test keeps: the plotting
# functions and the row lists they draw. Its other top-level statements (and
# ``main()``, which gates on ``Processed-Data`` and reads the fits) are left out.
_CONTRAST_FUNCTIONS = {
    "forest",
    "content_arm_figure",
    "content_patch_figure",
}
_CONTRAST_NAMES = {
    "ANIM",
    "CMAP",
    "JITTER_RNG",
    "BOOTSTRAP_SEED",
    "N_BOOTSTRAP",
    "handles",
    "mod_rows",
    "con_rows",
    "patch_mod_rows",
    "patch_con_rows",
}


def _contrast_plotting_namespace() -> dict:
    """The script's own plotting code, run on synthetic coefficients.

    ``sessions`` and ``std_factor`` are the two functions that need the fits'
    source tables; they are replaced by stand-ins that give each term random
    per-animal coefficients and the dagger of its real kind.
    """
    import matplotlib.pyplot as plt

    from continuum_swr_replay.analysis.replay_models.coefficient_statistics import (
        animal_median_bootstrap,
    )
    from continuum_swr_replay.data_loaders.epoch_register import analyzed_animals

    tree = ast.parse(CONTRAST_SCRIPT.read_text())
    kept = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _CONTRAST_FUNCTIONS:
            kept.append(node)
        elif isinstance(node, ast.Assign):
            names = {
                n.id
                for target in node.targets
                for n in ast.walk(target)
                if isinstance(n, ast.Name)
            }
            if names & _CONTRAST_NAMES:
                kept.append(node)
    module = ast.Module(body=kept, type_ignores=[])

    def std_factor(term, sd):
        if term.startswith("swr_x_is_") or term.startswith("is_"):
            return 1.0, "per_category"
        if "reward_history_rcos" in term:
            return 1.0, "per_unit"
        return 1.0, "per_SD"

    rng = np.random.default_rng(1)

    def sessions(df, mod, pop, term, sd):
        return {a: rng.normal(0.0, 1.0, 30) for a in namespace["ANIM"]}

    namespace = {
        "np": np,
        "pd": pd,
        "plt": plt,
        "analyzed_animals": analyzed_animals,
        "animal_median_bootstrap": animal_median_bootstrap,
        "std_factor": std_factor,
        "sessions": sessions,
    }
    exec(compile(module, str(CONTRAST_SCRIPT), "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.usefixtures("default_style")
@pytest.mark.parametrize(
    "figure_function", ["content_arm_figure", "content_patch_figure"]
)
def test_the_contrast_figures_keep_titles_and_x_labels_inside_the_figure(
    figure_function,
):
    """The rate figure's title ran off the right edge and the content figures'
    right-hand x label was cut off, as saved (no ``bbox_inches="tight"``)."""
    import matplotlib.pyplot as plt

    fig = _contrast_plotting_namespace()[figure_function](None, {})
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    figure = fig.bbox
    texts = {}
    for i, ax in enumerate(fig.axes):
        texts[f"axes {i} title"] = ax.title
        texts[f"axes {i} x label"] = ax.xaxis.label
    extents = {name: text.get_window_extent(renderer) for name, text in texts.items()}
    plt.close(fig)

    assert extents
    for name, box in extents.items():
        assert box.x0 >= figure.x0 - 0.5, f"{name} runs off the left edge"
        assert box.x1 <= figure.x1 + 0.5, f"{name} runs off the right edge"
        assert box.y0 >= figure.y0 - 0.5, f"{name} runs off the bottom"
        assert box.y1 <= figure.y1 + 0.5, f"{name} runs off the top"


@pytest.mark.parametrize(("n_separated", "drawn"), [(2, True), (3, False)])
def test_the_contrast_figure_draws_no_term_the_audited_table_refuses(
    n_separated, drawn
):
    """The figure used to apply only the separation filter, so it drew terms the
    audited aggregation refuses for too large an unidentified share."""
    from scripts.figures import plot_swr_contrast_coefs as figure

    n = 10
    term = "swr_x_is_current_arm"
    fits = pd.DataFrame(
        {
            "model": "CS1_current",
            "population": "all",
            "animal": [figure.ANIM[i % len(figure.ANIM)] for i in range(n)],
            f"coef_{term}": np.linspace(0.1, 1.0, n),
            "separated_terms": [""] * (n - n_separated) + [term] * n_separated,
        }
    )

    per_animal = figure.sessions(fits, "CS1_current", "all", term, {})

    assert bool(per_animal) == drawn
    if drawn:
        assert sum(len(v) for v in per_animal.values()) == n - n_separated


# --------------------------------------------------------------------------
# The uncertainty-content figure reads the analysis's animal counts
# --------------------------------------------------------------------------


def _uncertainty_contrasts() -> pd.DataFrame:
    """Q4 - Q1 contrast rows of ``analyze_uncertainty_content``: the overall
    posterior unchosen-well row of each metric among rows of other responses,
    scopes and levels, each with its own counts. The other rows come first, so
    a reader that drops a filter reads one of them."""
    rows = [
        # (metric, response, scope, level, n_animals_positive, n_animals)
        ("conditional_event_share", "hard", "unchosen", "overall", 5, 5),
        ("conditional_event_share", "posterior", "all", "overall", 1, 5),
        ("conditional_event_share", "posterior", "unchosen", "animal", 1, 1),
        ("absolute_rate", "posterior", "unchosen", "overall", 4, 4),
        ("conditional_event_share", "posterior", "unchosen", "overall", 3, 5),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "metric",
            "response",
            "scope",
            "level",
            "n_animals_positive",
            "n_animals",
        ],
    )


def test_the_uncertainty_annotation_counts_the_overall_posterior_row():
    figure = importlib.import_module(
        "scripts.figures.generate_uncertainty_content_figure"
    )
    contrasts = _uncertainty_contrasts()
    assert (
        figure._positive_animals_note(contrasts, "conditional_event_share")
        == "Q4 − Q1 > 0 in 3/5 animals"
    )
    assert (
        figure._positive_animals_note(contrasts, "absolute_rate")
        == "Q4 − Q1 > 0 in 4/4 animals"
    )


def test_the_uncertainty_figure_refuses_contrasts_without_the_animal_counts(tmp_path):
    figure = importlib.import_module(
        "scripts.figures.generate_uncertainty_content_figure"
    )
    for name in (
        "trial_leaf_table.pkl",
        "quartile_profiles.csv",
        "mu_session_coefficients.csv",
        "mu_animal_coefficients.csv",
        "mu_overall_coefficients.csv",
        "horserace_summary.csv",
    ):
        (tmp_path / name).touch()
    (tmp_path / "cohort_audit.json").write_text(
        json.dumps({"arm_standardization_support": "leaf_arms"})
    )
    _uncertainty_contrasts().drop(columns="n_animals_positive").to_csv(
        tmp_path / "quartile_contrasts.csv", index=False
    )
    with pytest.raises(ValueError, match="animals-positive count"):
        figure._load_results(tmp_path)


def test_the_uncertainty_annotation_refuses_a_metric_without_an_overall_row():
    figure = importlib.import_module(
        "scripts.figures.generate_uncertainty_content_figure"
    )
    contrasts = _uncertainty_contrasts()
    contrasts = contrasts[~contrasts["metric"].eq("absolute_rate")]
    with pytest.raises(ValueError, match="no overall posterior row for absolute_rate"):
        figure._positive_animals_note(contrasts, "absolute_rate")


# ---------------------------------------------------------------------------
# Figure 3: what a reader can read off the axes
# ---------------------------------------------------------------------------


def _figure03_events(n: int = 400) -> pd.DataFrame:
    """Events of both kinds, of two animals with two epochs each, whose
    durations pass the duration axis and whose speeds pass the speed axis, as
    the real ones do."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "animal": np.where(np.arange(n) < n // 2, "a", "b"),
            "session_date": "d1",
            "epoch": np.where(np.arange(n) % 4 < 2, "e1", "e2"),
            "is_swr": np.arange(n) % 2 == 0,
            "event_duration_s": np.r_[rng.uniform(0.02, 0.3, n - 2), 0.45, 0.6],
            "spatial_extent_cm": rng.uniform(0, 220, n),
            "map_line_fit_speed_cm_s": np.r_[
                np.zeros(4), rng.lognormal(6, 2, n - 4)
            ].clip(0, 9e4),
        }
    )


def _tick_labels(fig, ax):
    """The drawn x tick labels of an axis, left to right, with their extents."""
    fig.draw_without_rendering()
    labels = [
        label
        for label in ax.get_xticklabels()
        if label.get_visible() and label.get_text()
    ]
    labels.sort(key=lambda label: label.get_window_extent().x0)
    return labels


@pytest.mark.parametrize("key", ["duration", "extent", "speed"])
def test_figure03_histogram_tick_labels_do_not_collide(offline, key):
    """At the panel's printed width, no x tick label runs into the next one."""
    import matplotlib.pyplot as plt

    figure03 = offline("scripts.figures.generate_figure03")
    fig = plt.figure(figsize=(6.5, 4.3))  # as wide as Figure 3
    ax = fig.add_axes([0.1, 0.6, 0.12, 0.2])  # a row-1 panel's size
    figure03.draw_histogram(ax, _figure03_events(), key)
    extents = [label.get_window_extent() for label in _tick_labels(fig, ax)]
    assert len(extents) >= 2
    for left, right in zip(extents[:-1], extents[1:], strict=True):
        assert left.x1 < right.x0
    plt.close(fig)


def test_figure03_histogram_labels_the_ends_that_hold_clipped_events(offline):
    """An end bin that holds the events beyond the axis says so on its tick; an
    end with no such label holds none, and the panel is not drawn if it would."""
    import matplotlib.pyplot as plt

    figure03 = offline("scripts.figures.generate_figure03")
    events = _figure03_events()
    fig, (ax_duration, ax_speed, ax_extent) = plt.subplots(1, 3)
    figure03.draw_histogram(ax_duration, events, "duration")
    assert _tick_labels(fig, ax_duration)[-1].get_text() == "≥400"
    figure03.draw_histogram(ax_speed, events, "speed")
    assert _tick_labels(fig, ax_speed)[-1].get_text() == "≥1500"

    too_wide = events.assign(spatial_extent_cm=300.0)
    with pytest.raises(ValueError, match="beyond the axis, unmarked"):
        figure03.draw_histogram(ax_extent, too_wide, "extent")
    plt.close(fig)


def test_figure03_histogram_marks_each_animal_s_median(offline):
    """Under each kind's median, one tick per animal at the animal's own median
    (``event_statistics.animal_class_medians``), in the kind's color."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba

    from continuum_swr_replay.analysis.event_properties.event_statistics import (
        animal_class_medians,
    )

    figure03 = offline("scripts.figures.generate_figure03")
    events = _figure03_events()
    fig, ax = plt.subplots()
    figure03.draw_histogram(ax, events, "extent")
    expected = animal_class_medians(events, "spatial_extent_cm")
    ticks = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert len(ticks) == 2
    for (_, color), word, drawn in zip(
        EVENT_KINDS.values(), ("non_swr", "swr"), ticks, strict=True
    ):
        x = [segment[0, 0] for segment in drawn.get_segments()]
        np.testing.assert_allclose(x, expected[word])
        np.testing.assert_allclose(drawn.get_colors()[0], to_rgba(color))
    plt.close(fig)


def test_figure03_cumulative_is_the_share_of_events_at_or_below(offline):
    """Panel d's lower axis: each kind's curve is the share of its events at or
    below each speed, so it crosses 50 % at the kind's median and ends short of
    100 % by the share of events beyond the axis; an event without a value
    raises, as in the histogram above it."""
    import matplotlib.pyplot as plt

    figure03 = offline("scripts.figures.generate_figure03")
    events = _figure03_events(n=2400)
    column, _, _, edges, _ = figure03.HISTOGRAMS["speed"]
    fig, ax = plt.subplots()
    figure03.draw_cumulative(ax, events, "speed")
    curves = [line for line in ax.lines if len(line.get_xdata()) > 2]
    assert len(curves) == 2
    for is_swr, curve in zip(EVENT_KINDS, curves, strict=True):
        speed, share = curve.get_xdata(), curve.get_ydata()
        values = events.loc[events["is_swr"] == is_swr, column].to_numpy()
        assert (np.diff(share) >= 0).all()
        assert share[-1] == pytest.approx(100 * (values <= edges[-1]).mean())
        assert share[-1] < 100  # some events lie beyond the axis
        median = np.median(values)
        assert share[speed <= median][-1] <= 50 <= share[speed >= median][0]
    assert ax.get_xlim() == (edges[0], edges[-1])

    missing = events.assign(
        map_line_fit_speed_cm_s=events[column].where(events.index > 0)
    )
    with pytest.raises(ValueError, match="an event has no value"):
        figure03.draw_cumulative(ax, missing, "speed")
    plt.close(fig)


def test_figure03_histograms_refuse_an_event_without_a_value(offline):
    """A histogram is not drawn from fewer events than the caption counts:
    an event without a value raises."""
    import matplotlib.pyplot as plt

    figure03 = offline("scripts.figures.generate_figure03")
    events = _figure03_events(n=2400)
    fig, ax = plt.subplots()
    missing = events.assign(
        spatial_extent_cm=events["spatial_extent_cm"].where(events.index > 0)
    )
    with pytest.raises(ValueError, match="an event has no value"):
        figure03.draw_histogram(ax, missing, "extent")
    plt.close(fig)


def _spider_track():
    """The task's track: a center (9), three patch junctions (6, 7, 8) and six
    wells (0-5), at one epoch's positions (cm); arms 0-5 are the leaf arms, 6-8
    the trunk arms. Returns the graph and its arms in drawing order."""
    import networkx as nx

    positions = {
        0: (177.0, 45.1), 1: (223.7, 122.3), 2: (181.7, 202.5), 3: (87.9, 204.2),
        4: (40.9, 126.5), 5: (86.2, 45.1), 6: (179.6, 98.7), 7: (135.4, 178.0),
        8: (86.5, 99.6), 9: (134.6, 124.8),
    }  # fmt: skip
    arms = {0: (6, 0), 1: (6, 1), 2: (7, 2), 3: (7, 3), 4: (8, 4), 5: (8, 5),
            6: (9, 6), 7: (9, 7), 8: (9, 8)}  # fmt: skip
    graph = nx.Graph()
    for node, position in positions.items():
        graph.add_node(node, pos=position)
    for arm, (first, second) in arms.items():
        graph.add_edge(first, second, edge_id=arm)
    return graph, [arms[arm] for arm in (6, 0, 1, 7, 2, 3, 8, 4, 5)]


def test_figure04_content_track_bands_meet_at_a_junction_without_overlapping(offline):
    """Where three arms meet, each arm's band ends on the lines halfway to its
    neighbors: every point of the track lies in exactly one segment's band, at
    the junctions as along the arms, and no segment is left without a band."""
    from matplotlib.path import Path

    from continuum_swr_replay.visualization import (
        content_along_arms_panels as figure03,
    )

    graph, edge_order = _spider_track()
    values = pd.Series(
        0.0,
        index=pd.MultiIndex.from_product([range(9), range(figure03.N_SEGMENTS)]),
    )
    polygons, shown = figure03.track_bands(graph, edge_order, values)
    assert len(polygons) == len(shown) == 9 * figure03.N_SEGMENTS
    assert all(len(polygon) >= 3 for polygon in polygons)

    half = figure03.ARM_HALF_WIDTH_CM
    rng = np.random.default_rng(0)
    # points around every junction and the center, and over the whole track
    near = np.concatenate(
        [
            np.asarray(graph.nodes[node]["pos"]) + rng.uniform(-25, 25, (2000, 2))
            for node in (6, 7, 8, 9)
        ]
    )
    points = np.concatenate([near, rng.uniform((20, 30), (245, 220), (6000, 2))])
    in_band = np.zeros(len(points), dtype=bool)
    for first, second in edge_order:
        start = np.asarray(graph.nodes[first]["pos"])
        along = np.asarray(graph.nodes[second]["pos"]) - start
        length = np.hypot(*along)
        offset = points - start
        forward = offset @ along / length
        sideways = np.abs(offset @ np.array([-along[1], along[0]]) / length)
        in_band |= (forward >= 0) & (forward <= length) & (sideways <= half)
    n_holding = sum(Path(polygon).contains_points(points) for polygon in polygons)
    assert in_band.sum() > 3000
    assert (n_holding[in_band] == 1).all()
    assert (n_holding[~in_band] == 0).all()


def test_figure04_content_density_tracks_draw_each_kind_against_even(offline):
    """Figure 4a: one track per kind, each segment colored by the kind's density
    against even content, on a scale that saturates and says so at its ends."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    from continuum_swr_replay.visualization import (
        content_along_arms_panels as figure03,
    )

    graph, edge_order = _spider_track()
    index = pd.MultiIndex.from_product(
        [[False, True], range(9), range(figure03.N_SEGMENTS)],
        names=["is_swr", "arm", "segment"],
    )
    against_even = pd.Series(np.linspace(-3, 3, len(index)), index=index)
    against_even[(False, 6, 0)] = -np.inf  # a segment without content
    fig, axes = plt.subplots(1, 2)
    figure03.draw_density_tracks(axes, graph, edge_order, against_even)
    limit = figure03.DENSITY_LIMIT_LOG2
    for ax, (is_swr, (name, _)) in zip(axes, EVENT_KINDS.items(), strict=True):
        assert ax.get_title() == name
        (bands,) = [c for c in ax.collections if isinstance(c, PolyCollection)]
        _, values = figure03.track_bands(graph, edge_order, against_even.loc[is_swr])
        np.testing.assert_allclose(bands.get_array(), np.clip(values, -limit, limit))
        assert np.isfinite(bands.get_array()).all()
    bars = [ax for ax in fig.axes if ax not in list(axes)]
    assert len(bars) == 2
    for bar in bars:
        assert [t.get_text() for t in bar.get_xticklabels()] == ["≤¼×", "even", "≥4×"]
    plt.close(fig)


def test_figure04_content_track_map_names_the_center_a_junction_and_a_well(offline):
    """The profile's axis runs from the center to a junction to a well; the
    track map says where those are. Each name belongs to a node of its sort and
    sits beside it, with no line to it; at the map's printed size no name lies
    over a band or over another name."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.path import Path

    from continuum_swr_replay.visualization import (
        content_along_arms_panels as figure03,
    )
    from continuum_swr_replay.visualization.publication_style import overlapping_texts

    graph, edge_order = _spider_track()
    values = pd.Series(
        0.0,
        index=pd.MultiIndex.from_product([range(9), range(figure03.N_SEGMENTS)]),
    )
    polygons, _ = figure03.track_bands(graph, edge_order, values)
    fig = plt.figure(figsize=(6.5, 4.3), layout="none")
    ax = fig.add_axes([0.08, 0.15, 0.17, 0.33])  # one map, at its size in the figure
    ax.add_collection(PolyCollection(polygons))
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    figure03.label_track(ax, graph)

    named = {text.get_text(): text for text in ax.texts}
    assert sorted(named) == ["center", "junction", "well"]
    position = {node: np.asarray(graph.nodes[node]["pos"]) for node in graph}
    np.testing.assert_allclose(named["center"].xy, position[9])
    assert any(np.allclose(named["junction"].xy, position[n]) for n in (6, 7, 8))
    assert any(np.allclose(named["well"].xy, position[n]) for n in range(6))
    assert all(text.arrow_patch is None for text in named.values())

    fig.draw_without_rendering()
    bands = [Path(ax.transData.transform(polygon)) for polygon in polygons]
    for text in named.values():
        box = text.get_window_extent()
        outline = Path(
            [(box.x0, box.y0), (box.x1, box.y0), (box.x1, box.y1), (box.x0, box.y1)]
        )
        assert not any(outline.intersects_path(band, filled=True) for band in bands)
        # and beside its node: within two band widths of it
        node = ax.transData.transform(text.xy)
        nearest = np.hypot(
            np.clip(node[0], box.x0, box.x1) - node[0],
            np.clip(node[1], box.y0, box.y1) - node[1],
        )
        two_widths = 4 * figure03.ARM_HALF_WIDTH_CM
        assert nearest <= np.hypot(
            *(ax.transData.transform((two_widths, 0)) - ax.transData.transform((0, 0)))
        )
    assert overlapping_texts(fig) == []
    plt.close(fig)


def test_figure04_content_profiles_carry_the_even_content_line(offline):
    """Figure 4b draws what content spread evenly over the track would give: one
    density across both halves, labeled, and its share at a well beside the two
    kinds' shares."""
    import matplotlib.pyplot as plt

    from continuum_swr_replay.visualization import (
        content_along_arms_panels as figure03,
    )

    index = pd.MultiIndex.from_product(
        [[False, True], ["trunk", "leaf"], range(figure03.N_SEGMENTS)],
        names=["is_swr", "arm_type", "segment"],
    )
    profiles = pd.DataFrame({"density_per_cm": 0.003}, index=index)
    shares = pd.DataFrame({"at_well": [0.5, 0.2]}, index=[False, True])
    even = {
        "density_per_cm": 0.002,
        "at_well_fraction": 0.25,
        "leaf_arm_fraction": 0.4,
        "trunk_arm_fraction": 0.3,
    }
    fig, ax = plt.subplots()
    figure03.draw_profiles(ax, profiles, shares, even)
    # the zones 20 cm from the center, from a patch junction and from a well
    zones = [patch for patch in ax.patches if patch.get_gid() == "zone"]
    spans = [(round(p.get_x(), 6), round(p.get_x() + p.get_width(), 6)) for p in zones]
    assert spans == [(0, 0.3), (0.7, 1.4), (1.6, 2.0)]
    (line,) = [line for line in ax.lines if line.get_gid() == "even"]
    np.testing.assert_allclose(line.get_ydata(), 0.2)  # % per cm
    texts = [text.get_text() for text in ax.texts]
    assert "even" in texts
    assert "even: 25%" in texts
    assert not [line for line in ax.lines if line.get_gid() == "animal"]
    # with each animal's profiles: a thin line per animal, kind and arm type
    animals = pd.concat(
        dict.fromkeys(("a", "b", "c"), profiles), names=["animal"]
    ).reorder_levels(["is_swr", "animal", "arm_type", "segment"])
    figure03.draw_profiles(ax, profiles, shares, even, animals)
    thin = [line for line in ax.lines if line.get_gid() == "animal"]
    assert len(thin) == 3 * 2 * 2
    np.testing.assert_allclose(thin[0].get_ydata(), 0.3)
    plt.close(fig)


def test_figure03_draws_eight_panels(offline):
    """Figure 3 is a to h (the single event, a to d; when the events occur in
    a visit, e to g: the lead's regrouping of 2026-12-04; h, the held-out
    gains of the terms the text tests), and the script's letters are the
    question list's. Where the content lies is Figure 4's."""
    from continuum_swr_replay.reported.questions import FIGURES

    figure03 = offline("scripts.figures.generate_figure03")
    assert "".join(figure03.LETTER_ROWS) == FIGURES["3"].panels == "abcdefgh"
    # a, e and g share the left column; the others are placed by their rows
    assert figure03.LETTER_COLUMNS == ("aeg",)
    assert not hasattr(figure03, "draw_content_distance")
    assert hasattr(figure03, "draw_histogram")


def test_the_gamma_panels_draw_each_kind_s_trace_and_the_two_levels(offline):
    """The supplement's gamma panels: per band, each kind's median trace
    around event starts in the kind's color over its quartile band, and the
    band's quiet-rest and running levels as dashed lines."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    figure = offline("scripts.figures.generate_supp_figure03")
    time = np.array([-0.002, 0.0, 0.002])
    curves, levels = {}, {}
    for k, (band, _) in enumerate(figure.SIGNALS):
        curves[f"{band}_z"] = {"time": time}
        for j, kind in enumerate(figure.WINDOW_KINDS):
            for i, label in enumerate(("q25", "median", "q75")):
                curves[f"{band}_z"][f"{kind}_{label}"] = np.full(3, k + j + 0.1 * i)
        levels[band] = {"rest": -1.0 - k, "running": 3.0 + k}
    levels = pd.DataFrame(levels).T

    fig, axes = plt.subplots(1, 2)
    figure.draw_gamma(axes, curves, levels)
    assert [ax.get_title() for ax in axes] == [
        "Slow gamma (25–55 Hz)",
        "Fast gamma (65–100 Hz)",
    ]
    for k, ax in enumerate(axes):
        traces = [line for line in ax.lines if len(line.get_xdata()) == 3]
        assert len(traces) == 2 and len(ax.collections) == 2
        for (kind, is_swr), line in zip(
            figure.WINDOW_KINDS.items(), traces, strict=True
        ):
            band = figure.SIGNALS[k][0]
            np.testing.assert_allclose(line.get_xdata(), [-2.0, 0.0, 2.0])
            np.testing.assert_allclose(
                line.get_ydata(), curves[f"{band}_z"][f"{kind}_median"]
            )
            assert to_rgba(line.get_color()) == to_rgba(EVENT_KINDS[is_swr][1])
        dashed = sorted(
            line.get_ydata()[0] for line in ax.lines if line.get_linestyle() == "--"
        )
        assert dashed == [-1.0 - k, 3.0 + k]
    plt.close(fig)


@pytest.mark.parametrize(
    ("module", "read", "reader"),
    [
        ("scripts.figures.generate_figure03", "read_inputs", "with_event_speed"),
        (
            "scripts.figures.generate_figure04",
            "read_event_inputs",
            "content_mass_along_arms",
        ),
        ("scripts.figures.generate_supp_figure03", "read_inputs", "with_event_speed"),
    ],
)
def test_figure03_and_the_gamma_figure_read_the_events_that_start_in_a_visit(
    offline, monkeypatch, module, read, reader
):
    """An event between two visits is in the table and in no panel: the first
    function given the events sees only those that start inside a visit."""
    figure = offline(module)
    outside = figure02_events().iloc[[3]].assign(visit_context="after_visit_at_well")
    table = pd.concat([figure02_events(), outside], ignore_index=True)
    seen = []

    class Read(Exception):
        pass

    def stop(events, *args):
        seen.append(events)
        raise Read

    monkeypatch.setattr(figure, "read_swr_table", lambda path: table)
    monkeypatch.setattr(figure, reader, stop)
    # the register analyzes the table's epochs, and each holds a file
    from continuum_swr_replay.analysis.event_definition.swr_source import (
        event_epoch_ids,
    )
    from continuum_swr_replay.data_loaders import epoch_register

    epochs = sorted(set(event_epoch_ids(table)))
    monkeypatch.setattr(epoch_register, "analyzed_epoch_ids", lambda: epochs)
    monkeypatch.setattr(
        figure,
        "analyzed_epoch_files",
        lambda folder, pattern="*.parquet", draft=False: dict.fromkeys(epochs, folder),
    )
    # (the stored runs' staleness is tested with each figure)
    monkeypatch.setattr(figure, "output_staleness", lambda *args, **kwargs: None)
    monkeypatch.setattr(figure, "sha256_file", lambda path: "0" * 64)
    with pytest.raises(Read):
        getattr(figure, read)()
    assert len(seen[0]) == len(table) - 1
    assert set(seen[0]["visit_context"]) == {"in_visit"}


@pytest.mark.parametrize("problem", ["subset", "session_cache"])
def test_the_gamma_levels_refuse_a_reference_not_made_over_the_subset(
    offline, monkeypatch, tmp_path, problem
):
    """Quiet rest is the rest inside a well visit: a gamma reference whose
    manifest records another subset, or none, or another session cache's
    visits than the current one, is refused."""
    import dataclasses

    from continuum_swr_replay.analysis.event_definition.cohort_selection import (
        ANALYZED_SUBSET,
    )
    from continuum_swr_replay.analysis.event_tables import prepare_data
    from tests.support._analyzed_epochs import analyze

    figure = offline("scripts.figures.generate_supp_figure03")
    analyze(monkeypatch, ["e"])
    monkeypatch.setattr(prepare_data, "SESSION_CACHE_DIR", tmp_path / "cache")
    entry = prepare_data.behavioral_context_cache_path({"session_id": "e"})
    entry.parent.mkdir(parents=True)
    entry.write_bytes(b"the visits")
    current = prepare_data.session_cache_record(["e"])
    folder = tmp_path / "event_gamma"
    folder.mkdir()
    inputs = dataclasses.replace(figure.default_inputs(), event_gamma=folder)
    pd.DataFrame({"epoch_id": ["e"]}).to_parquet(folder / "reference.parquet")
    monkeypatch.setattr(figure, "reference_medians", lambda table, signals: table)

    def record(**manifest):
        (folder / "manifest.json").write_text(json.dumps(manifest))

    manifest = {"subset": ANALYZED_SUBSET, "session_cache": current}
    record(**{k: v for k, v in manifest.items() if k != problem})
    note = "was not made over" if problem == "subset" else "records no session-cache"
    with pytest.raises(ValueError, match=f"event_gamma.* {note}"):
        figure.read_gamma_levels(inputs)
    # a draft accepts it and says why it is stale
    levels, stale = figure.read_gamma_levels(inputs, draft=True)
    assert levels["epoch_id"].tolist() == ["e"]
    assert len(stale) == 1 and note in stale[0]
    record(**manifest)
    levels, stale = figure.read_gamma_levels(inputs)
    assert levels["epoch_id"].tolist() == ["e"] and stale == []
    # a cache refreshed since the reference was made is refused too
    entry.write_bytes(b"other visits")
    with pytest.raises(ValueError, match="other well visits than the current"):
        figure.read_gamma_levels(inputs)


def _distance() -> pd.DataFrame:
    """``content_distance_distribution`` of the distance test's events."""
    from continuum_swr_replay.analysis.event_properties.event_statistics import (
        content_distance_distribution,
    )
    from tests.analysis.event_properties.test_event_statistics import (
        _distance_events,
    )

    return content_distance_distribution(_distance_events())


def test_the_figure04_distance_panel_draws_the_content_distance_of_each_class(
    offline,
):
    """Figure 4c: for each class, the percent of events within each distance (the bins
    summed), a thin line per animal and their mean in bold, in the class's
    color, on a log x axis; dotted lines at 20 cm and 100 cm; the classes
    named in their colors; a y axis from 0 to 100."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    from continuum_swr_replay.visualization import (
        content_along_arms_panels as figure,
    )
    from continuum_swr_replay.visualization import heldout_gain_panels as panels

    distribution = _distance()
    fig, ax = plt.subplots()
    figure.draw_content_distance(ax, distribution)
    n_bins = len(figure.DISTANCE_BIN_EDGES_CM) - 1
    curves = [line for line in ax.lines if len(line.get_xdata()) == n_bins]
    assert len(curves) == 2 * (2 + 1)  # two animals and their mean, per class
    for group, color in panels.GROUP_COLORS.items():
        mine = [c for c in curves if to_rgba(c.get_color()) == to_rgba(color)]
        mean = max(mine, key=lambda c: c.get_linewidth())
        within = (
            distribution[distribution["group"] == group]
            .pivot(index="bin_high", columns="animal", values="percent")
            .cumsum()
        )
        np.testing.assert_allclose(mean.get_xdata(), within.index.to_numpy())
        np.testing.assert_allclose(mean.get_ydata(), within.mean(axis=1).to_numpy())
        assert (np.diff(mean.get_ydata()) >= 0).all()
    assert ax.get_xscale() == "log"
    assert ax.get_ylim() == (0, 100)
    cuts = [line.get_xdata()[0] for line in ax.lines if line.get_linestyle() == ":"]
    assert cuts == [20.0, 100.0]
    assert {"No SWR", "SWR"} <= {t.get_text() for t in ax.texts}
    plt.close(fig)


def test_supp_figure03_draws_the_shares_at_a_remote_and_at_the_own_well(offline):
    """Panel d: per place, each animal's no-SWR and SWR share joined by a line,
    dots in the kinds' colors, and the animals' mean as a bar."""
    import matplotlib.pyplot as plt

    figure = offline("scripts.figures.generate_supp_figure03")
    index = pd.MultiIndex.from_product(
        [[False, True], ["a", "b", "c"]], names=["is_swr", "animal"]
    )
    shares = pd.DataFrame(
        {
            "remote_well": [0.4, 0.3, 0.5, 0.2, 0.1, 0.3],
            "own_well": [0.1, 0.1, 0.1, 0.05, 0.05, 0.05],
        },
        index=index,
    )
    fig, ax = plt.subplots()
    figure.draw_well_shares(ax, shares)
    joined = [line for line in ax.lines if len(line.get_xdata()) == 2]
    # three animals and two mean bars, per place
    assert len(joined) == 2 * (3 + 2)
    means = sorted(
        round(float(line.get_ydata()[0]), 6)
        for line in joined
        if line.get_linewidth() == 1.5
    )
    assert means == [5.0, 10.0, 20.0, 40.0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["remote well", "own well"]
    # with the intervals: one line per place and kind, from low to high
    intervals = pd.DataFrame(
        {"ci_low": 0.1, "ci_high": 0.6},
        index=pd.MultiIndex.from_product(
            [["non_swr", "swr"], ["remote_well", "own_well"]], names=["group", "place"]
        ),
    )
    figure.draw_well_shares(ax, shares, intervals)
    drawn = [line for line in ax.lines if line.get_gid() == "interval"]
    assert len(drawn) == 4
    np.testing.assert_allclose(drawn[0].get_ydata(), [10.0, 60.0])
    plt.close(fig)


def test_supp_figure03_draws_the_remote_well_share_by_extent(offline):
    """Panel e: per kind a thin line per animal and their mean in bold, over
    the extent classes; a class an animal has no event in leaves a gap."""
    import matplotlib.pyplot as plt

    figure = offline("scripts.figures.generate_supp_figure03")
    rows = [
        (is_swr, animal, k, 0.1 * (k + 1) + 0.1 * (animal == "b"))
        for is_swr in (False, True)
        for animal in ("a", "b")
        for k in range(5)
        if not (animal == "b" and k == 4)
    ]
    by_extent = pd.DataFrame(
        rows, columns=["is_swr", "animal", "extent_class", "remote_well"]
    ).set_index(["is_swr", "animal", "extent_class"])
    fig, ax = plt.subplots()
    figure.draw_remote_well_by_extent(ax, by_extent)
    bold = [line for line in ax.lines if line.get_linewidth() == 1.2]
    assert len(bold) == 2 and len(ax.lines) == 2 * (2 + 1)
    np.testing.assert_allclose(bold[0].get_ydata(), [15, 25, 35, 45, 50])
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["<10", "10–20", "20–50", "50–100", "≥100"]
    plt.close(fig)


def test_supp_figure03_draws_how_many_wells_an_event_represents(offline):
    """Panel f: per class (none, one, two or more) a bar per kind at the
    animals' mean, in the kind's color, with a dot per animal."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    from continuum_swr_replay.visualization.palettes import EVENT_KINDS

    figure = offline("scripts.figures.generate_supp_figure03")
    index = pd.MultiIndex.from_product(
        [[False, True], ["a", "b"]], names=["is_swr", "animal"]
    )
    shares = pd.DataFrame(
        {
            "none": [0.4, 0.5, 0.6, 0.7],
            "one": [0.5, 0.45, 0.35, 0.28],
            "two or more": [0.1, 0.05, 0.05, 0.02],
        },
        index=index,
    )
    fig, ax = plt.subplots()
    figure.draw_class_bars(ax, shares, *figure.CLASS_PANELS["d"][1:])
    heights = [round(bar.get_height(), 6) for bar in ax.patches]
    assert heights == [45.0, 47.5, 7.5, 65.0, 31.5, 3.5]
    colors = {to_rgba(bar.get_facecolor()) for bar in ax.patches[:3]}
    assert colors == {to_rgba(EVENT_KINDS[False][1])}
    assert sum(len(c.get_offsets()) for c in ax.collections) == 2 * 3 * 2
    assert ax.get_ylim() == (0, 100)
    plt.close(fig)


def test_supp_figure03_examples_are_checked_against_the_event_table(offline):
    """Panel a's examples: three events with no SWR, then three with one, each
    titled with its kind and duration and drawn over its own start and end; an
    example missing from the table, or of the other kind, is refused."""
    figure = offline("scripts.figures.generate_supp_figure03")
    ids = [*figure.EXAMPLES[False], *figure.EXAMPLES[True]]
    events = pd.DataFrame(
        {
            "event_id": ids,
            "is_swr": [False] * 3 + [True] * 3,
            "event_start_s": np.arange(6, dtype=float),
            "event_duration_s": 0.05 + 0.01 * np.arange(6),
        }
    )
    events["event_end_s"] = events["event_start_s"] + events["event_duration_s"]
    windows = figure.example_windows(events)
    assert list(windows) == [
        "No SWR, 50 ms", "No SWR, 60 ms", "No SWR, 70 ms",
        "SWR, 80 ms", "SWR, 90 ms", "SWR, 100 ms",
    ]  # fmt: skip
    assert windows["SWR, 80 ms"] == (3.0, 3.08)
    with pytest.raises(AssertionError, match="matches 0 rows"):
        figure.example_windows(events.iloc[1:])
    with pytest.raises(AssertionError, match="not of its kind"):
        figure.example_windows(events.assign(is_swr=True))


@pytest.mark.parametrize(
    ("panel", "classes", "groups"),
    [
        (
            "e",
            (
                "own_patch_wells",
                "own_patch_elsewhere",
                "other_patch_wells",
                "other_patch_elsewhere",
            ),
            ["own patch", "other patches"],
        ),
        ("f", ("one", "two", "three"), []),
        (
            "g",
            (
                "starts_near_animal",
                "ends_near_animal",
                "starts_at_remote_well",
                "ends_at_remote_well",
            ),
            ["near the animal", "at a remote well"],
        ),
    ],
)
def test_supp_figure03_class_panels_draw_a_bar_per_class_and_kind(
    offline, panel, classes, groups
):
    """Panels e, f and g: per class a bar per kind at the animals' mean, with a
    dot per animal, the classes named under the axis and, where the classes
    are two groups, the groups named under them."""
    import matplotlib.pyplot as plt

    figure = offline("scripts.figures.generate_supp_figure03")
    index = pd.MultiIndex.from_product(
        [[False, True], ["a", "b"]], names=["is_swr", "animal"]
    )
    values = np.linspace(0.1, 0.4, 4)
    shares = pd.DataFrame(
        {name: values + 0.1 * k for k, name in enumerate(classes)}, index=index
    )
    labels = figure.CLASS_PANELS[panel][1]
    fig, ax = plt.subplots()
    figure.draw_class_bars(ax, shares, *figure.CLASS_PANELS[panel][1:])
    assert [t.get_text() for t in ax.texts] == groups
    assert len(ax.patches) == 2 * len(classes)
    assert ax.patches[0].get_height() == pytest.approx(100 * values[:2].mean())
    assert [t.get_text() for t in ax.get_xticklabels()] == labels
    assert sum(len(c.get_offsets()) for c in ax.collections) == 2 * 2 * len(classes)
    plt.close(fig)


def test_figure03_histograms_are_the_mean_of_the_animals_distributions(offline):
    """Animal a has one epoch with 9 no-SWR events at 10 ms and 1 at 30 ms;
    animal b one epoch with 1 event at 30 ms. Pooled, 82 % lie in the first
    bin; each animal weighing the same, (90 + 0) / 2 = 45 %."""
    figure = offline("scripts.figures.generate_figure03")
    events = pd.DataFrame(
        {
            "animal": ["a"] * 11 + ["b"] * 2,
            "session_date": "d",
            "epoch": "e",
            "is_swr": [False] * 10 + [True] + [False, True],
            "duration": [10.0] * 9 + [30.0, 10.0, 30.0, 30.0],
        }
    )
    percent = figure._mean_percent(events, "duration", [0.0, 20.0, 40.0])
    assert percent["No SWR"].tolist() == pytest.approx([45.0, 55.0])
    assert percent["SWR"].tolist() == pytest.approx([50.0, 50.0])
