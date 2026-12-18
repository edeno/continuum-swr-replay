"""One record of the analysis rules, kept by every stored output, and the one
comparison of a stored record with the rules now.

The rules that decide which events, stops and time an analysis covers are
recorded once, under the key ``rules`` of every stored output (a canonical
table's ``attrs``, a per-epoch run's manifest, the analysis-only intervals
run's manifest, a series plan, cohort and fit header), and checked by
:func:`rules_staleness` (``docs/design/2026-12-10-rules-record.md``):

- the code-level facts: :data:`RULES_FORMAT` (bumped by hand when a rule's
  meaning changes with no value), the visit's end
  (``session_cache.VISIT_END``), the turned-around rule's constants the
  session cache entries were made with (``visit_end_rules``,
  ``visit_rules.visit_end_rule_constants``, copied from the entries an output
  read), the pinned run of analysis-only intervals
  (``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``), the rules that run was
  made with (``intervals_rules``, copied from its manifest), a digest of its
  epochs' interval files (``intervals_files``: the run made again under its id
  gives another) and how far each
  reason's intervals are widened when they are read (``exclusion_reach_s``,
  ``analysis_exclusions.REACH_S``; the run stores them unwidened, so its own
  record does not hold it);
- with ``selects=True``, the selection (``selection``): the well-visit labels
  analyzed (``analysis.constants.STARTS_IN_WELL_VISIT``), the active analysis
  exclusions (``analysis_exclusions.DEFAULT_ACTIVE_REASONS``), those whose events
  stay in the event history (``analysis_exclusions.KEPT_IN_HISTORY_REASONS``), the cap on the
  time since arrival (``analysis.constants.VISIT_TIME_CAP_S``) and the range
  of the arrival clock (``analysis.constants.ARRIVAL_RANGE_S``), each the
  paper's default unless a run's settings give another.

Every fact is read when called. A new code-level rule is one line in
:func:`analysis_rules` and one entry of :data:`RULE_SOURCES`; a new run-level
rule is also a field of the series' settings. No writer or reader changes.
``tests/repository/test_rule_record.py`` guards it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from continuum_swr_replay import pinned_runs, session_cache
from continuum_swr_replay.analysis import constants
from continuum_swr_replay.analysis.event_definition import (
    analysis_exclusions,
    noise_rules,
    visit_rules,
)
from continuum_swr_replay.data_loaders import tracking
from continuum_swr_replay.paths import analysis_only_intervals_root
from continuum_swr_replay.runs import io as runs_io
from continuum_swr_replay.runs.io import json_ready

__all__ = [
    "RULES",
    "RULES_FORMAT",
    "RULE_SOURCES",
    "analysis_rules",
    "intervals_run_rules",
    "intervals_run_settings",
    "intervals_run_staleness",
    "rules_staleness",
    "selection_disagreement",
]

RULES = "rules"
"""The key of the record in every stored output."""

RULES_FORMAT = 1
"""The record's format: bumped by hand when a rule's meaning changes and no
recorded value does, so every output made before reads as stale."""

PINNED = object()
"""The default of :func:`analysis_rules`' ``intervals_run``: the pinned run,
read now."""

_VISIT_RULE_CONSTANTS = (
    "EXCURSION_DISTANCE_CM",
    "EXCURSION_MIN_DURATION_S",
    "EXCURSION_RETURN_RADIUS_CM",
    "HEAD_AT_PORT_MAX_CM",
    "LOST_AT_POKE_MIN_HEAD_DISTANCE_CM",
    "LOST_STRETCH_MIN_DURATION_S",
    "LOST_STRETCH_MIN_DISPLACEMENT_CM",
    "CAMERA_GAP_MIN_S",
    "DLC_LIKELIHOOD_THRESHOLD",
)
"""The rule constants of ``visit_rules`` that act when the analysis-only
intervals are made (the turned-around rule's act when the session cache is
built: ``visit_rules.VISIT_END_RULE_CONSTANTS``)."""

_TRACKING_CONSTANTS = {
    "max_led_separation_cm": "tracking.MAX_LED_SEPARATION_CM",
    "max_led_speed_cm_s": "tracking.MAX_LED_SPEED_CM_S",
    "led_speed_smoothing_s": "tracking.LED_SPEED_SMOOTHING_S",
    "tracking_margin_s": "analysis_exclusions.TRACKING_MARGIN_S",
}

RULE_SOURCES: dict[str, str] = {
    "format": "analysis_rules.RULES_FORMAT",
    "visit_end": "session_cache.VISIT_END",
    **{
        f"visit_end_rules.{name.lower()}": f"visit_rules.{name}"
        for name in visit_rules.VISIT_END_RULE_CONSTANTS
    },
    "intervals_run": "pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN",
    "intervals_files": "pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN",
    **{
        f"intervals_rules.visit_rules.{name.lower()}": f"visit_rules.{name}"
        for name in _VISIT_RULE_CONSTANTS
    },
    **{
        f"intervals_rules.noise_rules.{name.lower()}": f"noise_rules.{name}"
        for name in noise_rules.NOISE_CONSTANT_NAMES
    },
    **{
        f"intervals_rules.tracking.{key}": source
        for key, source in _TRACKING_CONSTANTS.items()
    },
    "intervals_rules.artifact_run": "pinned_runs.ARTIFACT_INTERVALS_RUN",
    **{
        f"exclusion_reach_s.{reason}": "analysis_exclusions.REACH_S"
        for reason in analysis_exclusions.REASONS
    },
    "selection.visit_contexts": "analysis.constants.STARTS_IN_WELL_VISIT",
    "selection.active_reasons": "analysis_exclusions.DEFAULT_ACTIVE_REASONS",
    "selection.kept_in_history": "analysis_exclusions.KEPT_IN_HISTORY_REASONS",
    "selection.visit_time_cap_s": "analysis.constants.VISIT_TIME_CAP_S",
    "selection.arrival_range_s": "analysis.constants.ARRIVAL_RANGE_S",
}
"""Each leaf of the record (by its dotted key) and the constant it is read
from (``module.NAME``), for the comparison's messages. The leaves under
``intervals_rules`` are copied from the pinned run's manifest; their constants
are the ones that run was made with (:func:`intervals_run_rules`)."""

SETTING_OF_SELECTION: dict[str, str] = {
    "active_reasons": "analysis_exclusions",
    "visit_time_cap_s": "visit_time_cap_s",
    "arrival_range_s": "arrival_range_s",
}
"""Each leaf of ``selection`` that a run's settings give, and the setting's
name (a field of ``replay_models.series_form.VisitRateSettings``)."""


def _plain(value: Any) -> Any:
    """``value`` in the types a JSON file reads back as."""
    return json.loads(json.dumps(json_ready(value)))


def intervals_run_settings() -> dict[str, Any]:
    """The rule constants a run of analysis-only intervals is made with, as
    JSON types: the ``visit_rules`` constants of its intervals, the
    ``noise_rules`` constants, the tracking rule's and the artifact run that
    masks its input. Read when called."""
    settings: dict[str, Any] = _plain(
        {
            "visit_rules": {
                name.lower(): getattr(visit_rules, name)
                for name in _VISIT_RULE_CONSTANTS
            },
            "noise_rules": noise_rules.noise_rule_constants(),
            "tracking": {
                "max_led_separation_cm": tracking.MAX_LED_SEPARATION_CM,
                "max_led_speed_cm_s": tracking.MAX_LED_SPEED_CM_S,
                "led_speed_smoothing_s": tracking.LED_SPEED_SMOOTHING_S,
                "tracking_margin_s": analysis_exclusions.TRACKING_MARGIN_S,
            },
            "artifact_run": pinned_runs.ARTIFACT_INTERVALS_RUN,
        }
    )
    return settings


def _pinned_intervals(run: str | None) -> dict[str, Any]:
    """What the record keeps of the run ``run``, from its manifest:
    ``intervals_rules`` (its record's) and ``intervals_files``, one digest of
    each epoch's status and interval file (its recorded sha256, which
    ``analysis_exclusions.read_epoch_intervals`` checks the file against).
    Both None for no run; a run that cannot be read or records no rules gives
    the text that says so (it then differs from any record)."""
    if run is None:
        return {"intervals_rules": None, "intervals_files": None}
    run_dir = analysis_only_intervals_root() / run
    try:
        manifest = runs_io.read_manifest(run_dir, names_folder=True)
    except ValueError as error:
        unread = f"the run {run} cannot be read ({error})"
        return {"intervals_rules": unread, "intervals_files": unread}
    record = manifest.get(RULES)
    files = {
        epoch_id: [
            entry.get("status"),
            (entry.get("outputs") or {})
            .get(analysis_exclusions.OUTPUT_KEY, {})
            .get("sha256"),
        ]
        for epoch_id, entry in manifest["epochs"].items()
    }
    return {
        "intervals_rules": record.get("intervals_rules")
        if isinstance(record, Mapping)
        else f"the run {run} records no rules",
        "intervals_files": hashlib.sha256(
            json.dumps(files, sort_keys=True).encode()
        ).hexdigest(),
    }


def _visit_end_rules(visits_of: Iterable[str] | None, cache_dir: Path | None) -> Any:
    """The turned-around rule's constants: the code's
    (``visit_rules.visit_end_rule_constants``), or, with ``visits_of``, those
    the session cache entries of these epochs were made with
    (``session_cache.entries_visit_end_rules``)."""
    if visits_of is None:
        return _plain(visit_rules.visit_end_rule_constants())
    return session_cache.entries_visit_end_rules(visits_of, cache_dir=cache_dir)


def _settings_mapping(settings: Any) -> Mapping[str, Any]:
    if settings is None:
        return {}
    if dataclasses.is_dataclass(settings) and not isinstance(settings, type):
        return {f.name: getattr(settings, f.name) for f in dataclasses.fields(settings)}
    return settings


def analysis_rules(
    settings: Any = None,
    *,
    selects: bool = True,
    intervals_run: Any = PINNED,
    visit_end: str | None = None,
    visits_of: Iterable[str] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """The record of the analysis rules, as JSON types, read now.

    Parameters
    ----------
    settings : mapping or VisitRateSettings, optional
        A run's settings (``series_form.VisitRateSettings`` field names); the
        selection is the paper's defaults overlaid by them. None: the paper's.
    selects : bool, optional
        Record the selection (``selection``); False for an output that selects
        nothing (a table, the intervals run).
    intervals_run : str or None, optional
        The analysis-only intervals run; default the pinned one. Its
        ``intervals_rules`` are copied from its manifest, and
        ``intervals_files`` is a digest of the files the manifest records.
    visit_end : str, optional
        The end the output's visits used; default ``session_cache.VISIT_END``.
    visits_of : iterable of str, optional
        The epochs whose session cache entries the output read: its
        ``visit_end_rules`` are theirs. None: the code's.
    cache_dir : Path, optional
        Their cache folder (default ``session_cache.session_cache_dir``).

    Returns
    -------
    dict
        ``format``, ``visit_end``, ``visit_end_rules``, ``intervals_run``,
        ``intervals_rules``, ``intervals_files``, ``exclusion_reach_s`` and,
        with ``selects``, ``selection``
        (``visit_contexts``, ``active_reasons``, ``kept_in_history``,
        ``visit_time_cap_s``, ``arrival_range_s``).

    Raises
    ------
    ValueError
        If `visit_end` or an active reason is not allowed.
    FileNotFoundError
        If an epoch of `visits_of` has no cache entry.
    """
    run = (
        pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN
        if intervals_run is PINNED
        else intervals_run
    )
    record: dict[str, Any] = {
        "format": RULES_FORMAT,
        "visit_end": session_cache.check_visit_end(visit_end),
        "visit_end_rules": _visit_end_rules(visits_of, cache_dir),
        "intervals_run": run,
        **_pinned_intervals(run),
        "exclusion_reach_s": dict(analysis_exclusions.REACH_S),
    }
    if selects:
        given = _settings_mapping(settings)
        record["selection"] = {
            "visit_contexts": list(constants.STARTS_IN_WELL_VISIT),
            "active_reasons": list(
                analysis_exclusions.active_reasons(given.get("analysis_exclusions"))
            ),
            "kept_in_history": list(analysis_exclusions.KEPT_IN_HISTORY_REASONS),
            "visit_time_cap_s": given.get(
                "visit_time_cap_s", constants.VISIT_TIME_CAP_S
            ),
            "arrival_range_s": given.get("arrival_range_s", constants.ARRIVAL_RANGE_S),
        }
    return _plain(record)


def intervals_run_rules(
    run: str | None,
    *,
    visits_of: Iterable[str] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """The record a run of analysis-only intervals keeps of its own rules:
    :func:`analysis_rules` without a selection, naming ``run`` and holding the
    code's rule constants now (:func:`intervals_run_settings`), not a pinned
    run's copy. Its intervals are stored unwidened, so it records no
    ``exclusion_reach_s``, and its manifest records its files itself, so it
    records no ``intervals_files``."""
    record = analysis_rules(
        selects=False, intervals_run=None, visits_of=visits_of, cache_dir=cache_dir
    )
    record["intervals_run"] = run
    record["intervals_rules"] = intervals_run_settings()
    del record["exclusion_reach_s"], record["intervals_files"]
    return record


def _leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    """A nested mapping's leaves by their dotted key (an empty mapping is one
    leaf)."""
    if not isinstance(value, Mapping) or (not value and prefix):
        return {prefix: value}
    out: dict[str, Any] = {}
    for key, item in value.items():
        out.update(_leaves(item, f"{prefix}.{key}" if prefix else str(key)))
    return out


def _source(key: str) -> str:
    """The constant a leaf is read from (:data:`RULE_SOURCES`, else its
    nearest recorded parent's), in parentheses; empty when none is known."""
    parts = key.split(".")
    for n in range(len(parts), 0, -1):
        source = RULE_SOURCES.get(".".join(parts[:n]))
        if source is not None:
            return f" ({source})"
    return ""


_MISSING = object()


def _shown(leaves: Mapping[str, Any], key: str, absent: str) -> str:
    value = leaves.get(key, _MISSING)
    return absent if value is _MISSING else repr(value)


def differing_rules(
    stored: Mapping[str, Any], expected: Mapping[str, Any]
) -> list[str]:
    """Each leaf whose value differs between two records, over the union of
    their keys: ``"<leaf>: <stored>, now <expected> (<constant>)"``."""
    old, new = _leaves(_plain(stored)), _leaves(_plain(expected))
    return [
        f"{key}: {_shown(old, key, 'not recorded')}, now "
        f"{_shown(new, key, 'none')}{_source(key)}"
        for key in sorted(set(old) | set(new))
        if old.get(key, _MISSING) != new.get(key, _MISSING)
    ]


RERUN = "rerun it before citing"
"""The comparison's default advice."""


def rules_staleness(
    stored: Any,
    what: str,
    *,
    selects: bool = True,
    run_settings: Any = None,
    against: Mapping[str, Any] | None = None,
    against_what: str = "the record it is read with",
    advice: str = RERUN,
) -> str | None:
    """Why an output's record of the rules is not the rules it must have, or
    None: the one comparison of a stored record.

    Two modes. REPORT (``run_settings`` None): against the paper's rules
    (:func:`analysis_rules` with its defaults), so a sensitivity run reads as
    stale; CONTINUE (``run_settings``, a run's settings): against the rules of
    that run, as a stage of the run that refuses to continue it checks.
    ``against`` compares with a given record instead (a fit with its cohort's,
    a shard with the first shard's). When the expected record names a run of
    analysis-only intervals and ``against`` is None, that run's own record is
    checked against the code too (:func:`intervals_run_staleness`).

    Parameters
    ----------
    stored : mapping or None
        The output's record (``rules``); None or not a mapping: it has none.
    what : str
        The output, for the note.
    selects : bool, optional
        Whether the output selects (its record holds ``selection``).
    run_settings : mapping or VisitRateSettings, optional
        The settings of the run the output belongs to (CONTINUE mode).
    against : mapping, optional
        The record to compare with instead.
    against_what : str, optional
        What ``against`` is, for the note.
    advice : str, optional
        The note's last words.

    Returns
    -------
    str or None
        Every differing leaf, each with its recorded value, the value now and
        the constant it is read from; or that the output was made before the
        rules were recorded.
    """
    if not isinstance(stored, Mapping):
        return f"{what} was made before the rules were recorded; {advice}"
    if against is not None:
        expected, than = against, against_what
    else:
        expected = analysis_rules(run_settings, selects=selects)
        than = "its run's" if run_settings is not None else "the paper's"
    notes = []
    differ = differing_rules(stored, expected)
    if differ:
        notes.append(
            f"{what} was made under other rules than {than}: " + "; ".join(differ)
        )
    if against is None and expected.get("intervals_run") is not None:
        if (note := intervals_run_staleness()) is not None:
            notes.append(note)
    return f"{'; '.join(notes)}; {advice}" if notes else None


def selection_disagreement(rules: Any, settings: Mapping[str, Any]) -> list[str]:
    """Where a header's ``rules.selection`` does not say what its own
    ``settings`` say (:data:`SETTING_OF_SELECTION`; the active exclusions
    resolved, ``analysis_exclusions.active_reasons``): one line per leaf; a
    record without a selection is one line."""
    selection = rules.get("selection") if isinstance(rules, Mapping) else None
    if not isinstance(selection, Mapping):
        return ["the rules record no selection"]
    given = analysis_rules(settings, intervals_run=None)["selection"]
    out = []
    for leaf, setting in SETTING_OF_SELECTION.items():
        if leaf not in selection or _plain(selection[leaf]) != given[leaf]:
            out.append(
                f"selection.{leaf}: {selection.get(leaf, 'not recorded')!r}, its "
                f"settings' {setting} give {given[leaf]!r}"
            )
    return out


def intervals_run_staleness() -> str | None:
    """Why the pinned run of analysis-only intervals is stale, or None.

    The run records its rules (:func:`intervals_run_rules`, its manifest's
    ``rules``). A run whose record differs from the code's rules now, or that
    records none, was made by other rules; every output made from its
    intervals (the tables' labels, the per-sample selections) is stale with
    it. None while no run is pinned. A stale run is reported, not refused, as
    a finished series run whose rules are not the code's (the readers mark
    its values pending).
    """
    run_dir = analysis_exclusions.analysis_only_run_dir()
    if run_dir is None:
        return None
    what = f"the analysis-only intervals run {run_dir.name}"
    advice = "rerun it and rebuild the tables before citing"
    try:
        manifest = runs_io.read_manifest(run_dir, names_folder=True)
    except ValueError as error:
        return f"{what} cannot be read ({error}); {advice}"
    return rules_staleness(
        manifest.get(RULES),
        what,
        against=intervals_run_rules(run_dir.name),
        against_what="the code's",
        advice=advice,
    )
