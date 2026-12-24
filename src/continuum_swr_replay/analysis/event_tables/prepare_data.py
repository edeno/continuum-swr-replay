"""The per-session replay-table build and the corpus-level steps around it.

:func:`build_session_tables` builds one session's event, event-arm, stop and
event-sequence tables from its saved decode, its conditional posterior and its
behavioral context, through the per-grain builders in
``continuum_swr_replay.analysis.event_tables.event_table`` / ``stop_table`` /
``arm_patch_tables``. :func:`assemble_canonical_tables` joins the sessions'
tables and derives the assembly-level columns, and
:func:`standardize_event_arm` fits the pooled leaf-arm standardization over the
joined event-arm table. The table drivers in ``scripts/tables`` (the session
loops, the shard assembly and the publishing) call these.

A session's trials, port experiences and track graph come from the behavioral
session cache (``continuum_swr_replay.session_cache.load_behavioral_context``).
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.behavior.covariates import assert_qvals_aligned
from continuum_swr_replay.analysis.behavior.covariates.history import (
    prepare_port_experiences,
)
from continuum_swr_replay.analysis.decode_quality.posterior_analysis import (
    load_conditional_posterior,
)
from continuum_swr_replay.analysis.detection.nonlocal_events import (
    validate_dot_event_contract,
)
from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_dot_with_swr_source,
)
from continuum_swr_replay.analysis.event_tables._common import (
    EVENT_ARM_STANDARDIZED_COLS,
)
from continuum_swr_replay.analysis.event_tables.arm_patch_tables import (
    build_event_arm_table,
    build_event_patch_table,
)
from continuum_swr_replay.analysis.event_tables.event_table import (
    build_event_sequence_table,
    build_event_table,
)
from continuum_swr_replay.analysis.event_tables.retrospective_metrics import (
    compute_retrospective_metrics,
)
from continuum_swr_replay.analysis.event_tables.stop_table import (
    add_nonlocal_swr_split,
    build_stop_table,
)
from continuum_swr_replay.analysis.event_tables.table_contracts import (
    validate_row_labels,
)
from continuum_swr_replay.analysis.event_tables.visit_end_rule import (
    classify_session_bouts,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import WELL_ARMS, port_columns
from continuum_swr_replay.session_cache import load_behavioral_context
from continuum_swr_replay.tables.session_keys import present_session_columns
from continuum_swr_replay.tables.standardization import (
    assert_standardized_present,
    attach_standardized,
    save_reference,
)


def build_session_tables(
    session: dict,
    contingency: pd.DataFrame | None = None,
    *,
    from_cache: bool = False,
    visit_end: str,
    cache_dir: Path | None = None,
) -> dict[str, pd.DataFrame] | None:
    """Run all four builders on one session; return the four frames or ``None``.

    The behavioral context is read through :func:`load_behavioral_context`
    from ``cache_dir`` (default :func:`session_cache_dir`), and its visits are
    prepared once, each ending at `visit_end` (``session_cache.VISIT_ENDS``;
    ``prepare_port_experiences``), for every builder.

    Returns ``None`` only when the session cannot be loaded (missing
    trials or track graph). Sessions whose decoder produced no
    non-local events still return a dict — with empty
    ``event_table`` / ``event_arm_table`` and a ``None``
    ``event_sequence_table``, but a fully populated ``stop_table``
    that records the session's immobility bouts. ``stop_table``
    is documented to include zero-event bouts, and the rate model
    fits ``n_selected_events`` per stop over a denominator that must include
    those rows. Callers concatenate every non-``None`` return into
    the global canonical tables; ``pd.concat`` accepts the empty
    per-event frames without complaint.
    """
    nwb = session["nwb_file_name"]
    epoch = session["epoch_name"]

    # Gate before any loading: a ~1M-row dot pickle is not worth reading for a
    # session we are about to refuse.
    if session["results_file"] is None:
        raise ValueError(
            f"no results.nc for {nwb} {epoch}: refusing to build a session "
            "without a conditional posterior (no event_sequence_table, no "
            "retrospective metrics, all posterior_* columns NaN)."
        )

    # SWR labels come from the one SWR source, not the decode's stored ripples.
    dot = read_dot_with_swr_source(session["dot_file"])
    # Fail closed on input-contract violations (multi-session frame, unsorted
    # time, non-contiguous event labels) before they silently corrupt the tables.
    validate_dot_event_contract(dot)
    with open(session["env_file"], "rb") as f:
        env = pickle.load(f)

    # Behavioral context + track_graph come from Spyglass (slow; the ~3 h/full-run cost),
    # unless served from the per-session cache (--from-cache).
    trials, port_experiences, track_graph, hit_cache = load_behavioral_context(
        session,
        from_cache=from_cache,
        cache_dir=cache_dir,
        classify_bouts=classify_session_bouts,
    )
    if trials is None or port_experiences is None or track_graph is None:
        return None
    port_experiences = prepare_port_experiences(port_experiences, visit_end=visit_end)
    logging.info(
        "  %s %s: trials/track_graph from %s",
        nwb,
        epoch,
        "cache" if hit_cache else "Spyglass",
    )

    # Conditional posterior is optional — sessions without a saved
    # ``results.nc`` still emit the three tables whose posterior
    # columns degrade to NaN.
    # results_file is guaranteed non-None by the gate at the top of this
    # function, so there is no missing-posterior branch left here.
    try:
        posterior = load_conditional_posterior(session["results_file"])
    except Exception as e:  # surface the reason
        # A results.nc that exists but will not load leaves us in exactly the
        # state the gate refuses. A truncated or corrupt file is likelier than
        # a missing one, since find_sessions only records None when the path
        # is absent.
        raise ValueError(
            f"results.nc for {nwb} {epoch} exists but could not be loaded "
            f"({e}); refusing to build the session without a conditional "
            "posterior."
        ) from e

    # Build the stop table first — it's a function of immobility
    # bouts, not non-local events, and the documented
    # ``stop_table`` contract (the replay driver's docstring; the
    # builder's "**including zero-event bouts**" promise) keeps
    # zero-event sessions in the dataset. Returning early on an
    # empty event_table dropped those sessions silently and broke
    # the downstream rate model, which models n_selected_events per stop
    # over a denominator that *must* include zero-event stops.
    stop_table = build_stop_table(dot, trials, port_experiences, track_graph)
    # The value block is joined on stop_id, a hash that carries no clock.
    # Check the session's stops against the qvals rows claiming them before
    # anything downstream joins on that hash.
    assert_qvals_aligned(stop_table, contingency)

    event_table = build_event_table(
        dot,
        env,
        trials,
        port_experiences,
        track_graph,
        conditional_posterior=posterior,
    )
    event_arm_table = build_event_arm_table(
        event_table,
        dot,
        env,
        trials,
        port_experiences,
        track_graph,
        conditional_posterior=posterior,
        contingency=contingency,
    )
    event_sequence_table = (
        build_event_sequence_table(dot, env, posterior)
        if posterior is not None and len(event_table) > 0
        else None
    )

    # Merge the prospective + retrospective alignment metrics into the
    # canonical event table on event_id (left-join keeps every event; those
    # without a valid next_arm/prev_arm get NaN). These need the arm and
    # sequence tables, so they are joined here at the assembly level rather
    # than inside build_event_table. This replaces the previously
    # standalone post-hoc pass for the per-event columns.
    if event_sequence_table is not None and len(event_table) > 0:
        sess_keys = present_session_columns(event_table)
        retro = compute_retrospective_metrics(
            event_table, event_arm_table, event_sequence_table
        )
        if not retro.empty:
            event_table = event_table.merge(
                retro, on=[*sess_keys, "event_id"], how="left", validate="one_to_one"
            )

    return {
        "event_table": event_table,
        "event_arm_table": event_arm_table,
        "stop_table": stop_table,
        "event_sequence_table": event_sequence_table,
    }


def _assert_value_block_matches_source(
    event_arm_table: pd.DataFrame,
    contingency: pd.DataFrame | None,
) -> None:
    """Fail if the built value block disagrees with the qvals table it came from.

    The candidate-arm reward-belief mean of every leaf row is compared with its
    stop's ``qvals_table`` row: the two are equal, or missing in both (a stop
    outside every modeled trial has no qvals row). A value missing in one of
    them fails, and so does a table none of whose stops has a qvals row. With no
    ``qvals_table`` or no events there is nothing to compare.

    Candidate-arm reward-belief mean, task probability, and belief variance
    are baked into the event-arm table from ``qvals_table`` at build time, so
    the dependency runs qvals -> tables. Rebuilding the tables *before*
    refreshing qvals silently leaves the value block one fit behind, and the
    SWR-contrast runner then joins a fresh RPE onto a stale candidate-arm
    belief mean for the same stop. That
    happened once (281 rows across 36 stops, all five animals) and nothing
    caught it -- the per-table standardization checks compare each table only
    against its own reference.
    """
    if contingency is None or event_arm_table.empty:
        return
    port_cols = port_columns("reward_belief_mean")
    require_columns(contingency, ["stop_id", *port_cols], "qvals_table")
    if contingency["stop_id"].isna().any() or contingency["stop_id"].duplicated().any():
        raise ValueError(
            "qvals source must contain exactly one nonmissing row per stop_id "
            "before event-arm value validation"
        )
    leaf = event_arm_table.loc[
        event_arm_table["candidate_arm"] <= 5,
        ["stop_id", "candidate_arm", "reward_belief_mean_candidate_arm_preoutcome"],
    ]
    source = contingency.set_index("stop_id")[port_cols]
    joined = leaf.join(source, on="stop_id")
    expected = joined[port_cols].to_numpy(dtype=float)[
        np.arange(len(joined)), joined["candidate_arm"].to_numpy(dtype=int)
    ]
    built = joined["reward_belief_mean_candidate_arm_preoutcome"].to_numpy(dtype=float)
    # A stop outside every modeled trial has no qvals row and no built value.
    missing_in_both = np.isnan(expected) & np.isnan(built)
    if missing_in_both.all():
        raise ValueError(
            "no event's stop has a row in qvals_table, so the event_arm value "
            "block cannot be checked: the two were built from different stops. "
            "Rebuild qvals_table first, then rerun this script."
        )
    mismatched = ~(missing_in_both | np.isclose(expected, built, rtol=0, atol=1e-9))
    if mismatched.any():
        bad_stops = joined.loc[mismatched, "stop_id"].nunique()
        one_sided = mismatched & (np.isnan(expected) | np.isnan(built))
        raise ValueError(
            f"event_arm reward_belief_mean_candidate_arm_preoutcome disagrees "
            f"with qvals_table on "
            f"{int(mismatched.sum())} leaf row(s) across {bad_stops} stop(s), "
            f"{int(one_sided.sum())} of them missing in one of the two. "
            "The value block is stale: rebuild qvals_table first, then "
            "rerun this script."
        )


def assemble_canonical_tables(
    all_event_tables: list,
    all_event_arm_tables: list,
    all_stop_tables: list,
    all_event_sequence_tables: list,
) -> tuple:
    """Concatenate the per-session tables and derive the assembly-level columns.

    Adds the non-local SWR split to the stop table, always materializes a
    schema-complete event-sequence frame (empty if no session produced rows, so
    the retrospective pass never hits a missing file), and projects the
    deterministic event-patch table. Refuses event and stop tables whose rows
    lack a valid label (``table_contracts.validate_row_labels``; the arm and
    patch tables are checked by their own contracts). Returns the five
    concatenated frames.
    """
    event_table_all = pd.concat(all_event_tables, ignore_index=True)
    event_arm_table_all = pd.concat(all_event_arm_tables, ignore_index=True)
    stop_table_all = pd.concat(all_stop_tables, ignore_index=True)
    validate_row_labels(event_table_all, "event")
    validate_row_labels(stop_table_all, "stop")
    # Add the canonical non-local SWR split
    # (n_nonlocal_swr_events / n_nonlocal_non_swr_events)
    # from event_table.is_swr — an assembly-level join, like the retrospective
    # merge below, kept out of build_stop_table (which is event-table-independent).
    stop_table_all = add_nonlocal_swr_split(stop_table_all, event_table_all)
    # Always materialize ``event_sequence_table`` — even when no
    # session contributed any sequence rows. Later readers (e.g.
    # ``scripts/tables/write_regeneration_manifest.py``) read it
    # unconditionally, so a missing file would crash a posterior-
    # unavailable run with FileNotFoundError. The retrospective
    # helpers already treat an empty sequence frame as a legitimate
    # input, so writing an empty schema-complete frame is the right
    # contract here.
    if all_event_sequence_tables:
        event_sequence_table_all = pd.concat(
            all_event_sequence_tables, ignore_index=True
        )
    else:
        from continuum_swr_replay.analysis.event_tables._common import (
            EVENT_SEQUENCE_TABLE_COLUMNS,
        )

        event_sequence_table_all = pd.DataFrame(
            columns=list(EVENT_SEQUENCE_TABLE_COLUMNS)
        )
    # Patch table is a deterministic projection of the per-arm table
    # (sums arm_count_hard within each patch and aggregates predictors
    # to patch level). Save it alongside the others so the documented
    # ``fit_replay_content_models.py --hierarchy patch`` path has its
    # required input.
    event_patch_table_all = build_event_patch_table(
        event_table_all, event_arm_table_all
    )
    return (
        event_table_all,
        event_arm_table_all,
        event_patch_table_all,
        stop_table_all,
        event_sequence_table_all,
    )


def standardize_event_arm(
    event_arm_table_all: pd.DataFrame,
    contingency: pd.DataFrame | None,
    reference_path: Path,
) -> pd.DataFrame:
    """Attach the pooled-global ``_z`` columns and save the reference to `reference_path`.

    The pooled standardization runs over the full concatenated table (a
    per-session z would use the wrong mean/SD) and only on the six reward-site
    leaves — structural trunk rows must not shrink the reference moments. The
    reference is saved for reproducibility, a completeness guard asserts the
    ``_z`` columns are present, and the value block is checked against the
    contingency source. Returns the standardized event-arm table.
    """
    # Pooled-GLOBAL standardization of the continuous per-arm covariates (<col>_z).
    # This is the persisted-table _z (folded in from the retired _add_standardized_cols
    # one-off); it MUST run here over the full concatenated table, not per session
    # (a per-session z would use the wrong mean/SD). The reference (means/SDs) is
    # persisted so the transform is reproducible and auditable.
    # All four quantities are learned/defined on the six reward-site arms.
    # Structural trunk rows remain in the model table, but they must not shrink
    # the scientific unit by contributing zeros to the reference moments.
    leaf_support = event_arm_table_all["candidate_arm"].isin(WELL_ARMS)
    event_arm_table_all, z_reference = attach_standardized(
        event_arm_table_all,
        EVENT_ARM_STANDARDIZED_COLS,
        support_mask=leaf_support,
        support_label="leaf_arms",
    )
    save_reference(z_reference, reference_path)
    # Rebuild-completeness guard: a future refactor must not silently drop the _z
    # columns (the exact regression this phase fixes).
    assert_standardized_present(
        event_arm_table_all,
        EVENT_ARM_STANDARDIZED_COLS,
        support_mask=leaf_support,
    )
    _assert_value_block_matches_source(event_arm_table_all, contingency)
    logging.info(
        "standardized event_arm _z columns: %s",
        [f"{c}_z" for c in EVENT_ARM_STANDARDIZED_COLS],
    )
    return event_arm_table_all
