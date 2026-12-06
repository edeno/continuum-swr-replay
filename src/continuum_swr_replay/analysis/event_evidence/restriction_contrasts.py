"""The restriction decoders' models and contrasts, and the sums of a restriction
run's per-bin scores.

The names a reader of a restriction run needs: the models (:data:`MODELS`, the
fourth :data:`SWR_ALLOWED`), their score columns and the contrasts between them,
the bins' categories, the fit a run records (:data:`FIT`), and the per-category
sums of a run's table (:func:`restriction_sums`, :func:`share_outside_swr`). The
scores themselves are computed by ``nonlocal_restriction``, which needs JAX and
the decoder library; this module imports neither, so the readers and the summary
builders do not load them.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np
import pandas as pd

MODELS = ("none", "swr", "full")
"""The three models: never non-local, non-local exactly in SWRs, unrestricted;
the decoder comparison's contrasts."""


SWR_ALLOWED = "swr_allowed"
"""The fourth model: every state allowed inside SWRs, only the local states
outside them (:data:`ALL_MODELS`)."""


ALL_MODELS = (*MODELS, SWR_ALLOWED)
"""Every model :func:`.nonlocal_restriction.allowed_states` knows, in column order."""


FAMILY_SUFFIX = {"filter": "", "two_sided": "_two_sided"}
"""The two scores, ``log p(y_t | y_1..y_{t-1})`` and ``log p(y_t | y_{-t})``,
and the suffix of their columns: a model's filter score is column ``<model>``,
its two-sided score ``<model>_two_sided``."""


def score_columns(models: Sequence[str] = MODELS) -> tuple[str, ...]:
    """The score columns of ``models``: each model's filter score, then each
    model's two-sided score."""
    return tuple(
        f"{model}{suffix}" for suffix in FAMILY_SUFFIX.values() for model in models
    )


SCORE_COLUMNS = score_columns(MODELS)
"""The six score columns of :data:`MODELS`, the filter scores first."""


def table_models(columns: Collection[str]) -> tuple[str, ...]:
    """The models a table holds scores of: :data:`MODELS` always (a reader
    fails on a missing column of theirs, as before), then each other model of
    :data:`ALL_MODELS` whose two score columns are both in ``columns``."""
    columns = set(columns)
    return tuple(
        model
        for model in ALL_MODELS
        if model in MODELS
        or all(f"{model}{suffix}" in columns for suffix in FAMILY_SUFFIX.values())
    )


def table_score_columns(columns: Collection[str]) -> tuple[str, ...]:
    """The score columns of :func:`table_models`: :data:`SCORE_COLUMNS` for a
    table of the canonical run, more for a run that scored more models."""
    return score_columns(table_models(columns))


CONTRASTS = {
    "full_minus_swr": ("full", "swr"),
    "swr_minus_none": ("swr", "none"),
    "full_minus_none": ("full", "none"),
}
"""Each contrast's name and its two models, ``a - b``: the canonical three."""


SWR_ALLOWED_CONTRASTS = {
    "full_minus_swr_allowed": ("full", SWR_ALLOWED),
    "swr_allowed_minus_swr": (SWR_ALLOWED, "swr"),
    "swr_allowed_minus_none": (SWR_ALLOWED, "none"),
}
"""The contrasts of the fourth model. Inside SWRs ``swr_allowed`` and ``full``
allow the same states, and outside them ``swr_allowed`` and ``swr`` (and
``none``) do; the two models still differ everywhere, a little, because each
bin's prediction carries the posterior from the bins before it. So:
``swr_allowed - swr`` inside SWRs is what letting the decoder stay local in an
SWR buys over forcing it non-local; ``full - swr_allowed`` outside SWRs is
what the non-local states buy outside SWRs when the SWRs are not forced;
``swr_allowed - none`` is what allowing the non-local states inside SWRs
only buys."""


ALL_CONTRASTS = {**CONTRASTS, **SWR_ALLOWED_CONTRASTS}
"""Every contrast, the canonical three first. A contrast is read only from a
table that holds both of its models (:func:`table_models`)."""


def table_contrasts(columns: Collection[str]) -> dict[str, tuple[str, str]]:
    """The contrasts of :data:`ALL_CONTRASTS` whose two models a table holds
    (:func:`table_models`)."""
    models = set(table_models(columns))
    return {name: pair for name, pair in ALL_CONTRASTS.items() if set(pair) <= models}


IMMOBILE_IN_SWR = "immobile_in_swr"
IMMOBILE_OUTSIDE_SWR = "immobile_outside_swr"
CATEGORIES = ("excluded", IMMOBILE_IN_SWR, IMMOBILE_OUTSIDE_SWR, "moving")
"""Each bin's category (:func:`.nonlocal_restriction.bin_categories`)."""


FIT = "folds"
"""The fit a restriction run's header settings and each record name
(``"fit"``): the whole decoder fit on each fold's training folds
(:func:`.nonlocal_restriction.fold_fit_scores`). A run of the earlier design records none: it held
out only the encodings and ran the models with the canonical decoder's ``D``
and ``pi``, fit on the whole epoch, so its transitions had seen the bins they
scored."""


def restriction_sums(scores: pd.DataFrame, labels: Sequence) -> pd.DataFrame:
    """The epoch's bins and summed scores in each category of bins.

    Parameters
    ----------
    scores : pd.DataFrame
        :func:`.nonlocal_restriction.fold_fit_scores`' table, one row per bin.
    labels : sequence, length n_time
        Each bin's category (for example ``immobile_in_swr``,
        ``immobile_outside_swr``, ``moving``, ``excluded``); a missing label
        (None or NaN) leaves the bin out of every category.

    Returns
    -------
    pd.DataFrame
        One row per category (index ``category``): ``n_bins`` and every model's
        summed score (nats) of both families, ``<model>`` (filter) and
        ``<model>_two_sided``, for every model the table holds
        (:func:`table_models`).

    Raises
    ------
    ValueError
        When a labeled bin has a score that is not finite.
    """
    labels = pd.Series(np.asarray(labels, dtype=object), index=scores.index)
    columns = list(table_score_columns(scores.columns))
    kept = labels.notna()
    not_finite = ~np.isfinite(scores.loc[kept, columns].to_numpy(np.float64))
    if not_finite.any():
        counts = {
            column: n
            for column, n in zip(columns, not_finite.sum(axis=0).tolist(), strict=True)
            if n
        }
        raise ValueError(f"labeled bins with a score that is not finite: {counts}")
    grouped = (
        scores.loc[kept, columns]
        .astype(np.float64)
        .groupby(labels[kept].rename("category"))
    )
    sums = grouped.sum()
    sums.insert(0, "n_bins", grouped.size())
    return sums


def share_outside_swr(
    sums: pd.DataFrame,
    inside: str = IMMOBILE_IN_SWR,
    outside: str = IMMOBILE_OUTSIDE_SWR,
) -> dict[str, float]:
    """Of the nats the non-local states buy over the bins of two categories,
    the part in the bins outside SWRs, both score families.

    ``(full - none)`` summed over ``outside`` divided by ``(full - none)``
    summed over ``inside`` and ``outside`` together. Only ``full`` and ``none``
    enter, so the share is a split of the non-local gain by where it lies, not
    a model contrast.

    Parameters
    ----------
    sums : pd.DataFrame
        :func:`restriction_sums`' output.
    inside, outside : str
        The categories of the bins inside and outside SWRs (by default
        :data:`IMMOBILE_IN_SWR` and :data:`IMMOBILE_OUTSIDE_SWR`); a category
        with no bins adds nothing.

    Returns
    -------
    dict
        ``share_outside_swr`` (filter) and ``share_outside_swr_two_sided``,
        NaN when the gain over both categories is not positive.
    """
    rows = sums.reindex([inside, outside]).fillna(0.0)
    out: dict[str, float] = {}
    for suffix in FAMILY_SUFFIX.values():
        gain = rows[f"full{suffix}"] - rows[f"none{suffix}"]
        out[f"share_outside_swr{suffix}"] = ratio_or_nan(
            float(gain[outside]), float(gain.sum())
        )
    return out


def ratio_or_nan(value: float, divisor: float) -> float:
    """``value / divisor``, NaN when ``divisor`` is not positive."""
    return value / divisor if divisor > 0 else np.nan
