"""Every exported panel's name and description, by figure page.

One table for all figures (``panel_export`` reads it): each page of a paper
figure, by the name it is saved as, with its label in the panels' file names
(``fig05``, ``figS4-p2``), each lettered panel's slug and one-sentence
description, and the parts several panels share. The slugs and descriptions
are written from each figure script's docstring and its caption in
``paper/main.tex``; keep them in step when a panel changes. The export refuses
a page whose letters are not this table's.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = ["PAGES", "CatalogPage", "PanelEntry", "SharedEntry"]


@dataclass(frozen=True)
class PanelEntry:
    """A panel's slug (lower-case words joined by ``-``) and a one-sentence
    description in plain words, for a slide's note."""

    slug: str
    description: str
    placement: str | None = None
    """``"full"`` or ``"half"`` on a slide, in place of
    ``slide_spec.placement``'s rule."""
    examples: tuple[str, ...] = ()
    """For a row of examples, each example's slug, in the panel's order."""
    build: str | None = None
    """The order of the panel's build steps in a presentation render
    (``builds``): None by kind, ``"axes"`` by axes in reading order,
    ``"rows"`` by axes top to bottom, ``"off"`` no build."""
    labels: str | Mapping[str, float] | None = None
    """The panel's direct labels in a presentation render
    (``direct_labels``): None places them by the rule, ``"off"`` places none
    (the legend stays), or each name's height by hand (a fraction of the
    rightmost axes' height)."""
    marks: bool = False
    """Whether a direct label at its group's line starts with a sample of the
    line (color, dash, width): where the lines cross, or a name sits away
    from its line's end."""
    breaks: tuple[str, ...] = ()
    """Direct labels' names shown on two lines (``direct_labels.broken``)."""
    legend_of: str | None = None
    """The letter of the panel whose axes legend names this panel's groups
    too (the paper draws it once: Supplementary Figure S1c's names S1d's
    lines); the groups are labeled on this panel as well."""


@dataclass(frozen=True)
class SharedEntry:
    """A part several panels share: its role in the file name (``legend``),
    slug, description and the letters of the panels that need it."""

    role: str
    slug: str
    description: str
    needed_by: str


@dataclass(frozen=True)
class CatalogPage:
    """A figure page: its label in the file names, its page number, its
    panels by letter and its shared parts by ``gid``."""

    label: str
    page: int
    panels: Mapping[str, PanelEntry]
    shared: Mapping[str, SharedEntry] = field(default_factory=dict)


_KINDS_LEGEND = "kinds legend"
"""``series_figure_standards.KIND_LEGEND_GID`` (the value, so that this table
imports no drawing module)."""


def _kinds(needed_by: str, counted: str) -> dict[str, SharedEntry]:
    """The kinds' legend of a page: No SWR and SWR, each with its number of
    events counted from ``counted``, needed by the panels ``needed_by``."""
    return {
        _KINDS_LEGEND: SharedEntry(
            "legend",
            "event-kinds",
            "The two kinds of event in their colors, No SWR (wine) and SWR "
            f"(orange), each with its number of events in {counted}.",
            needed_by,
        )
    }


_P = PanelEntry

PAGES: dict[str, CatalogPage] = {
    "figure01": CatalogPage(
        "fig01",
        1,
        {
            "a": _P(
                "model-states-and-transitions",
                "The four states of the switching model (Local, Continuous, "
                "Fragmented, No-Spike) and the transitions between them.",
                build="off",  # a diagram: no data to add
            ),
            "b": _P(
                "how-states-score-spikes",
                "How each state scores spikes at the animal's position, at "
                "another position and no spikes, as relative evidence per state.",
                placement="full",  # in the half box its texts stay under 16 pt
            ),
            "c": _P(
                "position-transitions-by-state",
                "How the represented position may move in one time step in each state.",
            ),
            "d": _P(
                "simulated-run-and-decode",
                "A simulated run with four inserted spiking patterns: spikes, "
                "decoded position, state probabilities, non-local probability "
                "and speed.",
                build="rows",  # stacked rows of one time axis, top to bottom
            ),
            "e": _P(
                "simulated-examples-by-pattern",
                "Close-ups of five simulated periods, one per kind of spiking "
                "pattern, with their decode and state probabilities.",
                examples=(
                    "example-spiking-at-animal",
                    "example-sweep",
                    "example-scattered-spiking",
                    "example-remote-spiking",
                    "example-no-spiking",
                ),
            ),
        },
    ),
    "figure02": CatalogPage(
        "fig02",
        1,
        {
            "a": _P(
                "decode-run-and-rest-example",
                "The decoder on an example run and the stop at a well after it, "
                "with the 2D track, ripple power, states and speed.",
                build="rows",  # stacked rows of one time axis, top to bottom
            ),
            "b": _P(
                "example-events-by-swr-overlap",
                "Six example events: inside an SWR, starting before it, ending "
                "after it, two with no SWR, and an SWR with Local content.",
                examples=(
                    "example-event-inside-swr",
                    "example-event-starts-before-swr",
                    "example-event-ends-after-swr",
                    "example-no-swr-trajectory",
                    "example-no-swr-stationary",
                    "example-swr-mostly-local",
                ),
            ),
            "c": _P(
                "swrs-by-content",
                "The share of SWRs that overlapped a non-local event, were "
                "mostly Local, or neither.",
            ),
            "d": _P(
                "nonlocal-events-by-swr-overlap",
                "The share of non-local events inside an SWR, partly "
                "overlapping one, or overlapping none.",
                labels="off",  # groups named on its axes, or gray as another gray
            ),
            "e": _P(
                "detector-overlap-with-nonlocal-events",
                "For each SWR definition, MUA and the Widloski detector: the "
                "share of its events with non-local activity and the share of "
                "non-local events it finds.",
                labels="off",  # groups named on its axes, or gray as another gray
            ),
            "f": _P(
                "event-bounds-vs-swr-bounds",
                "Start and end of each SWR event minus those of its SWR.",
            ),
            "g": _P(
                "signals-around-event-start",
                "Ripple power, MUA, theta power and speed around the start of "
                "SWR and no-SWR events.",
                placement="full",  # in the half box its texts stay under 16 pt
                marks=True,  # labels far from the lines' ends
            ),
            "h": _P(
                "tetrode-participation",
                "The share of tetrodes active during no-SWR and SWR events "
                "against matched periods of Local rest.",
            ),
            "i": _P(
                "nonlocal-time-by-ripple-power",
                "Where non-local time lies in ripple power, and the share of "
                "time that is non-local by ripple power.",
            ),
            "j": _P(
                "left-out-tetrode-test",
                "The left-out tetrode test: how well a tetrode's spikes fit the "
                "position decoded from the others, for no-SWR and SWR events.",
                placement="full",  # in the half box its texts stay under 16 pt
            ),
            "k": _P(
                "restricted-vs-full-decoder",
                "A decoder allowed non-local states only during SWRs against "
                "the full decoder, in prediction of held-out spikes.",
            ),
        },
        _kinds("bcdefghijk", "the selected events of the event table"),
    ),
    "figure03": CatalogPage(
        "fig03",
        1,
        {
            "a": _P(
                "event-duration",
                "How long no-SWR and SWR events last.",
                marks=True,  # labels above the histograms, away from their lines
            ),
            "b": _P(
                "spatial-extent",
                "How far along the track the decoded position spreads during an event.",
            ),
            "c": _P(
                "speed-of-represented-position",
                "How fast the represented position moves during an event, and "
                "the share of events at or below each speed.",
                marks=True,  # labels above the curves, away from their lines
            ),
            "d": _P(
                "continuous-and-fragmented-probability",
                "The mean probability of the Continuous and the Fragmented "
                "states during an event.",
            ),
            "e": _P(
                "content-on-track-map",
                "Where the content of no-SWR and SWR events lies on the track, "
                "relative to content spread evenly.",
            ),
            "f": _P(
                "content-along-arms",
                "Content per cm from the center to a junction and from a "
                "junction to a well, relative to content spread evenly.",
                marks=True,  # the kinds' lines cross at the well
            ),
            "g": _P(
                "content-distance-from-animal",
                "How far along the track the represented position is from the animal.",
            ),
        },
        _kinds("abcdefg", "the selected events of the event table")
        | {
            "median key": SharedEntry(
                "key",
                "median-marks",
                "The marks above the histograms: a triangle for the mean of the "
                "animals' medians, a tick for each animal's median.",
                "abc",
            )
        },
    ),
    "figure04": CatalogPage(
        "fig04",
        1,
        {
            "a": _P(
                "event-rate-over-visit",
                "The rate of each kind of event by the time since arrival at a "
                "well and the time until leaving it.",
                marks=True,  # the kinds' lines cross; labels away from their ends
            ),
            "b": _P(
                "event-rate-rewarded-vs-unrewarded",
                "The rate of no-SWR and SWR events by the time since arrival, on "
                "rewarded and unrewarded visits.",
            ),
            "c": _P(
                "reward-effect-on-rate",
                "The model's effect of reward on the rate of each kind, and the "
                "ratio of the SWR effect to the no-SWR effect.",
            ),
            "d": _P(
                "heldout-gain-rate-terms",
                "How much each term of the rate model improves the prediction "
                "of held-out visits.",
            ),
        },
        _kinds("abcd", "the rate series' rows"),
    ),
    "figure05": CatalogPage(
        "fig05",
        1,
        {
            "a": _P(
                "content-share-by-arm-class-over-visit",
                "The share of content on each class of arm by the time since "
                "arrival and until leaving, for each kind.",
            ),
            "b": _P(
                "content-share-current-previous-other-arms",
                "The share of content on the current well's arm, the previous "
                "well's arm and the other patches' arms over a visit.",
                marks=True,  # the kinds' lines cross
            ),
            "c": _P(
                "current-arm-odds-model",
                "The model's odds of content on the current well's arm, and "
                "the same odds by the time until leaving.",
                placement="full",  # in the half box its texts stay under 16 pt
            ),
            "d": _P(
                "recently-visited-arms-odds-model",
                "The model's odds of content on the previous well's arm, and "
                "by the trials since a well was last visited.",
                placement="full",  # in the half box its texts stay under 16 pt
            ),
            "e": _P(
                "reward-effect-on-content",
                "The model's effect of reward on the odds of content on the "
                "current well's arm.",
            ),
            "f": _P(
                "heldout-gain-content-terms",
                "How much each term of the content model improves the "
                "prediction of held-out events.",
            ),
        },
        _kinds("abcdef", "the content fits of the model with every term"),
    ),
    "figure06": CatalogPage(
        "fig06",
        1,
        {
            "a": _P(
                "rate-after-past-event",
                "The model's rate of each kind by the time since a past SWR or "
                "no-SWR event, relative to no past event.",
                marks=True,  # the kinds' lines cross
            ),
            "b": _P(
                "swr-odds-after-past-event",
                "The model's odds that an event is an SWR event by the time "
                "since a past event of each kind.",
            ),
            "c": _P(
                "content-overlap-with-previous-event",
                "The overlap of an event's content with the previous event's, "
                "minus chance, by the time between them.",
                marks=True,  # labels pushed below the chance note, away from their lines
            ),
            "d": _P(
                "previous-event-arm-odds-model",
                "The model's odds of content on the arm that held the previous "
                "event's content, for a previous event of each kind.",
                placement="full",  # in the half box its texts stay under 16 pt
            ),
            "e": _P(
                "heldout-gain-event-history-terms",
                "How much the past events improve the prediction of held-out "
                "visits and of held-out content.",
            ),
        },
        _kinds("abcde", "the rate series' rows"),
    ),
    "figure07": CatalogPage(
        "fig07",
        1,
        {
            "a": _P(
                "example-mpfc-units",
                "Example mPFC units around the events of each kind: rasters, "
                "firing rate with the model's, and response curves.",
                examples=(
                    "unit-1-increases",
                    "unit-2-increases",
                    "unit-3-increases",
                    "unit-4-decreases",
                    "unit-5-decreases",
                    "unit-6-decreases",
                    "unit-7-not-to-swrs-alone",
                ),
                breaks=("SWR without a non-local event",),  # one line widens the panel
            ),
            "b": _P(
                "response-curves-all-units",
                "Every unit's response curve around no-SWR and SWR events, the "
                "units in one order.",
                placement="full",  # in the half box its texts stay under 16 pt
            ),
            "c": _P(
                "swr-vs-no-swr-responses",
                "Each unit's largest change around SWR against no-SWR events, "
                "with how often the signs agree and their rank correlation.",
                placement="full",  # in the half box its texts stay under 16 pt
                labels="off",  # groups named on its axes, or gray as another gray
            ),
            "d": _P(
                "population-spread-and-peak-times",
                "The spread and mean of the units' response curves over time, "
                "and when the responding units peak.",
                marks=True,  # labels in the right cell, away from the left cells' lines
            ),
            "e": _P(
                "fraction-of-responding-units",
                "The fraction of units responding to each kind, differing "
                "between kinds, and responding to SWRs without a non-local "
                "event.",
                placement="full",  # in the half box its texts stay under 16 pt
            ),
            "f": _P(
                "heldout-gain-response-models",
                "Held-out spike prediction of models with and without responses "
                "to each kind of event.",
                labels="off",  # groups named on its axes, or gray as another gray
            ),
            "g": _P(
                "responses-depending-on-content-and-reward",
                "The fraction of units whose response depended on the event's "
                "content on the current arm and on reward.",
            ),
            "h": _P(
                "heldout-gain-content-and-reward-dependence",
                "Held-out spike prediction of models whose response depends on "
                "content or reward.",
                labels="off",  # groups named on its axes, or gray as another gray
            ),
        },
        _kinds(
            "abcdefgh",
            "the mPFC model's kept rows, with SWRs without a non-local event",
        ),
    ),
    "supp_figure01": CatalogPage(
        "figS1",
        1,
        {
            "a": _P(
                "simulated-events-two-detectors",
                "Seven simulated events and what the sliding-window detector "
                "and the state-space model reported for each.",
                placement="full",  # seven examples in a row; each also has its own file
                examples=(
                    "example-distant",
                    "example-at-animal",
                    "example-brief",
                    "example-short-path",
                    "example-stationary",
                    "example-fast",
                    "example-random-order",
                ),
            ),
            "b": _P(
                "detection-by-path-length-and-duration",
                "The share of simulated replays each detector reports by path "
                "length and duration.",
                placement="full",  # two grids and a color bar: in the half box under 16 pt
            ),
            "c": _P(
                "onset-and-offset-errors",
                "How far each detector's event onset and offset fall from the "
                "simulated replay's.",
            ),
            "d": _P(
                "position-error-by-replay-speed",
                "The median error of the decoded position by the replay's "
                "speed, for both detectors.",
                legend_of="c",  # the paper names both detectors once, above c
            ),
        },
    ),
    "supp_figure02": CatalogPage(
        "figS2",
        1,
        {
            "a": _P(
                "state-calibration-by-heldout-spikes",
                "Whether the decoder's states mean what they claim, judged by "
                "held-out spikes.",
            ),
            "b": _P(
                "mua-around-no-spike-periods",
                "Multi-unit activity around the start of No-Spike periods.",
            ),
            "c": _P(
                "immobile-time-by-nonlocal-probability",
                "How the immobile time at the wells spreads over non-local "
                "probability, with the event rule's cut.",
            ),
            "d": _P(
                "decoding-error-by-local-probability",
                "How far the decoded position is from the animal, by the "
                "probability of the Local state.",
            ),
            "e": _P(
                "state-fractions-moving-and-still",
                "The share of time in each decoder state while the animal moves "
                "and while it is still at a well.",
            ),
            "f": _P(
                "no-swr-share-across-rule-settings",
                "The share of events with no SWR at other settings of the event "
                "rule and the SWR detector.",
            ),
            "g": _P(
                "event-start-end-vs-swr",
                "Each event's start and end against its SWR's.",
            ),
            "h": _P(
                "nonlocal-time-by-mua",
                "Where non-local time lies in multi-unit activity.",
            ),
            "i": _P(
                "left-out-tetrode-test-by-spiking-bins",
                "Figure 2j's first comparison split by time bins with and "
                "without a spike.",
            ),
            "j": _P(
                "decoder-gain-away-from-swrs",
                "Figure 2k's gain outside SWRs, in time away from the SWRs.",
            ),
            "k": _P(
                "signals-around-event-start-by-animal",
                "Figure 2g's traces around event starts, animal by animal.",
            ),
            "l": _P(
                "posterior-concentration",
                "How concentrated the decoded position is, no-SWR against SWR events.",
            ),
            "m": _P(
                "fourth-decoder-swr-allowed",
                "Figure 2k against a fourth decoder that allows non-local "
                "states during SWRs.",
            ),
            "n": _P(
                "detector-agreement-matrix",
                "For every pair of detectors, the share of one detector's "
                "events that the other's overlap.",
            ),
        },
        _kinds("abcdefghijklmn", "the selected events of the event table"),
    ),
    "supp_figure03": CatalogPage(
        "figS3",
        1,
        {
            "a": _P(
                "example-events-remote-and-extended",
                "Six example events: three no-SWR events that stay at one remote "
                "place and three SWR events whose content extends.",
            ),
            "b": _P(
                "transport-speed-of-position-distribution",
                "How fast the whole position distribution moves, no-SWR against "
                "SWR events.",
            ),
            "c": _P(
                "content-at-remote-and-own-well",
                "The share of each kind's content at a remote well and at the "
                "animal's own well.",
            ),
            "d": _P(
                "number-of-wells-represented",
                "The share of events that represent no well, one well, or two or more.",
            ),
            "e": _P(
                "content-by-patch",
                "The share of content in the animal's own patch and in the "
                "other two, at the wells and off them.",
            ),
            "f": _P(
                "number-of-patches-spanned",
                "The share of events whose content lies in one, two or all three "
                "patches.",
            ),
            "g": _P(
                "where-content-starts-and-ends",
                "The share of events whose content starts and ends near the "
                "animal or at a remote well.",
            ),
            "h": _P(
                "remote-well-share-by-extent",
                "The share of an event's content at a remote well, by the "
                "event's spatial extent.",
            ),
            "i": _P(
                "slow-gamma-around-event-start",
                "Slow gamma power around the start of no-SWR and SWR events.",
            ),
            "j": _P(
                "fast-gamma-around-event-start",
                "Fast gamma power around the start of no-SWR and SWR events.",
            ),
        },
        _kinds("abcdefghij", "the selected events of the event table"),
    ),
    "supp_figure04": CatalogPage(
        "figS4-p1",
        1,
        {
            "a": _P(
                "rate-model-covariates-example-stretch",
                "The rate model's covariates over twelve consecutive well visits "
                "of one session, under the animal's position and behavior.",
            ),
            "b": _P(
                "reward-effect-curve-model",
                "The model's effect of reward on the rate by the time since arrival.",
            ),
            "c": _P(
                "visit-time-course-model",
                "The model's time course of the rate over a visit, by the time "
                "since arrival.",
            ),
            "d": _P("value-effect", "The effect of value on the rate of each kind."),
            "e": _P(
                "uncertainty-effect",
                "The effect of uncertainty on the rate of each kind.",
            ),
            "f": _P(
                "after-rule-change",
                "The rate by the trials since a rule change.",
            ),
            "g": _P(
                "during-patch-stay",
                "The rate by the visits since the animal entered the patch.",
            ),
            "h": _P(
                "rate-by-well",
                "Each animal's rate at each well against the mean of its wells.",
            ),
            "i": _P(
                "heldout-gain-joint-model-variants",
                "How the variants of the joint rate model predict held-out visits.",
            ),
        },
        _kinds("abcdefghi", "the rate series' rows"),
    ),
    "supp_figure04_page2": CatalogPage(
        "figS4-p2",
        2,
        {
            "j": _P(
                "raster-all-visits-from-arrival",
                "Every visit of every animal aligned to arrival, as a density "
                "raster of event starts for each kind, with the observed rate "
                "below.",
            ),
            "k": _P(
                "raster-all-visits-to-leaving",
                "Every visit aligned to leaving, as a density raster of event "
                "starts for each kind, with the observed rate below.",
            ),
            "l": _P(
                "raster-example-session",
                "One session's visits, a row per visit and a mark at each event "
                "start, for each kind.",
            ),
        },
    ),
    "supp_figure04_page3": CatalogPage(
        "figS4-p3",
        3,
        {
            "m": _P(
                "before-leaving-model-and-rule-drop",
                "The model's rate before leaving, with the drop the event rule "
                "alone gives.",
            ),
            "n": _P(
                "reward-on-earlier-visits",
                "The rate by the reward on earlier visits.",
            ),
            "o": _P(
                "over-the-session",
                "The rate over the session, by the visit number.",
            ),
            "p": _P(
                "heldout-gain-every-rate-term",
                "How much each term of the rate model improves the prediction "
                "of held-out visits.",
            ),
        },
        _kinds("mnop", "the rate series' rows"),
    ),
    "supp_figure05": CatalogPage(
        "figS5-p1",
        1,
        {
            "a": _P(
                "content-model-covariates-example-stretch",
                "The content model's outcome and covariates over consecutive "
                "well visits of one session, under the decoded position.",
            ),
        },
    ),
    "supp_figure05_page2": CatalogPage(
        "figS5-p2",
        2,
        {
            "b": _P(
                "content-weighted-rates-by-arm-class",
                "The rate of content on each class of arm on rewarded visits, "
                "stacked, by the time since arrival.",
            ),
            "c": _P(
                "earlier-reward-and-familiarity-curves",
                "The model's curves for reward on each earlier visit to an arm "
                "and for whether an earlier visit exists.",
            ),
            "d": _P(
                "session-patch-switch-and-rule-change-curves",
                "The model's curves over the session, after a patch switch and "
                "after a rule change.",
            ),
            "e": _P(
                "previous-arm-share-over-visit",
                "The share of content on the previous well's arm against "
                "another well's arm, by the time since arrival.",
            ),
            "f": _P(
                "calibration",
                "Each animal's observed share of content against the model's "
                "predicted share.",
            ),
            "g": _P(
                "current-arm-clock-curves",
                "The model's clocks on the current well's arm, since arrival and "
                "until leaving.",
            ),
            "h": _P(
                "current-arm-share-by-event-length",
                "The observed share of content on the current well's arm by "
                "the event's length.",
            ),
            "i": _P(
                "heldout-gain-every-content-term",
                "The held-out gain of every term of the content model, alone "
                "and with every other term.",
            ),
            "j": _P(
                "content-rate-current-and-remote-arms",
                "The rate of content about the current arm and the remote arms, "
                "on rewarded and unrewarded visits.",
            ),
        },
        _kinds("bcdefghij", "the content fits of the model with every term"),
    ),
    "supp_figure05_page3": CatalogPage(
        "figS5-p3",
        3,
        {
            "k": _P(
                "current-arm-odds-since-arrival",
                "The model's odds of content on the current well's arm by the "
                "time since arrival, and SWR over no-SWR.",
            ),
            "l": _P(
                "current-arm-odds-until-leaving",
                "The model's odds of content on the current well's arm by the "
                "time until leaving, and SWR over no-SWR.",
            ),
            "m": _P(
                "reward-effect-on-current-arm-over-visit",
                "The model's effect of reward on content on the current well's "
                "arm by the time since arrival, and SWR over no-SWR.",
            ),
            "n": _P(
                "recency-observed-and-model",
                "The observed share of content on an arm by the trials since its "
                "well was visited, and the model's curve of SWR over no-SWR.",
            ),
            "o": _P(
                "reward-and-content-share-by-arm-class",
                "The share of content on the current, previous and other "
                "patches' arms, with and without reward.",
            ),
            "p": _P(
                "heldout-gain-every-content-entry",
                "Every entry of the content model's held-out comparison.",
            ),
            "q": _P(
                "value-effect-on-content",
                "The odds of content on an arm by its well's value, alone and "
                "with every other term.",
            ),
        },
        _kinds("klmnopq", "the content fits of the model with every term"),
    ),
}
"""Each page, by the name it is saved as."""
