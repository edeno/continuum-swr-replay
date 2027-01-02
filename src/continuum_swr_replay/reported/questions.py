"""The paper's questions and figures: which question each reported value answers,
and which figure shows it.

This module is the one place a question's wording, its place in the paper's
outline, its status and its figures are written. Each value in a summary
(:class:`~continuum_swr_replay.reported.values.Value`) names the questions it
answers in ``questions`` and the figures that show it in ``figures``;
:func:`tag_problems` checks those names against the lists here, and
``scripts/reported/emit_reported_values.py`` writes ``paper/reported/questions.md``,
every question with its values.

A question is written as a question, not as its answer. Its id is its place in
the outline: its section's code and its number there (``"2d.2"``, section 2d's
second question).

The list organizes the writing by part. A question need not have a figure; a
figure tag names the figure the paper places a value in, which may be one whose
panels are not designed yet.

A summary file is named for what it holds, not for a part of the paper: a
question's part is where its values are reported.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    """A section of the paper's outline.

    Attributes
    ----------
    code : str
        The prefix of its questions' ids (``"2d"``).
    part : int
        The part of the paper it belongs to.
    title : str
        What the section shows.
    """

    code: str
    part: int
    title: str


SECTIONS: tuple[Section, ...] = (
    Section("0", 0, "introduction"),
    Section("1", 1, "the model"),
    Section("2a", 2, "it works"),
    Section("2b", 2, "it finds events that other methods do not"),
    Section("2c", 2, "the events are real"),
    Section("2d", 2, "what the events are like"),
    Section("3", 3, "the events relate to behavior"),
    Section("4", 4, "the events relate to mPFC"),
)
"""The paper's outline, in order. Part 0 is the introduction's survey of published
replay studies (Supplementary Table S1)."""

SECTION_BY_CODE: dict[str, Section] = {s.code: s for s in SECTIONS}

STATUSES = ("computed", "partly computed", "not computed", "no numbers", "dropped")
"""A question's status. ``no numbers``: an example figure or a framing, which no
value answers. ``dropped``: considered and dropped, kept so the reason is not lost."""

ANSWERED = ("computed", "partly computed")
"""The statuses of a question that has values; a question of any other status has
none."""


@dataclass(frozen=True)
class Figure:
    """A figure a value can be shown in.

    Attributes
    ----------
    title : str
        As ``docs/figure-pipeline.md`` names it.
    script : str
        The script that draws it, from the repository root.
    panels : str
        Its panel letters, in order; empty for a figure whose panels are not
        lettered yet.
    """

    title: str
    script: str
    panels: str = ""


FIGURES: dict[str, Figure] = {
    "1": Figure(
        "The switching state-space model",
        "scripts/figures/generate_figure01.py",
        "abcde",
    ),
    "2": Figure(
        "Non-local events and SWRs",
        "scripts/figures/generate_figure02.py",
        "abcdefghijk",
    ),
    "3": Figure(
        "What a single SWR or no-SWR event is: its form and where its content lies",
        "scripts/figures/generate_figure03.py",
        "abcdefg",
    ),
    "4": Figure(
        "When SWR and no-SWR events occur in a visit",
        "scripts/figures/generate_figure04.py",
        "abcdef",
    ),
    "5": Figure(
        "How the content of SWR and no-SWR events changes over a visit and with "
        "experience",
        "scripts/figures/generate_figure05.py",
        "abcd",
    ),
    "6": Figure(
        "From one event to the next: an example visit, the rate after a past event, "
        "the kind of the next event, and what successive events represent",
        "scripts/figures/generate_figure06.py",
        "abcdefg",
    ),
    "7": Figure(
        "mPFC units around SWR and no-SWR events",
        "scripts/figures/generate_figure07.py",
        "abcdefgh",
    ),
    "S1": Figure(
        "Our detector and the Widloski & Foster detector on simulated replays",
        "scripts/figures/generate_supp_figure01.py",
        "abcd",
    ),
    "S2": Figure(
        "The decoder's states, MUA in No-Spike and the time in each state; the "
        "event rule's sensitivity and "
        "the timing of events against their SWRs; non-local time against MUA, the "
        "left-out tetrode's first comparison looked at more closely (over the "
        "animal's place by bins with and without a spike), and the gain outside "
        "SWRs away from the SWRs; "
        "the traces around event starts, animal by animal, and the spread of the "
        "decoded place; the four restriction decoders, with the SWR-allowed "
        "decoder; the share of each detector's events that each other "
        "detector's events overlap",
        "scripts/figures/generate_supp_figure02.py",
        "abcdefghijklmn",
    ),
    "S3": Figure(
        "Example SWR and no-SWR events, how fast their position distribution "
        "moves, which of their content is at a well far from the animal and in "
        "which patch, how many wells an event represents and patches it spans, "
        "where its content starts and ends, and slow and fast gamma during them",
        "scripts/figures/generate_supp_figure03.py",
        "abcdefghij",
    ),
    "S4": Figure(
        "The covariates of the rate models on real visits; the model's reward "
        "ratio and time course of a visit; the rate against value, uncertainty, "
        "a rule change, a stay in a patch and the wells; the held-out gains of the "
        "variants of the joint model; the event rasters of every visit and of one "
        "session; the model's leaving curve, the reward on earlier visits, the "
        "change over the session and the held-out gains of the terms",
        "scripts/figures/generate_supp_figure04.py",
        "abcdefghijklmnop",
    ),
    "S5": Figure(
        "The content models' outcome and covariates over a stretch of one session; "
        "the content-weighted rates by class of arm, the reward history, "
        "familiarity and slow curves, the calibration, the model's clocks on the "
        "current arm, the share by event length, the model's curve of the other "
        "well's arm of the patch over the visit, the held-out gain of every "
        "term alone and with every other term, the rates of content about "
        "the arm classes by reward, and the model's curves of the current arm "
        "over the visit, of the reward effect and of the recency of another "
        "well arm, with SWR over no-SWR; the share on each class of arm by "
        "reward, and the held-out gains; the stacked shares by class of arm "
        "over the visit clocks; the content maps by the visits since an arm's "
        "well was last visited; the shares around a patch switch, the levels "
        "of the current patch's three places and the reward effect on the "
        "current well's arm",
        "scripts/figures/generate_supp_figure05.py",
        "abcdefghijklmnopqrstuv",
    ),
}
"""Every figure a value may name, by id: the main figures (``"2"``) and the
supplement of each (``"S2"``, ``scripts/figures/generate_supp_figure02.py``),
with the panel letters their scripts draw now. A value names
one by its id or, for a lettered panel, its id and the letter (``"2b"``,
``"S2b"``). A value placed in a main
figure whose panel is not designed yet names the figure without a letter
(``"2"``), whether or not the script draws it yet."""


@dataclass(frozen=True)
class Question:
    """One question the paper answers.

    Attributes
    ----------
    id : str
        Its section's code and its number in the section (``"2d.2"``).
    text : str
        The question.
    status : str
        One of :data:`STATUSES`.
    reason : str
        Why the status is not ``computed``; empty when it is.
    figures : tuple of str
        The figures or panels the paper places it in (``"2b"``,
        ``"S1"``); empty for a question no figure shows. Every
        figure one of its values names must be listed here.
    note : str
        An editorial note for the lead, if any.
    """

    id: str
    text: str
    status: str = "computed"
    reason: str = ""
    figures: tuple[str, ...] = ()
    note: str = ""

    @property
    def section(self) -> Section:
        """The section of the outline its id names."""
        return SECTION_BY_CODE[self.id.rsplit(".", 1)[0]]


_RATE_SERIES_NOTE = (
    "Proposed 2026-12-01 with the rate series values (docs/rate_series.md, the "
    "model table's question); the wording waits for the lead."
)
"""The note every question of the rate series values opens with."""
_CONTENT_SERIES_NOTE = (
    "Proposed 2026-12-04 with the content series values (docs/content_series.md); "
    "the wording waits for the lead."
)
"""The note every question of the content series values opens with."""
_RETIRED_REASON = (
    "the older analysis that answered it was retired on 2026-12-05 "
    "(docs/history/2026-12-retired-model-families.md)"
)
"""The reason of every question whose values the retired model families gave."""

QUESTIONS: tuple[Question, ...] = (
    Question(
        "0.1", "What detection and decoding parameters do published replay studies use?"
    ),
    Question(
        "1.1",
        "On simulated replays of known shape, how often does each detector report the replay and how well does it place its start and end, the state-space detector against the Widloski & Foster sliding-window detector?",
        figures=("1", "S1"),
    ),
    Question(
        "1.2",
        "On simulated activity that is not one clean replay (rest with nothing added, events that represent no place, events whose place jumps, replays in two parts), what does each detector report?",
        note="The controls sweep. No figure shows it; it holds the simulation's false-positive evidence.",
    ),
    Question(
        "1.3",
        "On simulated data, where the truth of every event is known, does the held-out spike test support events with spatial content and not events without it?",
        note="The held-out sweep. It calibrates the held-out test that question 2c.3 applies to the recordings. No figure shows it.",
    ),
    Question(
        "2a.1",
        "Is the decoder accurate, in sample and on held-out data?",
        status="partly computed",
        reason="in sample only: no script measures the held-out decoding error",
        figures=("S2d",),
    ),
    Question(
        "2a.3",
        "On one real epoch, how many replays does the Widloski & Foster sliding-window detector call, and how many of those calls are decided by kept windows outside every piece?",
        figures=("S1",),
    ),
    Question(
        "2a.5",
        "How do the non-SWR fraction and the close/remote split change across the non-local and SWR-z thresholds?",
        status="partly computed",
        reason="the non-SWR fraction is swept over the non-local threshold, the minimum duration and the SWR threshold; the close/remote split is not",
        figures=("S2f",),
    ),
    Question(
        "2a.6",
        "How does the decoder divide time among its four states while the animal moves and while it is still?",
        figures=("2a", "S2c", "S2e"),
        note="Figure 2's supplement, panel S2e, draws each animal's state fractions, moving and still inside a well visit; panel S2c draws how the immobile time inside the well visits is spread over non-local probability (the nonlocal_probability_* shares).",
    ),
    Question(
        "2a.7",
        "Do held-out spikes support what each decoder state claims: the animal's position in Local, a remote position in the Non-Local states, silence in No-Spike?",
        figures=("S2a",),
        note="The held-out tetrode test on confident state bouts. It validates the model's states; whether the events are supported is question 2c.3.",
    ),
    Question(
        "2b.1",
        "Do non-local events occur without an SWR? (examples)",
        status="no numbers",
        reason="example events, one per overlap class",
        figures=("2b",),
    ),
    Question(
        "2b.2",
        "How many immobile non-local events overlap no SWR, and what fraction of them is that?",
        figures=("2", "2d"),
        note="The retired claims table (in git history) read these as the events SWR-triggered detection misses; that reading belongs in the Results. The share among the events whose content is resolved (the other tetrodes' estimate under 200 cm wide in the held-out tetrode run) and among the wider ones is in non_swr_fraction_animal_*_resolved and *_wide, with resolved_share_* and the counts; no figure draws them.",
    ),
    Question(
        "2b.3",
        "How do SWR detection and non-local detection overlap: for each other detector, what share of its events overlaps no non-local event, how do those divide by decoder state, and, for the ones that do overlap, what share of their time bins does each state take?",
        figures=("2", "2c", "2e", "S2n"),
        note="Figure 2's supplement, panel S2n, draws Figure 2e's two shares for every ordered pair of detectors (agreement_matrix.agreement_matrix); only the non-local detector's row and column are values (the nonlocal_events_found_by_*_fraction and *_with_nonlocal_fraction values), the other pairs are drawn and not reported.",
    ),
    Question(
        "2b.4",
        "How do non-local event starts and ends differ from those of the matched SWR?",
        figures=("2f", "S2g"),
        note="Figure 2f draws each bound's offset; Figure 2's supplement, panel S2g, is the timing_* values: the share of events in each combination of start and end against the SWR's (earlier, together within 10 ms, later).",
    ),
    Question(
        "2b.5",
        "How is SWR z-score distributed at immobile Local and Non-Local time points, and how much of the non-local mass lies below the SWR-detection threshold?",
        figures=("2g", "2i", "S2h"),
        note="Figure 2i's top strip and that of Figure 2's supplement, panel S2h, draw the ripple power and the MUA of confident Local time against confident non-local time (each class's time over the signal). The ripple_* and mua_* values of state_by_signal give the share of each class at or above the detection level (*_nonlocal_share_at_detection_level, *_local_share_at_detection_level); they are for the text.",
    ),
    Question(
        "2c.3",
        "Do an event's spikes favor its decoded location over the animal's position (against matched windows and on held-out tetrodes), and do held-out spikes favor a decoder that may be non-local outside SWRs over one that is non-local only in SWRs or never?",
        figures=("2", "2j", "2k", "S2i", "S2j", "S2m"),
        note="Two lines of evidence. The spike evidence: the matched-window, likelihood-advantage and held-out tetrode values (Figure 2j draws the left-out tetrode's better fit to the decoded place than to the animal's place, the events' *_heldout_gain_per_spike values, and than to another event's decoded place of the same width, the *_heldout_agreement_minus_reference_per_spike values; Figure 2's supplement, panel S2i, splits the first into the bins with a spike and the silent bins (*_heldout_spiking_gain_*, *_heldout_silent_gain_*); the second by the width of the decoded place (the 95 % HPD length of the other tetrodes' estimate), with the shares of events by width and the two fits it is the difference of, is for the text (the *_shared_content_* values); the controls' gain *_heldout_control_gain_* is for the text). The held-out tetrode run also gives what the evidence is made of: the gain and the agreement split into their firing-rate and mark parts (*_heldout_gain_rate_*, *_heldout_gain_mark_*, *_heldout_agreement_rate_*, *_heldout_agreement_mark_*), the shuffled-event reference over every donor and the agreement minus it (*_heldout_agreement_reference_*, *_heldout_agreement_minus_reference_*), and the place information of the scored spikes in events and controls (*_heldout_mark_information_*, *_heldout_spike_information_*, *_heldout_control_*_information_*, *_minus_control_*); and the events decoded at low-rate places, their shares (*_low_rate_share_*, *_place_rate_*_tenth_share), the share with no SWR without them (non_swr_fraction_animal_mean_without_low_rate) and the evidence split by place (*_low_rate_heldout_*, *_other_place_heldout_*; no figure). The decoder comparison: the restriction_* values compare the local-only, SWR-only and full decoders by held-out predictive score, over immobile time (restriction_immobile_* and restriction_outside_swr_*; Figure 2k draws the full minus the SWR-only decoder inside SWRs (restriction_inside_swr_*) and outside SWRs, and, on its own axis, that difference outside SWRs in the no-SWR events detected from the held-out decode and outside every held-out event; the gains over the local-only decoder and over all immobile time are for the text; Figure 2's supplement draws the gain outside SWRs away from the SWRs (S2j); its shares in the held-out events and the gain at well-sampled places are for the text) and over the events detected from the held-out decode (restriction_heldout_*) or the canonical events (restriction_canonical_non_swr_* and restriction_canonical_swr_*). A fourth decoder, SWR-allowed (every state inside SWRs, only the local states outside), scored with the other three in the restriction run, is compared with them in the *_swr_allowed_* values (*_full_minus_swr_allowed_*, *_swr_allowed_minus_swr_*, *_swr_allowed_minus_none_*); Figure 2's supplement draws them (S2m); the *_found_again and *_with_canonical values say how those two sets of events agree. The held-out test split by SWR (the values whose keys start heldout_swr_ or heldout_non_swr_) was made by the tracked scripts/event_evidence/split_state_evidence_by_swr.py at commit e78273b5 (the run's provenance file, read 2026-11-11); the retired claims table called these values pending.",
    ),
    Question(
        "2c.4",
        "Where do event MAPs sit relative to the GPI peak, against matched quiet windows?",
    ),
    Question(
        "2c.6",
        "Are close events produced by the extent of place fields?",
        status="not computed",
        reason="needs a re-decode with a wider Local kernel (a GPU subset)",
    ),
    Question(
        "2d.1",
        "Where does content sit relative to the animal and to the reward wells, SWR against non-SWR?",
        status="partly computed",
        reason="the own-well share waits for the wider-Local-kernel re-decode (question 2c.6)",
        figures=("3e", "3f", "3g", "S3c"),
    ),
    Question(
        "2d.2",
        "How does replay speed differ between SWR and non-SWR events?",
        figures=("3c", "S3b"),
    ),
    Question(
        "2d.3",
        "How does spatial extent differ between SWR and non-SWR events?",
        figures=("3b",),
    ),
    Question(
        "2d.4",
        "How much does content move within an event (pauses, largest step, reversals), SWR against non-SWR?",
    ),
    Question(
        "2d.5",
        "How concentrated is the posterior (peak, HPD coverage, multimodality), SWR against non-SWR?",
        figures=("S2l",),
        note="Figure 2's supplement, panel S2l, draws the distribution of the events' HPD coverage, with the share of events with a tight posterior (the hpd_tight_* values); the pooled class medians (hpd_median_*) are for the text.",
    ),
    Question(
        "2d.6",
        "How does event duration differ between SWR and non-SWR events?",
        figures=("3a",),
    ),
    Question(
        "2d.8",
        "How do theta z-score and speed compare across SWR events, non-SWR events and running?",
        figures=("2g", "S3"),
        note="Was question 2c.1: the state the events occur in, not evidence that their content is real.",
    ),
    Question(
        "2d.9",
        "How do per-event spike count, MUA z-score and active tetrodes compare across non-SWR events, SWR events and matched immobile non-event windows?",
        figures=("2", "2h"),
        note="Was question 2c.2: events are detected from spiking, so more spikes than a quiet window is not evidence of spatial content.",
    ),
    Question(
        "2d.10",
        "On average, how much of an SWR or non-SWR event is Continuous, and how much Fragmented?",
        figures=("3d",),
    ),
    Question(
        "3.1",
        "Which arms does content over-represent, and does that differ between SWR and non-SWR events once each kind's arm baseline is accounted for?",
        status="not computed",
        reason=_RETIRED_REASON,
    ),
    Question(
        "3.2",
        "Is non-SWR content selective for recently rewarded arms (realized reward fraction)?",
        status="not computed",
        reason=_RETIRED_REASON,
    ),
    Question(
        "3.3",
        "How does the reward-history kernel of event occurrence (lag 1 and the slower lags) compare between SWR-coupled and non-SWR events?",
        figures=("S4n", "S4p"),
        note="Answered by the rate series (docs/rate_series.md): the reward-history curve of the model with every term (rate_reward_history_* values; S4n, Figure 4h until the figures were regrouped on 2026-12-04), its held-out gain (Q-history against B7; S4p, Figure 4j until then) and the held-out rival reading, Q-value against Q-history (rate_heldout_value_against_history_*, no figure). The status changed from not computed when the rate values were added (2026-12-01); the wording is the old one.",
    ),
    Question(
        "3.4",
        "Does content correlate with the upcoming choice once behavior is in the model, with or without SWR?",
        status="not computed",
        reason=_RETIRED_REASON,
    ),
    Question(
        "3.5",
        "Does non-SWR content predict staying or leaving?",
        status="not computed",
        reason=_RETIRED_REASON,
    ),
    Question(
        "3.6",
        "How does SWR against non-SWR content depend on the arm's reward fraction (CS4) and, separately, on its value (CS5), as direct (length-adjusted) and total effects?",
        status="not computed",
        reason=_RETIRED_REASON,
        note='The retired claims table\'s "high-value" covers both, and its dropped list calls the CS4 total effect avoidance of recently rewarded arms. Keep the two apart or merge them.',
    ),
    Question(
        "3.7",
        "Does content over-represent arms the animal is uncertain about, or arms of high value?",
        status="not computed",
        reason=_RETIRED_REASON,
    ),
    Question(
        "3.8",
        "Does the ripple power of events depend on the recent patch-switch rate, the previous trial's reward outcome or the post-outcome reward prediction error?",
        status="not computed",
        reason=_RETIRED_REASON,
    ),
    Question(
        "3.11",
        "How long does the animal stay immobile at a well after a reward, and after an omission?",
        status="not computed",
        reason=_RETIRED_REASON,
        note="Its values were read under question 3.3 until the old rate models were retired (2026-11-29); the question and its wording are new and wait for the lead.",
    ),
    Question(
        "3.12",
        "How common is each kind of event during the well visits, and on how many animals, sessions, visits and events are the rate models fitted?",
        figures=("4", "6"),
        note=f"{_RATE_SERIES_NOTE} Holds the cohort of the rate fits, their health (fits planned, made and converged) and the plain rates (events per at-risk second); Figure 5 names each kind's number of events above its panels.",
    ),
    Question(
        "3.13",
        "Is the rate of each kind different after a reward on this visit, and does that change with the time since arrival?",
        status="partly computed",
        reason="the status predates the held-out gain of the reward on this visit (B3 against B1), now read from the stored held-out summary (rate_heldout_reward_*); whether it is computed is the lead's call",
        figures=("4b", "4d", "4f", "S4b", "S4p"),
        note=f"{_RATE_SERIES_NOTE} The number for the text is rew_at_event_times (D51 of the plan), in the model with every term and in the base model B7, from the animal fits and the day fits; Figure 4d draws the model with every term's animal fits. Figure 4b draws the observed rates by reward state (no value); S4b the model's reward ratio over the time since arrival.",
    ),
    Question(
        "3.14",
        "Does the rate change over the visit, and before leaving beyond what the event rule gives?",
        status="partly computed",
        reason="the status predates the event rule's drop over the animals (drawn beside the model's leaving curve, S4m), now read from the run's event_rule_drop table (rate_rule_drop_leaving_against_earlier_*); whether it is computed is the lead's call",
        figures=("4a", "4f", "S4m", "S4c", "S4p"),
        note=_RATE_SERIES_NOTE,
    ),
    Question(
        "3.15",
        "Do events of a kind come in clusters within a visit, and does one kind follow the other?",
        figures=("6b", "6d", "S4p"),
        note=f"{_RATE_SERIES_NOTE} The same-kind curve is described as events of a kind clustering within a visit, not as one event raising the rate of the next (D36 of the plan).",
    ),
    Question(
        "3.16",
        "Does a past event of either kind change which kind the next event is?",
        figures=("6c",),
        note=f"{_RATE_SERIES_NOTE} The kind model (the odds that an event is a SWR event). Question 3.9, dropped, asked whether the two kinds are recruited differently by behavior; it is left dropped.",
    ),
    Question(
        "3.17",
        "Does the rate change slowly over the session, after the reward rule changes, or after the animal moves to a new patch?",
        figures=("4c", "4e", "4f", "S4o", "S4f", "S4g", "S4p"),
        note=f"{_RATE_SERIES_NOTE} The three slow curves are also read as a group on held-out visits (D41 of the plan); no claim of which curve carries an effect. The move to a new patch is also read on its own (the lead, 2026-12-13): the observed rates by the visits until and since the switch (Figure 4c, no value), the step on the first visit after the switch in the joint model with that step in place of the curve (Figure 4e), and the held-out gain of the curve over the visits since the switch in the joint model (Figure 4f).",
    ),
    Question(
        "3.18",
        "Are events more or less frequent at a well the animal expects to pay?",
        figures=("S4d", "S4p", "S4i"),
        note=f"{_RATE_SERIES_NOTE} The value-only model's slope (S4d); the three value numbers of the model with every term, read as value beyond the last ten rewards (D39, D43 of the plan; no figure); the held-out gains of value and the rival reading against reward history (D39); the held-out gain of the value as a smooth, joint:value-smooth against joint (S4i, 2026-12-03).",
    ),
    Question(
        "3.19",
        "Are events more frequent when the animal is unsure about this well, beyond time in the patch, time since a rule change, drift, value and recent rewards?",
        figures=("S4e", "S4i"),
        note=f"{_RATE_SERIES_NOTE} The uncertainty left the joint model (the lead's decision of 2026-12-03, C14 and D53 of the plan): its slope is read from joint:unc, the joint model with the uncertainty slope (S4e), and its held-out gain is joint:unc against joint (S4i); the held-out gain of the slope on the log evidence count, joint:evidence against joint, is with it (S4i).",
    ),
    Question(
        "3.20",
        "Does the rate differ between the wells?",
        figures=("S4h", "S4p"),
        note=f"{_RATE_SERIES_NOTE} The SD of the wells' levels per animal, summarized over the animals, with its noise floor read beside it (docs/rate_series.md, The well).",
    ),
    Question(
        "3.21",
        "Which terms improve the prediction of held-out visits?",
        status="partly computed",
        reason="the status predates the held-out gain of the reward on this visit (B3 against B1), now read from the stored held-out summary (rate_heldout_reward_*); whether it is computed is the lead's call",
        figures=("4f", "6d", "S4p", "S4i"),
        note=f"{_RATE_SERIES_NOTE} The variants of the joint model are read against it in S4i (2026-12-03). Every held-out visit is scored.",
    ),
    Question(
        "3.22",
        "Where does the content of each kind lie over a visit, from arrival to leaving, and does that differ between SWR and no-SWR events?",
        figures=("5a", "5b", "5c", "S5p", "S5r", "S5u"),
        note=f"{_CONTENT_SERIES_NOTE}. Since 2026-12-19 Figure 5 has one panel for each effect, each with maps of where the content lies on the track (the content per cm against an even spread, nothing fitted), the data, the model and the held-out gain: the time until leaving (5b) and the time since arrival (5c), with the observed shares by class of arm over the clock (the five classes stacked, S5r), the joint model's odds on the arm of the current well by the clock, and the clock's held-out gain; the even share of each class is drawn in 5a to 5c. The joint model's level of the current well's arm is S5u.",
    ),
    Question(
        "3.23",
        "Does the content of each kind avoid places the animal visited recently: the arm of the other well of the current patch (the previous well's when the animal stays in its patch), and the arms of wells visited fewer visits ago?",
        figures=("5d", "S5n", "S5p", "S5s", "S5u"),
        note=f"{_CONTENT_SERIES_NOTE}. The joint model's levels of the other well's arm and the trunk arm of the current patch, each against the same arm in another patch (S5u, content_series_near_well_*, content_series_near_trunk_*; the models by place of 2026-12-11 have no level of the previous well's arm, which is the other well's arm when the animal stays in its patch), and its recency curve by the visits since a well's last visit (5d), one curve for every visited well. The levels are read at a typical visit, each well visited as long ago as it was; content_series_near_well_equal_recency_* and content_series_current_arm_equal_recency_* are the levels with the recency held equal, so the two readings differ by the part of the avoidance that goes with how recently the well was visited; how often a well of another patch is replayed per second by those visits, against its own rate in the session (content_rate_well_replay_*; no figure), is the quantity of Gillespie et al. (2021); 5d also draws the observed share by those visits to 20 visits (to 50, with the model's fitted share, S5n) and where the content lies on the track by those visits, the content maps of each arm over the events of its own count (also S5s).",
    ),
    Question(
        "3.24",
        "Does reward on this visit change what the events of each kind represent?",
        figures=("S5p", "S5v"),
        note=f"{_CONTENT_SERIES_NOTE}. The joint model's reward effect on the arm of the current well at the events' times (rew_at_event_times:current; S5v, Figure 5g until 2026-12-19).",
    ),
    Question(
        "3.25",
        "Does an event represent the arms that the event before it represented, and does that depend on the kinds of the two events?",
        figures=("6e", "6f", "6g", "S5p"),
        note=f"{_CONTENT_SERIES_NOTE}. The model with the arms the previous event represented (joint:prev): the odds on the arms the previous event of the same kind, and of the other kind, represented (6f); the held-out gain of each of those two terms (6g); the overlap of successive events (6e).",
    ),
    Question(
        "3.26",
        "Which terms of the content series improve the prediction of held-out events?",
        figures=("5a", "5b", "5c", "5d", "6g", "S5p", "S5q"),
        note=f"{_CONTENT_SERIES_NOTE}, and its held-out stage holds the animal fits' folds only (the day fits were not scored). The content series' counterpart of question 3.21: the held-out gain of each entry of content.comparison.HELDOUT_ENTRIES, all drawn in S5p, three of them in Figure 5 (until leaving, 5b; since arrival, 5c; the recent visits and the patch switch, 5d) with the first-visit step (5a); Figure 6g draws the previous event's two terms (the same kind's and the other kind's), each with the other in both models.",
    ),
    Question(
        "3.27",
        "Does the content of each kind change when the animal moves to a new patch, and on which places?",
        figures=("5a", "5d", "S5p", "S5t"),
        note=f"{_CONTENT_SERIES_NOTE}. Asked by the lead on 2026-12-13, as the rate series' patch switch (question 3.17, Figures 4c and 4e). The observed share of content on three classes of arm by the visits since a patch switch (5a; with the visits until the next switch, S5t; plain_shares.observed_count_shares; no value); the step on the first visit after the switch against the other visits on each place, in the joint model with the steps in place of the patch-switch curves (joint:first-visit; 5a, content_series_first_visit_*: what is left beside the recency curve), and on the wells whose recency changes with the switch also in the model with the steps alone (Q-first-visit, content_series_first_visit_<place>_alone_*: the whole step); and the held-out gain of the steps, joint:first-visit against the joint model without the patch-switch curves (content_series_heldout_first_visit_*; 5a); and the held-out gain of the recency curve and the patch-switch curves together, Recent visits and patch switch (content_series_heldout_not_visited_recently_*; 5d, S5p).",
    ),
    Question(
        "4.1",
        "Do mPFC units respond to no-SWR events as they respond to SWR events?",
        figures=("7a", "7b", "7c", "7d", "7e"),
        note="Proposed 2026-12-04 with the mPFC series values (docs/mpfc_series.md); the wording waits for the lead. The shares of units with a response to each kind and to their difference (7e), the shares of increases and decreases (7b), how alike a unit's two responses are (7c) and when they peak (7d).",
    ),
    Question(
        "4.2",
        "Does the non-local event or the SWR predict mPFC activity on held-out visits?",
        figures=("7f",),
        note="Proposed 2026-12-04 with the mPFC series values (docs/mpfc_series.md); the wording waits for the lead. The held-out gains of panel f (mpfc.comparison.HELDOUT_KIND_ENTRIES), in nats per held-out spike, at the animal unit.",
    ),
    Question(
        "4.3",
        "Do SWRs without a non-local event engage mPFC?",
        figures=("7a", "7e", "7f"),
        note="Proposed 2026-12-04 with the mPFC series values (docs/mpfc_series.md); the wording waits for the lead. The share of units with a response to SWRs without a non-local event (Q-lfp-only, 7e) and its held-out gain (Q-lfp-only against Q-kinds, 7f).",
    ),
    Question(
        "4.4",
        "Does the mPFC response to an event depend on what the event represents or on reward on the visit?",
        figures=("7g", "7h"),
        note="Proposed 2026-12-04 with the mPFC series values (docs/mpfc_series.md); the wording waits for the lead. The shares of units whose response depends on the content on the current arm or on reward (joint, 7g) and the held-out gains of the two (7h).",
    ),
    Question(
        "2b.7",
        "Are non-SWR events something other than sub-threshold SWRs?",
        status="dropped",
        reason="contradicted by the ripple-power bump at non-local onset; reframed as question 2b.5",
    ),
    Question(
        "3.9",
        "Are SWR and non-SWR events recruited differently by behavior?",
        status="dropped",
        reason="not shown as a gross recruitment difference (the peri-switch non-SWR profile is a null); superseded by the per-effect questions 3.1–3.7",
    ),
    Question(
        "3.10",
        "Does replay content predict the upcoming choice?",
        status="dropped",
        reason="invalidated by task autocorrelation; the one surviving thread, the non-SWR replay_frac term of question 3.4, is null over the behavioral baseline",
    ),
    Question(
        "2d.7",
        "Are non-SWR events a different kind of event, with a different function?",
        status="dropped",
        reason="not claimed: the events are characterized, and the SWR contrasts are descriptive, not categorical",
    ),
    Question(
        "2c.9",
        "Do tetrode holdout and interneuron exclusion, as main-text controls, show the events are real?",
        status="dropped",
        reason="folded into the likelihood test (question 2c.3)",
    ),
    Question(
        "2a.2",
        "Do held-out likelihood and event-label stability favor the four-state model over the Continuous–Fragmented and reduced models?",
        status="dropped",
        reason="not needed: the paper does not claim the four-state model is better than a reduced one",
    ),
    Question(
        "2a.4",
        "How often does the detector report non-local events on shuffled or thinned real spikes, and in windows where no replay is expected?",
        status="dropped",
        reason="wrongly framed as a false-positive rate: shuffles, thinned spikes and quiet windows are not known negatives; the held-out state test (question 2a.7) and the matched windows of question 2c.3 take its place",
    ),
    Question(
        "2b.6",
        "Does the detector target the represented content rather than an LFP proxy?",
        status="dropped",
        reason="framing with no values: the introduction's argument, not a measurement",
    ),
    Question(
        "2c.5",
        "What spike evidence do matched immobile non-event windows have?",
        status="dropped",
        reason="folded into question 2c.3, as its negative control",
    ),
    Question(
        "2c.7",
        "Do remote events pass the spike-support tests?",
        status="dropped",
        reason="folded into question 2c.3, whose values are given for close and remote events",
    ),
    Question(
        "2c.8",
        "How is the decoded distance from the animal distributed, by SWR status?",
        status="dropped",
        reason="its values are the content's location classes, which answer question 2d.1",
    ),
)
"""Every question, in the outline's order within each section; the dropped
questions last in theirs."""

QUESTION_IDS: dict[str, Question] = {q.id: q for q in QUESTIONS}


def parse_figure(name: str) -> tuple[str, str] | None:
    """The figure id and panel letter ``name`` gives, or None.

    ``"2b"`` is ``("2", "b")``, ``"S2b"`` is ``("S2", "b")``; ``"2"`` and ``"S1"`` have no
    panel (``""``). A name that is no figure of :data:`FIGURES`, or a panel its
    figure does not have, is None.
    """
    if name in FIGURES:
        return name, ""
    figure, panel = name[:-1], name[-1:]
    if figure in FIGURES and panel and panel in FIGURES[figure].panels:
        return figure, panel
    return None


def tag_problems(questions: Iterable[str], figures: Iterable[str]) -> list[str]:
    """What is wrong with a value's tags: an unknown question id, an unknown
    figure, a figure its question does not list, or a question whose status says
    it has no values (:data:`ANSWERED`). Empty when nothing is."""
    questions, figures = tuple(questions), tuple(figures)
    problems = [f"no question {q!r}" for q in questions if q not in QUESTION_IDS]
    known = [f for f in figures if parse_figure(f) is not None]
    problems += [f"no figure {f!r}" for f in figures if f not in known]
    for qid in questions:
        question = QUESTION_IDS.get(qid)
        if question is None:
            continue
        if question.status not in ANSWERED:
            problems.append(f"question {qid} is {question.status}, so has no values")
        for figure in known:
            if figure not in question.figures:
                problems.append(f"question {qid} does not list figure {figure!r}")
    return problems
