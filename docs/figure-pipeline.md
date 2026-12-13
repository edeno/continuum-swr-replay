# Figure pipeline

How each figure is made: the script that draws it, what the script reads, where
it writes, and the tests that guard it. Which questions and values each figure
shows is written once, in the question list
(`src/continuum_swr_replay/reported/questions.py`), and listed by figure and panel
at the end of [../paper/reported/questions.md](../paper/reported/questions.md); a
question placed in a figure whose panels are not designed yet is listed under it
unlettered. Each analysis's script is described in [../scripts/README.md](../scripts/README.md).

Run each script from the repository root. Each one writes to its output folder,
most as a PDF and a PNG. `make figures` draws Figures 1 to 7 in one go
(`scripts/figures/generate_all_figures.py`), and `make figures-all` then draws
Supplementary Figures S1 to S5 (`--include-supp`); run it only after the full rebuild
([reproduce.md](reproduce.md#the-full-rebuild)), because Figure 7 reads the
mPFC model series' runs.

## Main figures

`paper/main.tex` draws each one from `paper/figures/figureNN/figureNN.pdf`.

| Figure | Panels | Script | Reads | Tests |
| --- | --- | --- | --- | --- |
| 1. The switching state-space model | a: states and transitions; b: how each state scores the spikes; c: position transitions; d: a simulated run and its decode; e: one example per kind of simulated spiking | `scripts/figures/generate_figure01.py` | nothing: it draws the simulated run of `analysis/detection/simulated_run.py`, whose settings and seed (`SIMULATION`) its record holds beside the commit (`figure01.provenance.json`); a real render, at the journal's full width | `tests/scripts/figures/test_generate_figure01.py`, `tests/analysis/detection/test_simulated_run.py` |
| 2. Non-local events and SWRs | a: the decode over a run and the rest after it, with the 2D track; b: six examples (inside an SWR, starts before it, ends after it, two with no SWR, an SWR with Local content); c: the SWRs by content; d: the non-local events by SWR overlap; e: for each SWR definition, MUA and the Widloski detector, the share of its events with non-local activity and the share of non-local events it finds; f: event start and end against the matched SWR; g: ripple power, MUA, theta power and speed around event starts; h: tetrode participation, the share of tetrodes active in the events against their length-matched Local-rest windows (moved from the supplement: the events are population events); i: where the non-local time sits in ripple power, its top strip confident Local against confident non-local time (each class's time over ripple power, from `state_by_signal/`); then in a row of their own, each with a small drawing of its test (`visualization/evidence_drawings.py`): j: do the spikes of a left-out tetrode point to the decoded place? On one axis, its better fit to the decoded place than to 1, the animal's place (the gain over local coding) and 2, another event's decoded place of the same width (the agreement minus the width-matched reference), for no-SWR and SWR events; k: does the decoder need non-local states outside SWRs? The full minus the SWR-only decoder inside and outside SWRs, and, on its own axis, outside SWRs in the no-SWR held-out events and in the other time (the gains over the local-only decoder are for the text). One averaging rule: each animal's value first, then the mean over animals, the animals as dots (c, d, e: each animal's share is the mean over its epochs of each epoch's share, the bar their mean; f: each animal's percent of its event-SWR pairs in a bin is the mean over its epochs of each epoch's percent, the bar their mean; g: each epoch's median and quartiles over its events, and its level between events, each animal's median over its epochs, then the mean over animals; i: each animal's share of bins decoded non-local at each level, and its share of non-local time below the threshold, is the mean over its epochs of each epoch's share, the bold line and the printed percent their mean); counts printed in a panel are totals. The legend above the panels names the kinds with their numbers of selected events (`events_in_table`); no panel names them again (g's legend names only the dashed line, j's dots are in the kinds' colors). The committed render is a marked draft (`--draft`, see the standards below): its per-epoch inputs hold 242 epochs and the register analyzes 238, so without the option the script refuses them until they are made again. | `scripts/figures/generate_figure02.py` | one example session (`--nwb-file-name`, `--epoch-name`; default `parameters.EXAMPLE_NWB_FILE`, `EXAMPLE_EPOCH`): its decode frame (position and SWRs), its decode's results and environment (track graph), and its ripple trace and HPC spikes stored in `example_session/<epoch_id>/` (`scripts/decoding/store_example_session.py`, the producer of Figure 2's inputs that reads the lab database for panels a and b) (panels a, b); `event_trigger_windows/` (`scripts/event_properties/measure_trigger_windows.py`: panel g, and the frames' event counts the table is checked against); the canonical event table `replay_content/event_table.parquet` (panels d, f); the event features run (c, e); `brain_state_reference` (g); `event_participation` (h); `nonlocal_by_signal` and `state_by_signal` (i); `event_tetrode_holdout` (j); `event_nonlocal_restriction_heldout_events`, with the restriction and per-bin facts runs it was made from (k). A stored output is refused, as the events summary marks its values pending, when it is not current; the canonical table's event counts by SWR overlap must equal the decode frames'. `figure02.provenance.json` records the example session and each input with the sha256 of its file or manifest | `tests/scripts/figures/test_generate_figure02.py`, `tests/visualization/test_events_figure_inputs.py` (its readers, `visualization/events_figure_inputs.py`), `tests/visualization/test_detector_overlap_panels.py`, `test_participation_panels.py`, `test_signal_share_panels.py` and `test_heldout_gain_panels.py` (its panels), `tests/analysis/event_definition/test_swr_source_consumers.py` |
| 3. What a single SWR or no-SWR event is: its form and where its content lies | The first of the four respects in which the text compares the two kinds (the lead, 2026-12-06: a figure for each respect; the first row was Figure 3a to d and the second Figure 4a to c before). The starting hypothesis is that the two are different kinds of event, so every panel draws them separately; the legend names the kinds with their numbers of events in the event table, the events of every panel (both rows read the one selection, `cohort_selection.select_analyzed_events`, and the script refuses inputs whose numbers of events differ). a: duration, each kind's distribution, its median and each animal's median; b: spatial extent, as a; c: replay speed (each event's MAP line-fit speed: the slope, at least 0, of the track distance from its first decoded position against time), as a, and under it the share of events at or below each speed (in a and c the end bin marked ≥ also holds the events beyond the axis); d: the mean probability of the Continuous and of the Fragmented state over an event's time bins, the animals' mean and each animal (the row follows the text's order since 2026-12-04: duration, extent, speed, then the states). Content is on arms, the track segments; the wells are their end points. e: each kind's content time per cm along every arm, drawn on the track once per kind against what content spread evenly over the track would give, with the track's center, a junction and a well named; f: content time per cm from the center to the junctions and from the junctions to the wells, the animals' mean over a thin line per animal, the 20 cm next to the center, to a patch junction and to a well marked by a gray bar along the axis, named once ("within 20 cm"), with each kind's share at a well, against what content spread evenly over the track would give (the dashed line); g: the distance of the content from the animal (its title says so) (each event's mean over its bins), the percent of a class's events within each distance on a log axis, a line per animal and their mean, with 20 cm and 100 cm marked by dotted lines, each named (each class's share under 20 cm, 20 to 100 cm and 100 cm or more are reported values). One key, in the legend's strip, names a to c's marks (the triangle is the mean of the animals' medians, a tick each animal's median). Nothing is fitted. When the events occur in a visit is Figure 4 (it was panels e to h here from 2026-12-04 to 2026-12-06); how the content changes over a visit is Figure 5. Slow and fast gamma during the events are a supplementary figure; ripple power, MUA, theta and speed around the events are Figure 2's. The number of arms an event's decoded position touches is in the events summary, in no panel. The committed render is a marked draft (`--draft`, see the standards below): the stored `event_speed/` and `content_mass_along_arms/` outputs hold 242 epochs and the register analyzes 238, so without the option the script refuses them until they are made again | `scripts/figures/generate_figure03.py` | the canonical event table, `event_speed/` (`scripts/event_properties/measure_event_speed.py`), `content_mass_along_arms/` (`scripts/event_properties/measure_content_mass_along_arms.py`: each event's posterior mass at each place, the content of e and f), and one epoch's decode environment for the track drawn in e | `tests/scripts/figures/test_generate_figure03.py`, `tests/visualization/test_events_figure_inputs.py` (its readers), `tests/visualization/test_event_property_panels.py` (a to d), `tests/analysis/event_properties/test_event_speed.py`, `tests/integration/test_event_speed_simulated.py`, `tests/analysis/event_properties/test_content_along_arms.py`, `tests/scripts/figures/test_figure_script_fixes.py` |
| 4. When SWR and no-SWR events occur in a visit | The second of the four respects (the lead, 2026-12-06; the panels were Figure 3e to h before). The two kinds are drawn apart in their colors; every panel reads the rate series' rows (at risk, in a well visit), and the legend names the kinds with their numbers of events in those rows (`series_figure_standards.events_by_kind`, as Figure 6's), not the event table's. a: the observed rate of each kind over every visit (events per at-risk second, nothing adjusted; thin lines are animals, the thick line their mean), in two joined cells on one y axis, without titles: by the time since arrival (cells of 0.5 s, 0 to 8 s) and by the time until leaving (cells of 0.25 s, 3 s to 0); b: reward, the data: the rate on rewarded visits (from the pump, solid; a thin line per animal) and unrewarded visits (dashed; a thin dashed line per animal), a cell for each kind on one y axis; after about 2 s the unrewarded lines rest on the few unrewarded visits that last that long; c: the move to a new patch, the data (the lead, 2026-12-13): drawn as a, each kind's rate over the whole visit by the visits until the switch out of a patch (counting down to 0, its last visit) and since the switch into the next (0, its first visit), every reward state together, on linear count axes to 20 visits (`plain_rates.observed_count_rates`); the second row is the model, each model below its data: d: reward, the model: the reward effect at the events' times (the model with every term, `joint`, animal fits: the rows of the `rate_reward_at_events_joint_animal_*` values), a dot per animal and the mean with its 95 % interval, for No SWR, SWR and SWR over No SWR, as a rate ratio on a log axis; e: the move to a new patch, the model: the step on the first visit after a patch switch against every other visit (`joint:first-visit`, animal fits: the rows of the `rate_patch_first_visit_animal_*` values, read as ratios in `rate_ratio_first_visit_joint_*`), drawn as d; f: prediction of held-out visits: the gain of the terms a to e test, in the order the text makes its claims (the time course of a visit, before leaving, the reward on this visit, then the curve over the visits since a patch switch added last to the model with every other term, `joint` against `joint without Q-patch-switch`; `rate.comparison.FIGURE4_HELDOUT_TERMS`), drawn as S4p draws every term, in nats per held-out event, No SWR then SWR, a dot per animal and the mean over the animals with its interval. One key above a names the mark of an animal's line above the axis. In a and b the y axis spans the mean lines (`series_figure_standards.observed_axis`), and an animal's line that leaves it is marked at the axis' edge; in c it spans every animal's line, since two animals' No SWR lines lie above the means at almost every count (the lead, 2026-12-13); no minimum count hides a cell. The model's other rate panels are S4, and the rate after a past event is Figure 6. It reads no per-epoch event input, so it has no `--draft` option; a render is committed | `scripts/figures/generate_figure04.py` | the summaries of the rate series run `pinned_runs.RATE_SERIES_RUN` (`scripts/replay_models/rate/read_rate_series.py summarize`; [rate_series.md](rate_series.md)): the `joint` values for d and the `joint:first-visit` values for e, and the `rates` stage's observed rates for a to c (`observed_rates`, `observed_count_rates`) (`analysis/replay_models/rate/plain_rates.observed_rates`; from `--rates-dir` when it is given, by default the run's own); f's held-out stage `pinned_runs.RATE_SERIES_HELDOUT` (with `--rate-run-dir`, the named run's one stage) | `tests/scripts/figures/test_generate_figure04.py`, `tests/visualization/test_rate_series_panels.py`, `tests/visualization/test_rate_series_panel_drawings.py`, `tests/analysis/replay_models/rate/test_plain_rates.py` |
| 5. How the content of SWR and no-SWR events changes over a visit and with experience | The two kinds are drawn apart in their colors; the legend names the kinds with their numbers of events in the content fits of the model with every term (the run's `units` table). Content is on arms, the track segments; the wells are their end points. The classes of arm are the content model's five places (`plain_shares.ARM_CLASSES`, `content_cohort.assign_places`; the lead, 2026-12-13: the data and the model in one vocabulary), with the same titles in every panel: the arm of the current well, the other well's arm of this patch, the trunk arm of this patch, the trunk arms of the other patches, the well arms of the other patches. a: where the content is over a visit: for each kind a pair of cells, the time since arrival (0 to 8 s) and the time until leaving (3 s to 0), the five classes of arm stacked to one (`plain_shares.stacked_class_shares`, the mean over the animals; the colors `palettes.ARM_CLASS_COLORS`); no animal's line, no model, no chance line. b: three of the classes with every animal and the even share, the data alone (the lead, 2026-12-04; the model's fitted shares are not drawn here): the arm of the current well, the other well's arm of this patch, the well arms of the other patches; per class a pair of cells as a's, the share of content on the class (`share_<class>`; the other patches' four well arms together), thin lines the animals, the thick line their mean, both kinds overlaid, and the class's even share dashed (its mean number of arms over nine, `plain_shares.mean_class_arms`); each group's title is in the class's color of a, and the first second after arrival is shaded ("few events"). In a and b the cells nearest the clock's zero are merged until they hold 5 % of the kind's events in the drawn range (`plain_shares.FIRST_CELL_SHARE`; nothing is left out) and drawn flat over their span. c and d are the model's results (`joint`, animal fits), grouped by what they are about (the lead, 2026-12-04). c: the arm of the current well, two cells on one y axis (the odds ratio of content, 0.25 to 16), each titled with its contrast: the odds of content on the arm of the current well against a well arm of another patch, the reference place of the models by place (`place_current`; dots: a dot per animal, the mean and its 95 % interval, for No SWR, SWR and SWR over No SWR; the third group of a dot cell, labeled "Ratio, SWR to No SWR" in every value cell of Figures 4, 5 and 6, is SWR over No SWR); then the model's curve of those odds by the time until leaving, 3 s to 0 (`place_clock_curves` of the current place: its level plus its leaving curve, read at the unit's typical event and the other curves at their means; each animal's line, the mean and its simultaneous band, both kinds overlaid; the reported contrast of that curve at 0.25 s against 2 s before leaving is `leaving_quarter_s_vs_2_s:current`). The model's curves over the visit are S5k to S5m. d: the places visited recently, three cells: two value cells on one y axis (c's odds axis, its y label at c only), the odds of content on the other well's arm of this patch (`place_near_well`, the previous well's arm when the animal stays in its patch) and on the trunk arm of this patch (`place_near_trunk`), each against a well arm of another patch (the lead, 2026-12-13, in place of the previous well's arm, which the models by place have no level of); and to their right, on its own y axis, the recency curve of `joint` (`recency_curves`, animal fits; the term acts on the visited well arms of the other patches, the previous well's arm among them, decision C11 of the content plan), the odds of content on such an arm by the trials since its well's last visit (drawn from the first point with rows in every animal fit, to 20), against the mean over the visited far wells' rows, on its own log axis (0.4 to 2.5); each animal's line, the mean and its simultaneous band, both kinds overlaid. The observed share by the trials since the last visit, with the model's fitted share, is S5n. e: reward, its own panel (the lead, 2026-12-04): the reward effect on the current arm's odds at the events' times (`rew_at_event_times:current`; `rew` is 1 from a rewarded visit's pump onset on), dots for No SWR, SWR and their ratio, on its own odds axis (0.25 to 4). f: prediction of held-out events, beside e: the gain of the terms a to e test, in the order the text makes its claims (the place, the time since arrival, the time until leaving, the arms not visited recently, the reward on this visit; `content.comparison.FIGURE5_HELDOUT_ENTRIES`), drawn as S5p draws every entry, with a third column after SWR (the lead, 2026-12-13): SWR minus No SWR, each animal's SWR gain less its No SWR gain (`series_comparison.kind_difference_gains`) as a dark gray dot and the held-out summary's row of kind "SWR minus No SWR" with its interval in black, as a value cell draws its ratio column; a difference, the gains being in nats, named in f's own key (`draw_term_gains`' `difference`; no other held-out panel draws it). In the observed panels the y axis spans the mean lines (`series_figure_standards.observed_axis`); an animal's line that leaves it is marked at the axis' edge. Every x axis of a to d is linear; no minimum count hides a cell. The reward data by class of arm (Figure 5c until 2026-12-04) is S5o, and the held-out gain of every entry (Figure 5h until then) is S5p; the overlap of successive events and the previous event's arm are Figure 6. Content by which well the animal is at (`content_along_arms.distance_from_animal_shares`) is in no panel. The panels were Figure 4d to i until the lead split the content figure in two (2026-12-04); each row's axes are 0.95 in tall. A render is committed. | `scripts/figures/generate_figure05.py` | the summaries of the content series run `pinned_runs.CONTENT_SERIES_RUN` (`scripts/replay_models/content/read_content_series.py summarize`; [content_series.md](content_series.md)): the `joint` values for c to e, the curves of c and d, and the `rates` stage's observed shares for a and b (`content/plain_shares.observed_shares`; from `--rates-dir` when it is given, by default the run's own), and f's held-out gains from the run's one held-out stage (`series_run_reader.only_heldout_dir`) | `tests/scripts/figures/test_generate_figure05.py`, `tests/visualization/test_content_series_panel_drawings.py`, `tests/analysis/replay_models/content/test_plain_shares.py` |
| 6. From one event to the next: how SWR and no-SWR events at the wells follow the events before them in the visit | The two kinds are drawn in their colors; the legend names the kinds with their numbers of events in the rate series' rows (`plain_rates`), as before the split. Color names the kind of the event whose rate, odds or content is drawn; the kind of a past event is said in words (a's titles) or by a line style (b). A thin line or a dot per animal and the mean over the animals; a model's reading on a log axis, with the simultaneous 95 % band over the animals (a curve) or the 95 % interval over the animals (a coefficient). a: the rate after a past event, from the rate series' model with every term (`joint`, animal fits), by the time since the past event's end (0 to 0.5 s), two cells on one ratio axis: after a SWR event, the SWR rate (same kind) and the No SWR rate (other kind); after a No SWR event, the No SWR rate (same kind) and the SWR rate (other kind). b: the kind of the next event: the odds that an event is a SWR event (the kind model) after a SWR event (dark gray, solid) and after a No SWR event (gray, dashed), against no past event, each named in the panel; the kind model is fit apart from the two rate models, so its curves agree with the ratio of a's two curves within their bands, not exactly. c: the overlap of an event's content with the previous event of its kind in the visit, less chance (the same overlap over pairs of events of different visits of the session at the same well), by the time from the previous event's end to this event's start, in cells of 0.25 s from 0 to 2 s (`content.checks.successive_overlap`), the dashed line at 0, named "chance". d: the model with the previous event's arm (`joint:prev`): the odds ratio for an arm that held all of the visit's previous event's content against an arm that held none of it, for the previous event of the same kind and of the other kind, on one odds axis. e: prediction of held-out data by the terms a to d test, two close cells on the held-out axis every figure shares, each titled with its family ("Rate of events:" and "Content:" above the family's held-out title): the rate series' clustering of a kind and the other kind's events (`rate.comparison.FIGURE6_HELDOUT_TERMS`, held-out visits) and the content series' previous event (`content.comparison.FIGURE6_HELDOUT_ENTRIES`, held-out events). The rate's reward history and its drift over the session are S4's; S4p and S5p draw every held-out term. It was Figure 5 until 2026-12-04, with the same letters. | `scripts/figures/generate_figure06.py` | the summaries of the rate series run `pinned_runs.RATE_SERIES_RUN` (the plain rates and the history curves; [rate_series.md](rate_series.md)) and of the content series run `pinned_runs.CONTENT_SERIES_RUN` (its units, the `joint:prev` values, and the `rates` stage's successive overlap, from `--rates-dir` when it is given, by default the content run's own; [content_series.md](content_series.md)), and their held-out stages (the rate run's `pinned_runs.RATE_SERIES_HELDOUT`, or the named run's one stage; the content run's one stage) | `tests/scripts/figures/test_generate_figure06.py`, `tests/visualization/test_rate_series_panels.py`, `tests/analysis/replay_models/content/test_checks.py` |
| 7. mPFC units around SWR and No SWR events | A draft: it reads draft runs of the mPFC model series, and the values the text cites from them are pending in the mPFC summary (`series_*`, `reported/mpfc/series.py`) ([mpfc_series.md](mpfc_series.md), "Figure 7", has each panel's source). a: example units, a raster by kind, the observed rate under the model's, and the fitted kernels; b: every unit's kernel for each kind, the units in one order; c: how alike the two kinds are per unit; d: the spread of the units' responses over time and the responding units' peak times; e: the share of units responding to each kind and to SWRs without a non-local event; f: the held-out gain of the comparisons of the kinds, a dot per animal; g, h (their own row): the share of units whose response depends on content and on reward, and the held-out gain of each. Drawn to the standards of Figures 1–3 (the publication style, one column grid, letters by row and column, `check_placement` and `check_journal_limits`: saved about 19.8 cm tall, inside the 20 cm limit) and to those of Figures 3 to 6 that apply to it (below): saved at the journal's full width (`fit_full_width`, `check_full_width`), the kinds' legend with each kind's number of events (`draw_kind_legend`, with a third entry for the SWRs without a non-local event), the bands (`draw_band`), a dot per animal. It carries no draft mark: every epoch its run reads is among the register's analyzed epochs | `scripts/figures/generate_figure07.py` | the stored tables of two runs under `replay_content/models_mpfc_series/`: the real fit (`--run-dir`, `draft1__response-real`: summaries, checks, cohort files) and the cross-validation (`--heldout-dir`, the settings folder of `draft2cv__response-real`: the held-out summary), from `scripts/replay_models/mpfc/` | `tests/scripts/figures/test_generate_figure07.py` |

**The data subset of Figures 2 and 3** (and of the events summary,
`paper/reported/events.json`, and the gamma supplementary figure). Every event
panel is over the immobile non-local events that start inside a well visit,
from the first nose-poke in at a well to the final poke-out there:
`visit_context` `in_visit` or `spans_visit_end`, and no later than the cap on the
time since the visit's first poke-in (60 s, `analysis/constants.py:VISIT_TIME_CAP_S`,
the lead's decision of 2026-12-06), selected once, where the canonical event table is
read, by `analysis/event_definition/cohort_selection.py:select_analyzed_events`. Figure 2
checks the whole table against the decode frames first, then selects. A stored
per-event output (participation, the content's time bins, the start distance,
the gamma per event) is read over the selected events
(`cohort_selection.select_events_in`); one that is a statistic over events (the
property bootstrap, the one-class-or-two tests) is made over them by its
producer. Time and SWRs count only inside the analyzed visit time (a well visit, up to
the cap after its first poke-in;
`analysis/event_definition/well_visits.py:in_analyzed_visit_time`, the visits read from
the session cache by `analysis/behavior/covariates/visit_intervals.py:analyzed_visits`):
the quiet rest of the brain-state reference, of the rest-theta windows and of
the gamma reference, the immobile time bins of Figure 2i, and the SWRs and other
detectors' events of Figure 2c and 2e, which count when their first sample is
inside a visit (running, the theta-like benchmark, is the epoch's running
wherever it is). Each producer re-run over the subset records the rules it was
made under in its manifest (`rules`, the one record of the analysis rules:
`analysis/event_definition/analysis_rules.py`,
[design/2026-12-10-rules-record.md](design/2026-12-10-rules-record.md)), and one
whose content depends on the visits the digest of the session-cache entries it
read them from (`session_cache.session_cache_record`) and their turned-around
constants (`rules.visit_end_rules`); Figure 2 and the gamma figure refuse a
reference made under other rules than the paper's, before the rules were
recorded, or from other visits than the current cache's
(`cohort_selection.time_mask_staleness`), and the events summary marks the values
read from one pending. What another inventory leaves out (question 2b.2) is over
the selected non-local events and the non-local detector's exposure inside a
visit (`scripts/detector_comparison/measure_exposure_in_well_visits.py`, which
rebuilds the inventory comparison's exposure from its stored tables and refuses
one that is not the stored one).
The participation run (`event_participation/`) keeps a row for every event and
draws each event's Local-rest control wholly inside one well visit
(`analysis/event_evidence/participation.py:CONTROL_RULE`); it records its rules
(`rules`) and its settings the control rule, its inputs the session-cache digest, and the summary
marks the participation values pending when either is not current. The
held-out tetrode run takes its controls from the participation tables, so its
values say which controls they were made with.
The summary counts the events of every well-visit label, kept and left out
(`events.json`, `events_label_*`, `*events_in_subset`, `*events_left_out`).
The spike-evidence run (`event_spike_evidence/`) scores every event and every
matched quiet window; each scored event is one of the event table's, matched to
its `event_id` by epoch and start time
(`analysis/event_evidence/spike_evidence.py:with_event_ids`, an event without a
match is an error), and the summary reads the selected events and the quiet
windows whose first sample is inside a visit (`in_analyzed_subset`;
`*_left_out` counts the others). The held-out test split by SWR
(`scripts/event_evidence/split_state_evidence_by_swr.py`) reads the decoder's
immobile Non-Local bouts whose first sample is inside a visit, and every running
bout, each with its matched window (`state_evidence.mark_bouts_in_well_visits`);
the matched windows were
drawn from all of the epoch's time in the bout's regime, so some of the kept
bouts' windows start outside every visit, which its provenance counts
(`bouts`, with the bouts kept and left out per state, SWR label and regime;
`events.json`, `heldout_*_bouts_*`).

Figure 1 needs no data. Figures 2 to 7 and Supplementary Figures S1, S2, S3 and S5
read stored outputs under the processed-data root
([reproduce.md](reproduce.md#requirements)); the lab's Spyglass database is read by
the scripts that make those outputs, and among the figure scripts only by
Supplementary Figure S4's (beam breaks and pump onsets).

The figures of the events and behavior (Part 3 of the question list) are drawn from the pinned runs of the rate
series (`pinned_runs.RATE_SERIES_RUN`) and of the content series (`pinned_runs.CONTENT_SERIES_RUN`), the runs of the
rebuild of 2026-12-12, whose values the behavior summary reports. Since the lead gave each respect in which the text compares the kinds one figure (2026-12-06), the
rate models are drawn in Figure 4, Figure 6 (a, b and e's first cell) and the supplement S4, and the
content models in Figure 5 (a to f), Figure 6 (c, d and e's second cell) and the supplement S5. A script takes another
run to draw in place of the pinned one: Figure 4 `--rate-run-dir`, Figure 5 `--content-run-dir`, Figure 6
both, and S4 and S5 `--run-dir`, each drawn with
the run's one held-out stage (the pinned rate run with `pinned_runs.RATE_SERIES_HELDOUT`); each also takes `--rates-dir`, a folder whose `summaries/` hold the `rates` stage's tables,
by default the run's own. Each figure's `.provenance.json` names the run it was drawn from, which can be newer
than the pinned run the behavior summary reads. A main figure that does not
exist yet is drawn in the PDF as a framed box naming its script. When a figure is
final, add it to `.gitignore` as an exception, as Figure 1 is
([paper/README.md](../paper/README.md#figures)).

What the captions of the rate panels (Figure 4a to f, Figure 6a and b, S4) must say when they are written (each
was told to the lead as a caveat of a panel of the old Figure 4): the bands are simultaneous 95 % bands over the
animals, and a triangle marks where a mean curve leaves an axis; Figure 4a to c are observed rates with nothing
adjusted, thin lines are animals, and the mean is over the animals that have a rate in the cell (no minimum
count; after about 2 s the unrewarded lines rest on few visits); in S4m the dashed drop and the fitted curve may
differ by a level of up to about 0.035 log, so only their shapes compare; Figure 4f, Figure 6e and S4p show every held-out visit (5 folds
of blocks of 5 visits, the curves' penalties chosen by REML in each fold); the reward effect is quoted as the
reward curve averaged over the times at which events of the kind start, not as the reward level (D51). In
S4a the covariate tracks begin when the animal first becomes still, because the model has rows only for
at-risk time; the non-local probability and the ripple power show the maximum in 20 ms windows; the
non-local probability is also high while the animal runs, where no event is counted; the two products
(reward by time since arrival, reward by value) follow from tracks that are shown; the event-history terms
are not drawn there (Figure 6a, b); the stretch was chosen by stated criteria in code. In S4h there is no
summary over animals, because a well number is not known to be the same place in every animal's rig.

### Standards of the figures

Figures 1 to 7 and Supplementary Figures S1 and S3 to S5 share these standards
(Figures 1, 2, S1 and S3 since 2026-12-05; the width, the kinds' legend and
the records apply to every one of them, the model panels' standards to those
that draw a model). Each one
has one owner in `visualization/series_figure_standards.py` (the width's are in
`publication_style` and `panel_layout`). Do not set them in a figure script.
The rate panels are in `visualization/rate_series_panels.py` (S4's too), the content
panels in `visualization/content_series_panels.py`, Figure 6's c to e in
`visualization/event_to_event_panels.py`, and S5's own panels (b to n and
q) in `visualization/content_supplement_panels.py`. What S4a and S5a draw over
their stretch of visits is read by `visualization/covariate_stretch.py`. The figures and the
summary builders read a series run through one reader,
`analysis/replay_models/series_run_reader.py`, which refuses a run not read
whole (`check_complete`) or a held-out stage of other fits (`check_same_fits`).
Each family's pinned held-out stage is `paths.series_heldout_dir`; a run named
on the command line has its one stage (`series_run_reader.only_heldout_dir`).
A figure takes both from `series_run_reader.series_run`.

- The width: every figure and every page is saved at the journal's full page
  width, 17.2 to 17.4 cm (Neuron: 17.4 cm; the lead, 2026-12-05). A figure is
  made at `publication_style.FULL_WIDTH_IN` (17.3 cm) and, once its panels
  are drawn and before its letters are placed, its width is fitted so that
  the saved file (cropped to what it draws, with the saving margin) is 17.3 cm
  wide (`panel_layout.fit_full_width`): the axes keep their shares of the
  width, so the added width goes to the panels, the text keeps its size and
  the height does not change. The script refuses to save a figure outside the
  range (`publication_style.check_full_width`, which checks the journal's
  limits of `check_journal_limits` from the same measurement). The saved width was not the
  nominal 6.5 in before: `save_figure` crops to what the figure draws, so a
  label past the right edge widened it and an empty left margin narrowed it.
  A figure that places panels by what they draw places them again at each
  width (`fit_full_width`'s `relayout`: Figure 1's state diagram keeps its
  shape, Figure 2's track, decode and bottom rows follow its grid). Before
  2026-12-05 Figures 1, 2, S1 and S3 were saved 17.19, 17.28, 16.98 and
  16.85 cm wide.
- The record: every figure saves `<figure>.provenance.json` beside itself,
  made by one function, `figure_utilities.figure_record` (written by
  `write_figure_record`, or by `save_checked`), with one schema:
  - `figure`: the figure's name (`figure02`, `supp_figure04`), its folder's;
  - `produced_by`: the script, relative to the repository;
  - `git_commit`: the commit it was drawn at, `-dirty` when a tracked file
    differed (`runs.provenance.described_commit`; read before the figure's
    files are saved);
  - `draft`: true or false, and for a draft `stale`, why its stored inputs are
    stale (empty when none is; `DraftReading.stale_reasons`);
  - `inputs`: what it read, one entry each (`figure_utilities.input_record`):
    a file's `path` and `sha256` (`runs.io.file_record`), with `git_hash`, the
    commit of the stage that wrote it, when it has a provenance sidecar (a
    series run's tables); a folder's `path` and the sha256 of its
    `manifest.json` (`manifest_sha256`; its files are not hashed, so a record
    stays quick); a set of files as `runs.io.files_record` gives it (its
    count and one sha256). A path is relative to the repository when under
    it, else relative to the data root after `$CSR_PROCESSED_DATA_DIR/`
    (`runs.io.rel`), never absolute; a stale reason names its input the same
    way;
  - `details`: what else the figure records, as it has it: the runs it read
    and their held-out stages, the example session, the stretch drawn, the
    simulation's settings and seeds (Figures 1 and S1), the mPFC reader's
    record and the units drawn (Figure 7), and for a draft the mark's sentence
    (`draft_note`) and the epochs read (`epochs_read`).
  `tests/repository/test_figure_records.py` checks every committed record
  against the schema and for absolute paths. Figure S5's decode results
  (`results.nc`, several gigabytes) are named in its details, not hashed.
- The kinds' legend: one strip at the top of a figure that draws SWR and No
  SWR events (not Figure 1 and S1). It names each kind
  with its number of events ("No SWR (n = 37,735 events)"), counted from the
  source the figure's panels read: the selected events of the event table in
  Figures 2, 3 and S3 (`events_in_table`), the rate series' rows in Figures 4 and 6 and S4
  (`plain_rates`, `events_by_kind`), the content fits of the model with every
  term in Figure 5 and S5 (the run's `units` table,
  `content_series_panels.events_in_fits`). It sits `KIND_LEGEND_GAP_PT` above
  the highest thing the figure draws (the first row's titles and letters).
  Owner: `draw_kind_legend`, the counts given by the caller. Call it last,
  after the letters. No panel names the two kinds again (Figure 2g's legend
  names only its dashed line, 2j and S3b and c none); names of other groups
  in a panel (detectors, decoders, overlap classes, axis categories) stay.
- The animals: every state a panel draws has a thin line (or a dot) per
  animal beside its mean, the unrewarded visits' dashed as their mean (the
  lead, 2026-12-05: "the standard of the project"). Never leave an animal's
  line out to make a panel cleaner; a line that leaves the axis is marked at
  its edge (`mark_lines_off_axis`).
- The held-out panels: one y label (`HELDOUT_YLABEL`, "Held-out gain (nats per
  event)"), one axis (`HELDOUT_AXIS`: linear within 0.001 nats per event of
  zero, log beyond, one set of limits and ticks: -0.1 to 0.5, the ticks at
  -0.1, -0.01, -0.001, 0, 0.001, 0.01 and 0.1; the lower limit was -0.04 until
  2026-12-13, when Figure 5f's difference of SWR less No SWR reached it), and one title per family
  (`HELDOUT_TITLES`: "Prediction of held-out visits" for the rate models,
  "Prediction of held-out events" for the content models). A panel that holds
  both families names each in its cell's title (Figure 6e: "Rate of events:"
  and "Content:" above the family's title). Owner: `draw_term_gains`.
- The value cells: No SWR, SWR and "Ratio, SWR to No SWR"; a dot per animal,
  the mean and its interval; the dashed line at 1; the y label of the family
  (`VALUE_YLABELS`: "Rate ratio of events" or "Odds ratio of content"); the
  contrast in the title. Owner: `draw_value_cell`. Each figure lays a value
  cell out `VALUE_CELL_WIDTH_IN` wide (before the width's fit, which changes
  it by a few percent) (its model rows' widths are in inches,
  from `ROW_WIDTH_IN`).
- The visit clocks: every cell on a clock is labeled "Since arrival (s)" (0 to
  8 s) or "Until leaving (s)" (3 s to 0), on two lines. Owner: `CLOCK_LABELS`
  (and `VISIT_AXES`). The model's clock curves are read and banded only inside
  these ranges (`series_form.in_drawn_range`; the lead, 2026-12-10), and each
  point of a clock curve over the animals carries the animals with data at or
  past it (`n_animals_reaching`) and, only from a run with day fits, the
  recording days (`n_days_reaching`; [rate_series.md](rate_series.md)); no
  figure draws them yet.
- The bands of a model's curve: a light fill (`BAND_ALPHA`) and dotted edges
  (`BAND_EDGE_LW`, `BAND_EDGE_STYLE`), so that two overlaid bands stay apart.
  Owner: `draw_band`.

- Draft renders: a figure whose event inputs were made before the canonical
  tables' rebuild (`event_speed/`, `content_mass_along_arms/`: 242 epochs,
  while the register analyzes 238) refuses them, unless its script is run
  with `--draft` (Figures 2, 3, S2 and S3; the lead, 2026-12-05: the renders are
  committed as marked drafts until the rebuild; Figure 2's
  `event_trigger_windows/`, `event_tetrode_holdout/`, the held-out event run,
  the counts by signal and the event features run hold 242 epochs). A draft reads the register's
  analyzed epochs only: the event table's events of those epochs and those
  epochs' files of the per-epoch inputs (`visualization/draft_inputs.py:DraftReading`,
  `epoch_register.analyzed_epoch_files` with `draft`). The figures check the
  manifests of the per-epoch runs they read as the events summary checks them
  (`cohort_selection.output_staleness`): a stale run is refused without the
  option and read with it. Figure 2's readers take the option too
  (`epoch_measurements.read_trigger_windows`, `read_checked`,
  `heldout_runs.read_figure_restriction`, `runs.io.read_complete_run`, with `draft`), and
  its participation run and held-out event run are recorded as stale, not
  refused, in a draft. S2 reads the same way; its calibration bins (panel a)
  are a summary over 242 epochs that cannot be read in part, so a draft draws
  them as stored and records those epochs as a reason. A draft carries a mark, small and gray, under
  everything it draws, inside the saved page: "Draft: event inputs made
  before the table rebuild (the 238 analyzed epochs)"
  (`publication_style.draw_draft_mark`, `draft_note`); its record says it is a
  draft (`"draft": true`) and why a run it read is stale (`"stale"`, empty
  when none is), and holds the sentence and the epochs read in its details. Without the option
  nothing falls back: the script refuses. S4 and S5 read no such input and are real renders,
  as are Figure 1 and S1 (a simulation, and S1 a tracked CSV).

Text sizes and line widths come from `publication_style.set_publication_style`
and are checked by `check_journal_limits` (by `check_full_width` for a
full-width figure); the letters follow convention 10 of
[development.md](development.md).

Every figure script calls `publication_style.check_placement` before it saves,
in Arial and in DejaVu Sans (the font of a machine without Arial, the tests').
It refuses a figure in which two panels' drawings overlap or a text runs into
another (`crowded_texts`). Every text the draw paints is checked, a text of
several lines too, each of its lines as its own rectangle. Two lines side by
side need `TEXT_GAP_PT` (2 pt, about a space between words at 6 pt) between
them, two numbers such as tick labels `NUMBER_GAP_PT` (0.5 pt); lines one above
the other, the entries of one legend or packed label, and a panel letter need
only not overlap (by more than `TEXT_OVERLAP_PT`). The message names each pair,
its panel and the room between them in points. A data line of an axes that
crosses the letters of one of its texts (their outlines, `texts_on_lines`) is
warned of, not refused: a label inside dense data may have no place off every
line. Figure 7 and Supplementary Figure S2 call it with `strict=False`, the
check before 2026-12-05 (texts of one line, held only to not overlapping),
until their labels are apart.

## Supplementary figures

`paper/main.tex` includes Supplementary Figures S1 to S5 after the main
figures. Each script's docstring describes its panels. S2 and S3 render only with
`--draft` today ([reproduce.md](reproduce.md#current-state)); S4 and S5 are drawn
from the pinned series runs.

| Figure | Script | Reads | Output |
| --- | --- | --- | --- |
| The companion to Figure 1: the Widloski & Foster sliding-window detector on the same simulated run, and on replays swept over path length and duration. A real render at the journal's full width; `supp_figure01.provenance.json` records the commit, the simulated recording's settings and seeds and the sweep summary's sha256 | `scripts/figures/generate_supp_figure01.py` | the replay sweep's summary `paper/reported/inputs/detection/detection_sweep_summary.csv` (`scripts/detection/sweep_memoryless_detection.py`, step 7 of [reproduce.md](reproduce.md#the-full-rebuild)); it simulates the recording of panel a. No lab data | `paper/figures/supp_figure01/` |
| Figure 2's supplement (S2), in six rows. a: the decoder's states calibrated by held-out spikes per spike inside the well visits (Local, Continuous, Fragmented on one axis); b: MUA around the start of No-Spike periods; c: how the immobile time inside the well visits is spread over non-local probability, a line per animal and their mean on a log axis, the event rule's cut (0.8) marked (`nonlocal_probability/`, `scripts/decoding/measure_nonlocal_probability.py`; the shares at most 0.2, between 0.2 and 0.8 and above 0.8 are reported values); d: how far the decoded place is from the animal against the Local probability over all analyzed time, a line per animal (the median over its sessions of each session's median) and their mean (the decoder-quality run's table; not a calibration); e: the percent of time in each decoder state (Local, No-Spike, Continuous, Fragmented) while the animal moves (faster than 4 cm/s, all analyzed time; filled dots) and while it is still inside a well visit (open dots), a dot per animal and the mean over animals as a bar (`quality_metrics.animal_state_fractions` of the decoder-quality run's sessions; the `state_fraction_*` values; it replaces the decoder-validation figure's stacked bars, retired 2026-12-06); f: the share of events with no SWR, and the events, at other settings of the event rule (probability threshold, minimum duration 16 to 100 ms) and of the SWR detector (threshold, 0 to 6 z); g: each event against its SWR, nine rows (same start and end, within 10 ms; one bound apart: starts later, starts earlier, ends earlier, ends later; both apart: shorter at both ends, longer at both ends, starts and ends later, starts and ends earlier), each with a small drawing of the case, a bar of the mean over animals, a dot per animal and the percent; h: non-local time against MUA, in Figure 2i's format, its top strip confident Local against confident non-local time; i: Figure 2j's first comparison (over the animal's place) over all bins, bins with a spike and silent bins; j: Figure 2k's gain outside SWRs, then only farther than 100, 250 and 500 ms from every SWR (the shares of that gain and the gain at well-sampled places are reported values for the text, not drawn); k: Figure 2g's traces around event starts, a line per animal and class (each animal's median over its epochs of each epoch's median over its events; Figure 2g's line is their mean); l: the posterior's spread, the percent of events by the 95 % HPD length (each event's mean over its bins) on a log axis, a line per animal and their mean, with the 50 cm cut of the hpd_tight_* values marked; m: Figure 2k's decoder comparison with a fourth decoder, SWR-allowed (every state inside SWRs, only the local states outside), from `event_nonlocal_restriction_heldout_events` (the restriction run scores all four decoders); n: Figure 2e for every ordered pair of detectors, a shaded table of the percent of each detector's events (a row: the non-local detector, then Figure 2e's seven) that an event of each other detector (a column) overlaps, the mean over animals of each animal's mean over its epochs, over the events that start inside a well visit (`analysis/detector_comparison/agreement_matrix.py`; its non-local row and column are Figure 2e's values, the other pairs are drawn and not reported). The low-rate places (the low-rate values), Figure 2j's second comparison by the width of the decoded place (the shared-content values) and the step test at the SWR threshold (the step values) are reported values with no panel. b to h follow Figure 2's averaging rule: b animal-balanced as Figure 2g, c's, d's and f's bold lines and e's and g's bars the mean over animals of each animal's value, h as Figure 2i. Reads `state_calibration_in_visits/` (a, `scripts/event_evidence/summarize_state_calibration_in_visits.py`), `event_trigger_windows/` (b, k), `nonlocal_probability/` (c), `decoder_quality/` (d: `calibration.parquet`; e: `sessions.parquet`), `event_rule_sweep/` (f, `scripts/event_properties/sweep_event_rule.py`), the canonical event table (g, l), `nonlocal_by_signal/` and `state_by_signal/` (h), `event_tetrode_holdout/` (i), `event_nonlocal_restriction_heldout_events/` with the restriction and per-bin facts runs (j, m), and the event features run's pair memberships with its inventory run's directional table and the session cache's visits (n, as Figure 2e); a stored output is refused, as the events summary marks its values pending, when it is not current. Tests: `tests/scripts/figures/test_generate_supp_figure02.py`, and of its readers (`visualization/events_figure_inputs.py`) `tests/visualization/test_events_figure_inputs.py` | `scripts/figures/generate_supp_figure02.py` | the stored outputs named at the end of its description, made by `scripts/event_evidence/`, `scripts/event_properties/` and `scripts/decoding/` (steps 6, 8 and 9 of [reproduce.md](reproduce.md#the-full-rebuild)), the event features run of `scripts/detector_comparison/run_event_features.py` (panel n; step 5d), and the canonical event table | `paper/figures/supp_figure02/` |
| Figure 3's supplement (S3), in four rows that follow Figure 3's text. a: six example events of the example session, three with no SWR whose content stays at one remote place and three with an SWR whose content extends, each a column as in Figure 2b (ripple trace, spikes, decoded position with the animal's and the track, state probabilities); b: the speed of each event's position distribution (the transport-slope speed: the slope, at least 0, of the earth mover's distance on the track between the Continuous-state distributions of two time bins against their lag, 10 to 20 ms), the percent of a class's events at or below each speed, a line per animal and their mean, over the events that have one (`event_speed/`); c: the share of each kind's content time at a remote well and at the animal's own well, each animal's two kinds joined by a line, the animals' mean and its 95 % interval; d: the share of each kind's events that represent no well, one well, and two or more (a well holding at least a tenth of the event's content time), the animals' mean and each animal; e: the share of each kind's content time in the animal's own patch and in the other two, at the wells and off them; f: the share of each kind's events whose content spans one patch, two and three (a patch holding at least a tenth of the event's content time); g: the share of each kind's events whose content starts, and ends, near the animal and at a remote well (the decode's most probable place at the first and last time bin, `content_along_arms/`); h: the mean share of an event's content time at a remote well by the event's spatial extent, a line per animal and their mean (c to f and h from `content_mass_along_arms/`; bars the animals' mean, dots the animals); i, j: slow and fast gamma around the starts of SWR and no-SWR events, drawn as Figure 2g draws ripple power and theta (the mean over animals of each animal's median trace, with the quartiles as a band), against the band's quiet-rest and running levels (`event_gamma_trigger_windows/`, from `scripts/event_properties/measure_gamma_trigger_windows.py`: the windows are made as Figure 2g's are, on `event_gamma/`'s per-bin power, and one that touches excluded time is left out). The legend above the panels names the kinds with their numbers of selected events (b and c no longer name them). The committed render is a marked draft (`--draft`); `supp_figure03.provenance.json` records each input with the sha256 of its file or manifest | `scripts/figures/generate_supp_figure03.py` | the canonical event table; `example_session/` (`scripts/decoding/store_example_session.py`); in `scripts/event_properties/`: `event_speed/` (`measure_event_speed.py`), `content_mass_along_arms/` and `content_along_arms/` (`measure_content_mass_along_arms.py`, `measure_content_along_arms.py`), `event_gamma/` (`measure_event_gamma.py`) and `event_gamma_trigger_windows/` (`measure_gamma_trigger_windows.py`); the decode of the example epoch | `paper/figures/supp_figure03/` |
| The rate models' supplement (S4; a draft, as the rate panels of Figures 4 and 6). a: the covariates of the rate models over 12 consecutive well visits of one session on real time, read from the model's own rows (the stretch is chosen by stated criteria in code and recorded in the figure's provenance): the animal's linearized position on the track (points, over the arms' ranges tinted by patch), with the project's two keys (the 2D track graph over the session's head positions, wells numbered, and the linearized track strip beside the position row, each arm in the same color in both), its speed, the well visits, the beam breaks and the pump onsets (the DIO record, read through the project's loaders), the decoder's non-local probability with the 0.8 line of the event rule and the ripple power with the detector's threshold and the detected SWRs (each the maximum in 20 ms windows), the event starts of each kind (counted only inside a well visit while the animal is still), the reward on this visit, the two clocks, the value and uncertainty of the visited well, the three counters, and for each visit the outcomes of its ten earlier visits (the event-history terms are not drawn here: Figure 6a, b); b: the model's ratio of the rewarded to the unrewarded rate over the time since arrival, with bars under the axis where every animal has events of the kind in both reward states; c: the model's time course of a visit; d: the value of the visited well (the value-only model); e: its uncertainty (the variant `joint:unc`; a run without that fit shows the note "Not in this run"); f: the rate after a rule change; g: during a stay in a patch; h: each animal's rate at each well against the mean of its wells (no summary over animals); i: the held-out gains of the variants of the joint model against it (`rate.comparison.SUPPLEMENT_HELDOUT_TERMS`: with the uncertainty, with value as a smooth, with the evidence count), on S4p's axis. A second file, `supp_figure04_page2`, shows the events themselves as rasters (the lead, 2026-12-02: in the supplement for now), from the run's `rates` stage (`analysis/replay_models/rate/event_rasters.py`): j: every visit of every animal aligned to arrival, each kind in its own cell, rewarded visits above unrewarded ones, each block sorted by the visit's length and pooled into 200 row-bins, a pixel the starts per second over the visits still at the well, with the observed rates under it; k: the same aligned to leaving; l: one session, a row per visit and a short line at each event start, the session chosen by a stated rule (`event_rasters.choose_example_session`). The unrewarded visits are short (median under about 1 s), which the density images show. A third file, `supp_figure04_page3`, holds the rate panels that no main figure draws since the lead regrouped the figures by subject (2026-12-04; Figure 4d's model cell and 4h to j before): m: before leaving, the model's leaving curve of each kind with the drop the event rule alone gives (dashed; `event_rule_drop.drop_over_animals`); n: the reward on each of the ten earlier visits, by visits back; o: the drift over the session, to visit 180; p: the gain of each of nine terms in predicting held-out visits, in the order of the steps (`rate.comparison.HELDOUT_TERMS`; the uncertainty is not among them since decision D53: its gain is in i) (nats per held-out event; 5 folds of blocks of 5 visits in a row, the curves' penalties chosen by REML in each fold; every held-out visit), No SWR then SWR, a dot for each animal and the mean over animals with its interval, read from the held-out stage `pinned_runs.RATE_SERIES_HELDOUT` | `scripts/figures/generate_supp_figure04.py` | the rate series run `pinned_runs.RATE_SERIES_RUN` (its cohort rows, `summaries/` and `rates` stage) and its held-out stage `pinned_runs.RATE_SERIES_HELDOUT` ([rate_series.md](rate_series.md)); the example epoch's decode frame and environment; the lab's database for the beam breaks and pump onsets (`data_loaders.events.load_dios`) of panel a | `paper/figures/supp_figure04/` |
| The content models' supplement (S5; a draft, as the content panels of Figures 5 and 6; panel a fills the first page, panels b to j are a second file, `supp_figure05_page2`, and panels k to q a third, `supp_figure05_page3`; k to n are the model's curves that Figure 5 b and d showed until 2026-12-03, each with its curve of SWR over No SWR (each animal's line, the mean and its simultaneous band; the `kind` "SWR minus No SWR" of the curve's summary, a labeled empty cell for a run without it): k the current arm against a well arm of another patch by the time since arrival (`place_clock_curves` of the current place), l the same by the time until leaving, m the reward effect on the current arm by the time since arrival, n the arms not visited recently, the data: the observed share of an event's content on one visited other well arm by the trials since its well's last visit (cells of 5 trials, 0 to 50; `plain_shares.observed_recency_shares`) with the model's fitted share, and beside it the model's ratio of SWR to No SWR of the recency curve (the curve itself is Figure 5d since 2026-12-04); o and p were Figure 5c and 5h until the lead regrouped the figures by subject, 2026-12-04). b: the content-weighted rates on rewarded visits in the five classes of arm (the model's places), stacked; c: the reward-history curve and the familiarity curve (on the well arms of the other patches); d: the drift over the session on the current arm, the patch switch on the patch just left and the rule change on the current arm (each a curve by place); e: the observed share on the previous arm against the share per arm on another well arm, over the visit in cells of 1 s, on a log axis with the line at 1 (`plain_shares.previous_arm_ratio`; Figure 5c until 2026-12-03); f: observed against predicted share (the calibration check), on linear axes; g: the model's curves on the current arm over the two clocks (`clock_curves` of the current place); h: the observed share on the current arm by the event's length, nothing fitted (cells of 25 ms to 0.4 s); i: the held-out gain of every term (`content_supplement_panels.SPLIT_TERMS`): the base steps and each question alone (open) and with every other term in the model (filled), the recency curve and the patch-switch curves one question (the arms not visited recently, decision C12), and the variants of the joint model against it (with the uncertainty on every well arm, with it on the visited far wells, with value as a smooth, with the evidence count, with the first visit after a switch as a step, with the curve before a switch); j: the rate of content about the current arm and the remote arms, rewarded and unrewarded, on a log axis. o: reward, the data: for each of the three classes of Figure 5b a pair of cells (No SWR, SWR), the share of content on the class by the time since arrival in cells of 1 s, rewarded solid and unrewarded dashed, a thin line per animal and the mean, the class's even share dashed, and the model's fitted share per reward state when the run has it (`fitted_shares_by_second`); after about 2 s the unrewarded lines rest on the few unrewarded visits that last that long. p: the gain in predicting held-out events, nine entries in three groups (the base steps; the question terms, each with every other term in the model, with the group "arms not visited recently" (decision C12 as changed by C14: the recency curve and the patch-switch curves); the previous event), No SWR then SWR, a dot per animal and the mean over the animals with its interval, on the held-out axis every figure shares. q: value: the odds that content is on an arm whose well has value 1 against value 0 (`value_arm`, per raw unit), value alone (`Q-value`) and with every other term (`joint`), two value cells on one odds axis; the rows of the behavior summary's `content_series_value_*` values; the rate models' value is S4d. a: the outcome and the covariates of the content models over five consecutive well visits of one session on real time, read from the model's own rows; no content model is fitted for it. The stretch is its own (not Figure S4a's), chosen by stated criteria in code (`content_covariate_diagram.choose_content_stretch`) and recorded with the number of candidates in the figure's provenance: every visit has an event, both kinds are present, there is a change of patch, a rewarded and an unrewarded visit, events with content on more than one arm, and every leaf arm already has earlier visits, so that the history strips are not empty. From the top: the decoded posterior over linearized position (the sum over the Local and the two non-local states, as Figure 2a; the maximum in windows of one pixel, 22 ms) with the animal's position as points and the project's two track keys; the well visits and the event starts of each kind; each event's share of content on the nine arms, a column of nine cells at the arms' places on the posterior's axis, with a mark of its kind (a column sits at its event's start; columns too close to stand side by side are shifted in time order, here by up to 0.8 s); then one strip per arm covariate, nine rows in the same order, one block per visit: the role of the arm, the reward on the arm's last visit (the model uses the last ten), the number of the last ten earlier visits to the arm that exist (familiarity) and the trials since its last visit (both act on the other leaf arms; the current and previous arms are hatched), the value and the uncertainty of the arm's well (leaf arms), and the arms of the patch just left. The visit-level covariates act on the current arm and are drawn in Figure S4a (the caption says so). A visit whose events disagree on a covariate is refused. Tests: `tests/visualization/test_content_covariate_diagram.py`, `tests/scripts/figures/test_generate_supp_figure05.py` | `scripts/figures/generate_supp_figure05.py` | the content series run `pinned_runs.CONTENT_SERIES_RUN` (its `summaries/`, `rates` stage and `checks/summary/calibration.parquet`) and its held-out stage `pinned_runs.CONTENT_SERIES_HELDOUT` ([content_series.md](content_series.md)); for panel a, the event-arm table, the rate run's cohorts and the example epoch's decode | `paper/figures/supp_figure05/` |


The free-standing figures of the older behavior model families (the content
coefficients, the uncertainty content, the three estimators and the old ladder's data
flow) were retired with them on 2026-12-05
([history/2026-12-retired-model-families.md](history/2026-12-retired-model-families.md)).

## Supplementary tables

| Table | Script | Reads | Output | Tests |
| --- | --- | --- | --- | --- |
| S1. Detection and decoding parameters in <!--v:survey.papers-->57<!--/v--> replay studies | `scripts/figures/generate_supp_literature_table.py` | `paper/tables/table_s1_literature_parameters.csv`, the survey (Supplementary Data 1), via `continuum_swr_replay.reported.literature` | `paper/tables/table_s1_literature.tex` | `tests/reported/test_literature_table.py` |

Table S1 needs no lab data. Its values are corrected in the survey CSV ([paper/README.md](../paper/README.md#supplementary-tables)).

## Captions

No caption draft is kept in the repository. Three were, beside their figures, until
2026-11-11 (`paper/figures/<topic>/<topic>_caption.md` for `memoryless_comparison`,
`content_estimators` and `uncertainty_content`; they are in git history). The
content-estimator and uncertainty-content scripts write theirs again when they run;
the memoryless comparison's was hand-written prose for an earlier design of that figure. Its
script checks the verdicts its panels commit to (those about the labeled recording through
`memoryless_sequence/recording_statistics.py`, those about the sweep's timing through
`memoryless_sequence/sweep_statistics.py`, both of which the detection summary reads too). A number in a caption is never typed by hand: in a
markdown draft it is an inline value marker, `<!--v:<summary>.key-->…<!--/v-->`,
which `make reported-values` fills, and in `paper/main.tex` it is the matching macro
([paper/README.md](../paper/README.md#numbers)).
