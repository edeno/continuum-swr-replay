# Figure pipeline

How each figure is made: the script that draws it, what the script reads, where
it writes, and the tests that guard it. Which questions and values each figure
shows is written once, in the question list
(`src/continuum_swr_replay/reported/questions.py`), and listed by figure and panel
at the end of [../paper/reported/questions.md](../paper/reported/questions.md); a
question placed in a figure whose panels are not designed yet is listed under it
unlettered. Each analysis's script is described in [../scripts/README.md](../scripts/README.md).

Run each script from the repository root. Each one writes to its output folder,
most as a PDF and a PNG; `plot_swr_contrast_coefs.py` and the two example
galleries (`generate_inventory_examples.py`, `generate_event_feature_examples.py`)
write PNGs only. `make figures` draws Figures 1–3 and 6 in one go
(`scripts/figures/generate_all_figures.py`); run it only after the full rebuild
([reproduce.md](reproduce.md#the-full-rebuild)), because Figure 6 reads the
Part 4 fits.

## Main figures

`paper/main.tex` draws each one from `paper/figures/figureNN/figureNN.pdf`.

| Figure | Panels | Script | Reads | Tests |
| --- | --- | --- | --- | --- |
| 1. The switching state-space model | a: states and transitions; b: how each state scores the spikes; c: position transitions; d: a simulated run and its decode; e: one example per kind of simulated spiking | `scripts/figures/generate_figure01.py` | nothing: it draws the simulated run of `analysis/detection/simulated_run.py` | — |
| 2. Non-local events and SWRs | a: the decode over a run and the rest after it, with the 2D track; b: six examples (inside an SWR, starts before it, ends after it, two with no SWR, an SWR with Local content); c: the SWRs by content; d: the non-local events by SWR overlap; e: for each SWR definition, MUA and the Widloski detector, the share of its events with non-local activity and the share of non-local events it finds; f: event start and end against the matched SWR; g: ripple power, MUA, theta power and speed around event starts; h: tetrode participation, the share of tetrodes active in the events against their length-matched Local-rest windows (moved from the supplement: the events are population events); i: where the non-local time sits in ripple power, its top strip confident Local against confident non-local time (each class's time over ripple power, from `state_by_signal/`); then in a row of their own, each with a small drawing of its test (`visualization/evidence_drawings.py`): j: do the spikes of a left-out tetrode point to the decoded place? On one axis, its better fit to the decoded place than to 1, the animal's place (the gain over local coding) and 2, another event's decoded place of the same width (the agreement minus the width-matched reference), for no-SWR and SWR events; k: does the decoder need non-local states outside SWRs? The full minus the SWR-only decoder inside and outside SWRs, and, on its own axis, outside SWRs in the no-SWR held-out events and in the other time (the gains over the local-only decoder are for the text). One averaging rule: each animal's value first, then the mean over animals, the animals as dots (c, d, e: each animal's share is the mean over its epochs of each epoch's share, the bar their mean; f: each animal's percent of its event-SWR pairs in a bin is the mean over its epochs of each epoch's percent, the bar their mean; g: each epoch's median and quartiles over its events, and its level between events, each animal's median over its epochs, then the mean over animals; i: each animal's share of bins decoded non-local at each level, and its share of non-local time below the threshold, is the mean over its epochs of each epoch's share, the bold line and the printed percent their mean); counts printed in a panel are totals. | `scripts/figures/generate_figure02.py` | one example session (`--nwb-file-name`, `--epoch-name`; default `parameters.EXAMPLE_NWB_FILE`, `EXAMPLE_EPOCH`): its decode frame (position and SWRs), its decode's results and environment (track graph), and its ripple trace and HPC spikes stored in `example_session/<epoch_id>/` (`scripts/decoding/store_example_session.py`, which alone reads the lab database) (panels a, b); `event_trigger_windows/` (`scripts/event_properties/measure_trigger_windows.py`: panel g, and the frames' event counts the table is checked against); the canonical event table `replay_content/event_table.parquet` (panels d, f); the event features run (c, e); `brain_state_reference` (g); `event_participation` (h); `nonlocal_by_signal` and `state_by_signal` (i); `event_tetrode_holdout` (j); `event_nonlocal_restriction_heldout_events`, with the restriction and per-bin facts runs it was made from (k). A stored output is refused, as the events summary marks its values pending, when it is not current; the canonical table's event counts by SWR overlap must equal the decode frames' | `tests/scripts/figures/test_generate_figure02.py`, `tests/analysis/event_definition/test_swr_source_consumers.py` |
| 3. What SWR and no-SWR events are like | The starting hypothesis is that the two are different kinds of event, so every panel draws them separately; the legend gives each kind's number of events. a: duration, each kind's distribution, its median and each animal's median; b: the mean probability of the Continuous and of the Fragmented state over an event's time bins, the animals' mean and each animal; c: spatial extent, as a; d: replay speed (each event's MAP line-fit speed: the slope, at least 0, of the track distance from its first decoded position against time), as a, and under it the share of events at or below each speed (in a and d the end bin marked ≥ also holds the events beyond the axis); e: each kind's content time per cm along every arm, drawn on the track once per kind against what content spread evenly over the track would give, with the track's center, a junction and a well named; f: content time per cm from the center to the junctions and from the junctions to the wells, the animals' mean over a thin line per animal, the 20 cm next to the center, to a patch junction and to a well marked by a bar along the axis, with each kind's share at a well, against what content spread evenly over the track would give (the dashed line and its share); g: the distance of the content from the animal (each event's mean over its bins), the percent of a class's events within each distance on a log axis, a line per animal and their mean, with 20 cm and 100 cm marked (each class's share under 20 cm, 20 to 100 cm and 100 cm or more are reported values; was the supplement's panel c). Content by which well the animal is at (`content_along_arms.distance_from_animal_shares`) is left to the behavior figure. Slow and fast gamma during the events are a supplementary figure; ripple power, MUA, theta and speed around the events are Figure 2's. The number of arms an event's decoded position touches is in the events summary, in no panel | `scripts/figures/generate_figure03.py` | the canonical event table, `content_mass_along_arms/` (`scripts/event_properties/measure_content_mass_along_arms.py`: each event's posterior mass at each place, the content of e and f), `event_speed/` (`scripts/event_properties/measure_event_speed.py`), and one epoch's decode environment for the track drawn in e | `tests/analysis/event_properties/test_content_along_arms.py`, `tests/analysis/event_properties/test_event_speed.py`, `tests/integration/test_event_speed_simulated.py`, `tests/scripts/figures/test_figure_script_fixes.py` |
| 4. How the rate of SWR and no-SWR events follows behavior (a draft: the run it reads is a draft run and none of its values is reported) | The two kinds are drawn separately and named as in Figures 2 and 3; the legend gives each kind's number of events in the fits. a, b: the observed rate of No SWR (a) and SWR (b) events over the time since arrival at the well, on rewarded visits (from the pump, solid) and unrewarded visits (dashed): events per at-risk second in each cell, nothing adjusted; thin lines are animals, the thick line their mean, drawn where every animal has at least 30 at-risk seconds. c to h are ratios from the model with every term (`joint`), each with the animals' curves, their mean and its simultaneous 95 % band: c the rate before leaving, with the drop the event rule alone gives (dashed); d the reward on each of the ten earlier visits; e the drift over the session, to visit 180; f, g the rate after a SWR and after a No SWR event; h the odds that the next event is a SWR event, from the kind model; i: the gain of each term in predicting held-out visits (nats per held-out event; 5 folds of blocks of 5 visits in a row, the curve penalties held at the full fit's values; every held-out visit), No SWR then SWR, a dot for each animal and the mean over animals with its interval, read from the held-out stage `paths.RATE_SERIES_HELDOUT` (today that of the earlier draft run with the same sessions, models and fits, which the panel checks); one animal's negative gain for the reward on this visit comes from one visit of 18 minutes at one well | `scripts/figures/generate_figure04.py` | the summaries of the rate series run `paths.RATE_SERIES_RUN` (`scripts/replay_models/rate/read_rate_series.py summarize`; [rate_series.md](rate_series.md)): the curve tables, the plain rates, the event rule's drop, and the stored counts of `reward_effect_curves` for panels a and b (`analysis/replay_models/rate/plain_rates.observed_rates`) | `tests/scripts/figures/test_generate_figure04.py`, `tests/visualization/test_rate_series_panels.py`, `tests/analysis/replay_models/rate/test_plain_rates.py`, `tests/analysis/replay_models/rate/test_event_rule_drop.py` |
| 6. mPFC responses to SWR and non-SWR events | The two kinds of event are drawn separately and named as in Figures 2 and 3; here "SWR" is every detected SWR and "No SWR" every non-local event that overlaps none (the two kernels of the joint model). a: one unit's modulation by each kind, over its firing rate around each kind's event starts; b: every unit's modulation by each kind, the units in one order (the time of their SWR peak), on one color scale whose ends are marked; c: population modulation, the mean over animals (unit → session → animal) ± SEM over animals; d: the share of units whose event term improves held-out deviance beyond the matched control's null (bars pooled over units, dots the animals), and the best model per unit. Drawn to the standards of Figures 1–3: the publication style, one column grid, letters by row and column, `check_placement` and `check_journal_limits` | `scripts/figures/generate_figure06.py` | the example session's HPC decode, stops, events and SWRs; the mPFC modulation bundles, `{epoch_id}_mPFC_modulation.pkl` and their `.npy` arrays, from `scripts/pfc/run_pfc_analysis_bandit.py` | `tests/scripts/figures/test_generate_figure06.py` |

**The data subset of Figures 2 and 3** (and of the events summary,
`paper/reported/events.json`, and the gamma supplementary figure). Every event
panel is over the immobile non-local events that start inside a well visit,
from the first nose-poke in at a well to the final poke-out there:
`visit_context` `in_visit` or `spans_visit_end`, selected once, where the
canonical event table is read, by
`analysis/event_definition/cohort_selection.py:select_visit_context`. Figure 2
checks the whole table against the decode frames first, then selects. A stored
per-event output (participation, the content's time bins, the start distance,
the gamma per event) is read over the selected events
(`cohort_selection.select_events_in`); one that is a statistic over events (the
property bootstrap, the one-class-or-two tests) is made over them by its
producer. Time and SWRs count only inside a well visit
(`analysis/event_definition/well_visits.py:in_well_visit`, the visits read from
the session cache by `analysis/event_tables/prepare_data.py:well_visit_times`):
the quiet rest of the brain-state reference, of the rest-theta windows and of
the gamma reference, the immobile time bins of Figure 2i, and the SWRs and other
detectors' events of Figure 2c and 2e, which count when their first sample is
inside a visit (running, the theta-like benchmark, is the epoch's running
wherever it is). Each producer re-run over the subset records
`cohort_selection.ANALYZED_SUBSET` in its manifest, and one whose content depends
on the visits the digest of the session-cache entries it read them from
(`prepare_data.session_cache_record`); Figure 2 and the gamma figure refuse a
reference that records another subset or other visits than the current cache's
(`prepare_data.time_mask_staleness`), and the events summary marks the values
read from one pending. What another inventory leaves out (question 2b.2) is over
the selected non-local events and the non-local detector's exposure inside a
visit (`scripts/detector_comparison/measure_exposure_in_well_visits.py`, which
rebuilds the inventory comparison's exposure from its stored tables and refuses
one that is not the stored one).
The participation run (`event_participation/`) keeps a row for every event and
draws each event's Local-rest control wholly inside one well visit
(`analysis/event_evidence/participation.py:CONTROL_RULE`); its settings record
the subset and the rule, its inputs the session-cache digest, and the summary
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

Figure 1 needs no data. Figures 2–4 need the lab's Spyglass database and the
processed-data root ([reproduce.md](reproduce.md#requirements)).

Figure 4, the events and behavior (Part 3 of the question list), is drawn from a draft run of the rate series: its
files are tracked, and its values are not reported until the run is final and the behavior summary is rebuilt
from it (`paths.RATE_SERIES_RUN`). The content models are Figure 5 and its supplement S5 (the lead, 2026-12-01): Figure 5 is not drawn yet, and S5 has its first panel, the covariate diagram. A main figure that does not
exist yet is drawn in the PDF as a framed box naming its script. When a figure is
final, add it to `.gitignore` as an exception, as Figure 1 is
([paper/README.md](../paper/README.md#figures)).

What the captions of Figure 4 and S4 must say when they are written (each was told to the lead as a caveat of a
panel): the bands are simultaneous 95 % bands over the animals, and a triangle marks where a mean curve leaves
an axis; panels a and b are observed rates with nothing adjusted, thin lines are animals, and the mean is
shown where every animal has at least 30 at-risk seconds; in c the dashed drop and the fitted curve may differ by
a level of up to about 0.035 log, so only their shapes compare; panel i shows every held-out visit (5 folds of
blocks of 5 visits, curve penalties held at the full fit's values), and one animal's negative gain for the
reward on this visit comes from one visit of 18 minutes at one well (D52); the reward effect is quoted as the
reward curve averaged over the times at which events of the kind start, not as the reward level (D51). In
S4a the covariate tracks begin when the animal first becomes still, because the model has rows only for
at-risk time; the non-local probability and the ripple power show the maximum in 20 ms windows; the
non-local probability is also high while the animal runs, where no event is counted; the two products
(reward by time since arrival, reward by value) follow from tracks that are shown; the event-history terms
are not drawn there (Figure 4f, g); the stretch was chosen by stated criteria in code. In S4h there is no
summary over animals, because a well number is not known to be the same place in every animal's rig.

## Supplementary figures

These are not in `paper/main.tex` yet. Each script's docstring describes its
panels.

| Figure | Script | Output |
| --- | --- | --- |
| Decoder validation: the 0.8 threshold, state fractions, calibration, triggered averages, event durations | `scripts/figures/generate_supp_decoder_validation.py` | `paper/figures/supp_decoder_validation/` |
| The companion to Figure 1: the Widloski & Foster sliding-window detector on the same simulated run, and on replays swept over path length and duration | `scripts/figures/generate_supp_figure01.py` | `paper/figures/supp_figure01/` |
| Figure 3's supplement (S3), in four rows that follow Figure 3's text. a: six example events of the example session, three with no SWR whose content stays at one remote place and three with an SWR whose content extends, each a column as in Figure 2b (ripple trace, spikes, decoded position with the animal's and the track, state probabilities); b: the speed of each event's position distribution (the transport-slope speed: the slope, at least 0, of the earth mover's distance on the track between the Continuous-state distributions of two time bins against their lag, 10 to 20 ms), the percent of a class's events at or below each speed, a line per animal and their mean, over the events that have one (`event_speed/`); c: the share of each kind's content time at a remote well and at the animal's own well, each animal's two kinds joined by a line, the animals' mean and its 95 % interval; d: the share of each kind's events that represent no well, one well, and two or more (a well holding at least a tenth of the event's content time), the animals' mean and each animal; e: the share of each kind's content time in the animal's own patch and in the other two, at the wells and off them; f: the share of each kind's events whose content spans one patch, two and three (a patch holding at least a tenth of the event's content time); g: the share of each kind's events whose content starts, and ends, near the animal and at a remote well (the decode's most probable place at the first and last time bin, `content_along_arms/`); h: the mean share of an event's content time at a remote well by the event's spatial extent, a line per animal and their mean (c to f and h from `content_mass_along_arms/`; bars the animals' mean, dots the animals); i, j: slow and fast gamma around the starts of SWR and no-SWR events, drawn as Figure 2g draws ripple power and theta (the mean over animals of each animal's median trace, with the quartiles as a band), against the band's quiet-rest and running levels (`event_gamma_trigger_windows/`, from `scripts/event_properties/measure_gamma_trigger_windows.py`: the windows are made as Figure 2g's are, on `event_gamma/`'s per-bin power, and one that touches excluded time is left out) | `scripts/figures/generate_supp_figure03.py` | `paper/figures/supp_figure03/` |
| Figure 4's supplement (S4; a draft, as Figure 4). a: the covariates of the rate models over 12 consecutive well visits of one session on real time, read from the model's own rows (the stretch is chosen by stated criteria in code and recorded in the figure's provenance): the animal's linearized position on the track (points, over the arms' ranges tinted by patch), with the project's two keys (the 2D track graph over the session's head positions, wells numbered, and the linearized track strip beside the position row, each arm in the same color in both), its speed, the well visits, the beam breaks and the pump onsets (the DIO record, read through the project's loaders), the decoder's non-local probability with the 0.8 line of the event rule and the ripple power with the detector's threshold and the detected SWRs (each the maximum in 20 ms windows), the event starts of each kind (counted only inside a well visit while the animal is still), the reward on this visit, the two clocks, the value and uncertainty of the visited well, the three counters, and for each visit the outcomes of its ten earlier visits (the event-history terms are not drawn here: Figure 4f, g); b: the model's ratio of the rewarded to the unrewarded rate over the time since arrival, with bars under the axis where every animal has events of the kind in both reward states; c: the model's time course of a visit; d: the value of the visited well (the value-only model); e: its uncertainty (the model with every term); f: the rate after a rule change; g: during a stay in a patch; h: each animal's rate at each well against the mean of its wells (no summary over animals) | `scripts/figures/generate_supp_figure04.py` | `paper/figures/supp_figure04/` |
| Figure 5's supplement (S5; a draft: Figure 5, the content models, is not drawn yet). a: the outcome and the covariates of the content models over five consecutive well visits of one session on real time, read from the model's own rows; no content model is fitted for it. The stretch is its own (not Figure S4a's), chosen by stated criteria in code (`content_covariate_diagram.choose_content_stretch`) and recorded with the number of candidates in the figure's provenance: every visit has an event, both kinds are present, there is a change of patch, a rewarded and an unrewarded visit, events with content on more than one arm, and every leaf arm already has earlier visits, so that the history strips are not empty. From the top: the decoded posterior over linearized position (the sum over the Local and the two non-local states, as Figure 2a; the maximum in windows of one pixel, 22 ms) with the animal's position as points and the project's two track keys; the well visits and the event starts of each kind; each event's share of content on the nine arms, a column of nine cells at the arms' places on the posterior's axis, with a mark of its kind (a column sits at its event's start; columns too close to stand side by side are shifted in time order, here by up to 0.8 s); then one strip per arm covariate, nine rows in the same order, one block per visit: the role of the arm, the reward on the arm's last visit (the model uses the last ten), the number of the last ten earlier visits to the arm that exist (familiarity) and the trials since its last visit (both act on the other leaf arms; the current and previous arms are hatched), the value and the uncertainty of the arm's well (leaf arms), and the arms of the patch just left. The visit-level covariates act on the current arm and are drawn in Figure S4a (the caption says so). A visit whose events disagree on a covariate is refused. Tests: `tests/visualization/test_content_covariate_diagram.py`, `tests/scripts/figures/test_generate_supp_figure05.py` | `scripts/figures/generate_supp_figure05.py` | `paper/figures/supp_figure05/` |
| Figure 2's supplement (S2), in five rows. a: the decoder's states calibrated by held-out spikes per spike inside the well visits (Local, Continuous, Fragmented on one axis); b: MUA around the start of No-Spike periods; c: how the immobile time inside the well visits is spread over non-local probability, a line per animal and their mean on a log axis, the event rule's cut (0.8) marked (`nonlocal_probability/`, `scripts/decoding/measure_nonlocal_probability.py`; the shares at most 0.2, between 0.2 and 0.8 and above 0.8 are reported values); d: how far the decoded place is from the animal against the Local probability over all analyzed time, a line per animal (the median over its sessions of each session's median) and their mean (the decoder-quality run's table; not a calibration); e: the share of events with no SWR, and the events, at other settings of the event rule (probability threshold, minimum duration 14 to 100 ms) and of the SWR detector (threshold, 0 to 6 z); f: each event against its SWR, nine rows (same start and end, within 10 ms; one bound apart: starts later, starts earlier, ends earlier, ends later; both apart: shorter at both ends, longer at both ends, starts and ends later, starts and ends earlier), each with a small drawing of the case, a bar of the mean over animals, a dot per animal and the percent; g: non-local time against MUA, in Figure 2i's format, its top strip confident Local against confident non-local time; h: Figure 2j's first comparison (over the animal's place) over all bins, bins with a spike and silent bins; i: Figure 2k's gain outside SWRs, then only farther than 100, 250 and 500 ms from every SWR (the shares of that gain and the gain at well-sampled places are reported values for the text, not drawn); j: Figure 2g's traces around event starts, a line per animal and class (each animal's median over its epochs of each epoch's median over its events; Figure 2g's line is their mean); k: the posterior's spread, the percent of events by the 95 % HPD length (each event's mean over its bins) on a log axis, a line per animal and their mean, with the 50 cm cut of the hpd_tight_* values marked; l: Figure 2k's decoder comparison with a fourth decoder, SWR-allowed (every state inside SWRs, only the local states outside), from `event_nonlocal_restriction_heldout_events` (the restriction run scores all four decoders). The low-rate places (the low-rate values), Figure 2j's second comparison by the width of the decoded place (the shared-content values) and the step test at the SWR threshold (the step values) are reported values with no panel. b, c, d, e, f and g follow Figure 2's averaging rule: b animal-balanced as Figure 2g, c's, d's and e's bold lines and f's bars the mean over animals of each animal's share, g as Figure 2i. Reads `state_calibration_in_visits/` (a, `scripts/event_evidence/summarize_state_calibration_in_visits.py`), `event_trigger_windows/` (b, j), `nonlocal_probability/` (c), `decoder_quality/calibration.parquet` (d), `event_rule_sweep/` (e, `scripts/event_properties/sweep_event_rule.py`), the canonical event table (f, k), `nonlocal_by_signal/` and `state_by_signal/` (g), `event_tetrode_holdout/` (h), and `event_nonlocal_restriction_heldout_events/` with the restriction and per-bin facts runs (i, l); a stored output is refused, as the events summary marks its values pending, when it is not current. Tests: `tests/scripts/figures/test_generate_supp_figure02.py` | `scripts/figures/generate_supp_figure02.py` | `paper/figures/supp_figure02/` |
| The analysis pipeline, as a schematic and as a data flow | `scripts/figures/generate_supp_pipeline_schematic.py`, `scripts/figures/generate_supp_pipeline_data_flow.py` | `paper/figures/qc_diagnosis/` |
| Examples from each cell of the detector comparison | `scripts/figures/generate_inventory_examples.py` | `paper/figures/inventory_comparison/<run id>/examples/` |
| Comparator-only and ours-only events, with their spike evidence | `scripts/figures/generate_event_feature_examples.py` | `paper/figures/event_features/<run id>/examples/` |
| Content against reward-belief uncertainty (run `content.fig.uncertainty`) | `scripts/figures/generate_uncertainty_content_figure.py` | `paper/figures/uncertainty_content/` |
| SWR against non-SWR content coefficients, arm and patch (run `content.fig.swr_contrast_coefs`) | `scripts/figures/plot_swr_contrast_coefs.py` | `paper/figures/swr_contrast/` |
| Content models under three estimators (conditional Poisson on counts, on fractions, Dirichlet-multinomial) on one cohort | `scripts/replay_models/content/compare_content_estimators.py` | `paper/figures/content_estimators/` |

The Part 3 figures that read the fits are drawn by `scripts/workflows/run_refits.py`,
which names each by its run (`content.fig.*`; `--dry-run` lists them).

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
