# Joint models of replay, leaving and choice (proposed, not implemented)

Status: proposal (not implemented)

Three model ideas that the paper does not use. They are written here so that the
ideas, their questions and their preconditions are in one place. Nothing in
`src/` or `scripts/` implements them, and no reported number depends on them.

## What the paper's models do instead

During a well visit two things happen: non-local events occur, many times, and
the animal leaves, once. The rate series ([rate_series.md](../rate_series.md))
models the event starts only. It takes the leaving time as given and describes
the rate against two clocks: the time since arrival (model B1) and the time
until leaving (model B4). The content series
([content_series.md](../content_series.md)) models which arms an event
represents, given that the event occurred, and has a term for the content of the
previous event. Each series is fitted to a day or an animal; no model has a
hidden quantity for each visit.

Two limits follow. The time until leaving looks at the future, so model B4
describes replay relative to leaving but cannot say whether replay predicts
leaving. And the series are fitted apart, so they cannot say whether one common
drive moves the rate, the content and the leaving together.

## 1. A shared-frailty model of replay and leaving

**The model.** Each visit has one hidden number `u`, its frailty: how engaged
the animal is on that visit. It multiplies the event rate, and with its own
exponent it multiplies the hazard of leaving:

- event starts in the visit: Poisson with intensity `lambda_R(t) * u`;
- leaving: a discrete-time hazard `h_L(t) * u^xi`, the sign of `xi` free;
- `u ~ Gamma(1/theta, 1/theta)`: mean 1, variance `theta`.

`lambda_R` and `h_L` carry the covariates the separate models would carry (the
time since arrival, the reward on this visit, and so on). With `theta = 0` the
model is the two separate fits, so the separate fits are its nested null. It is
fitted for the events of each kind (SWR, No SWR) against the one leaving
process.

**The questions.**

1. Is "more replay on the visits where the animal stays longer" one common
   drive, and not two separate effects of reward (`theta > 0`)?
2. Does the rate's course over the visit change once that drive is in the model?
3. Is the link to leaving different for SWR and No SWR events (their `xi`)?

**The precondition.** Fit the two processes apart on the same covariates and
test whether coupling is left between them: the history of events in the hazard
of leaving, and the visit's length in the event rate. Build the joint model only
if coupling is left; if none is, the separate fits are the result. This test has
not been run.

**Two cautions for that test.** Compare visits of different lengths only over
the time every group reaches. And a visit's full length is itself an outcome of
the visit, so conditioning on it can create a relation that is not there.

**The cost.** A new estimator (expectation-maximization or a Laplace
approximation over one hidden number per visit), with its own validation on
simulated visits. The hidden number per visit is what the series' unit of the
fit ([2026-11-24-unit-of-fit.md](2026-11-24-unit-of-fit.md)) leaves out.

## 2. A latent-state model of rate, content, leaving and choice

**The model.** The frailty idea made larger. A hidden state `z_s` of low
dimension belongs to visit `s` and drifts slowly from visit to visit
(`z_s = A z_(s-1) + noise`); it stands for value, engagement or the phase of
learning. It drives four things at once:

- the event rate: `log lambda_R = f(time since arrival) + b_R z_s + covariates`;
- the content: the probability that an event represents arm `a` is a softmax of
  `c_a + d_a z_s`;
- the leaving: the hazard's link is `g(time since arrival) + b_L z_s + covariates`;
- the next choice: a softmax of `alpha V(a) + lambda Replay_a(s) + e_a z_s`,
  where `Replay_a(s)` is the content of the visit's events for arm `a`.

SWR and No SWR events are separate channels with their own coefficients. With
every loading on `z_s` and `lambda` at zero the model is the separate models.

**The question.** Does one slowly changing state move the rate, the content and
the leaving together, and does replay carry information about the next choice
that this state does not (`lambda` different from zero)?

**The preconditions.** That the pairwise relations exist: rate with leaving
(section 1), content with leaving, and content with choice. The last is not
supported: the paper's outline records the question "Does replay content predict
the upcoming choice?" (3.10 in `src/continuum_swr_replay/reported/questions.py`)
as dropped, because the task's own autocorrelation explains the choice.

**The cost and the risks.** More than twenty parameters, several hidden
quantities and outcomes that must be told apart, and the full burden of a causal
reading (replay that goes with behavior is not replay that drives it).

## 3. Models of the sequence of events' content

**The models**, from the simplest: a Markov model of the arm that successive
events represent, with transitions that depend on inputs such as reward; a
hidden-state model of the same sequence (an input-output hidden Markov model),
on the events' arms or on their posterior over arms; a reinforcement-learning
model that generates the replays.

**The preconditions.** That replay predicts behavior or learning, that the order
of events matters, and that model-based predictors already help. None has been
shown. The content series' term for the previous event's content is the first
step of the simplest of these models.

## Which of these is closest to the paper

Section 1. Its questions are about the rate over the visit and about leaving,
which the rate series describes without modeling the leaving. Sections 2 and 3
stand on relations that the present analyses do not support.
