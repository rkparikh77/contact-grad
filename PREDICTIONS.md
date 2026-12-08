# Predictions (written 2026-12-07, before any experiment was run)

This file was committed before the simulator, the task landscapes or any
estimator experiment existed. It is not edited after results are seen. Outcomes
go in a dated "Outcome" section at the bottom. Changes to task constants made
later are logged in a dated "Changes" section.

Everything here is simulation only, on 2-D toy systems.

## Setting

- Objective: `F(theta) = E_w f(theta + w)`, `w ~ N(0, sigma^2 I)`, where
  `f` is the cost of one deterministic rollout with open-loop parameters `theta`
  (the trajectory-optimisation form of Suh et al. 2022, Section 2).
- Estimators, each given `N` rollouts:
  - **FoBG**: mean of `grad f(theta + w_i)` (pathwise / reparameterised).
  - **ZoBG**: mean of `(f(theta + w_i) - f(theta)) w_i / sigma^2` (score function with
    the zero-noise baseline, as in the paper).
  - **ZoBG-anti**: mean of `(f(theta + w_i) - f(theta - w_i)) w_i / (2 sigma^2)` over
    `N/2` antithetic pairs (central difference with common random numbers).
  - **AoBG**: `alpha FoBG + (1 - alpha) ZoBG` from two independent halves of the
    budget, `alpha` from the paper's Eq. (4)/(5).
  - **AoBG-inf**: the same with `gamma = infinity` (minimum empirical variance only).
- Contact models: (a) penalty, normal force `k d (1 + c d_dot)_+` in the
  penetration `d` (zero at zero penetration so the step map is continuous), with
  friction `-mu f_n clip(v_t / v_s, -1, 1)`; (b) time-stepping complementarity
  model, inelastic, exact Coulomb friction, gap-stabilised.
- Tasks: **throw** (ball thrown at a one-sided wall of finite height, lands on
  frictional ground: a geometric discontinuity), **push** (a pusher disc pushes an
  object disc with ground friction towards a goal: stick-slip), **hop** (a
  two-mass hopper driven open loop: many contact events).

## Fixed analysis choices

- **Reference gradient.** For scalar `theta`: deterministic quadrature of
  `(1/sigma^2) * integral f(theta + w) w p(w) dw` on a fine grid, with a
  grid-refinement check; its error is reported. Never a large-N FoBG.
- **Bias and empirical bias.** Across `R` replicate batches of size `N` I report
  separately: (1) error of the mean over replicates (true bias) with a 95%
  interval; (2) median absolute error at each `N`; (3) variance across
  replicates; (4) coverage: the fraction of batches whose own nominal 95%
  interval `mean +/- 1.96 s / sqrt(N)` contains the reference. Coverage well
  below 95% with a small across-replicate mean error is what I call the
  empirical-bias signature.
- **Intervals.** Bootstrap over replicate batches (bias, variance, coverage) and
  over seeds (descent), 2000 resamples, percentile 95%.
- **AoBG hyperparameters.** `epsilon = 1.96 sqrt(trace(Sigma_hat_0) / N_0)` (a
  normal-approximation radius; this is a deviation from the paper's Bernstein
  bound, which needs a user-set range `R`). `gamma` is absolute and fixed per
  task before any estimator experiment: `gamma = 0.5 * median |dF/dtheta|` of
  the reference gradient over the task's landscape grid at the default `sigma`.
  If `epsilon > gamma`, `alpha = 0`.
- **Budget.** Equal number of rollouts `N` per gradient. AoBG splits `N` in two.
  The one baseline rollout of ZoBG is not counted. A FoBG rollout costs more
  wall-clock than a ZoBG rollout; wall-clock is reported but the comparison is
  at equal rollouts.
- **Descent.** Plain gradient descent, fixed step, projected onto the task's
  parameter box. Step size per (task, contact model, estimator) chosen from
  `eta0 * {0.1, 0.3, 1, 3}` by lowest mean final `F` on tuning seeds 1000 to
  1004, with `eta0 = 0.05 * (box width) / median |dF/dtheta|`. Reported on 20
  fresh seeds (0 to 19), with the same initial point for every estimator within
  a seed (paired). **Success**: final deterministic cost
  `f(theta_final) <= f_min + 0.05 (f_max - f_min)`, min and max over the
  landscape grid.
- **Diagnostic (my own analysis).** A setting is (task, contact model, stiffness,
  sigma, theta). Label: FoBG is "not to be trusted" if its RMSE against the
  reference exceeds ZoBG's RMSE at `N = 100`. Candidate statistics, all computed
  from one FoBG batch with no extra rollouts beyond the zero-noise one:
  (S1) relative empirical standard error of the FoBG, `s_1 / (sqrt(N) |g_1|)`;
  (S2) fraction of samples whose collapsed contact-mode sequence differs from the
  zero-noise rollout's; (S3) the paired z-statistic of the difference between the
  FoBG and the ZoBG computed from the same rollouts. Evaluation: threshold fitted
  on training settings only; held out are (a) each task in turn
  (leave-one-task-out) and (b) stiffness values not used for fitting. Metric:
  AUROC and balanced accuracy, bootstrap over settings.

## Hypotheses and what would refute each

**H1 (scalar anchor).** For `f = Heaviside(theta + w)` the FoBG is identically
zero (empirical variance zero) while `dF/dtheta = p_sigma(theta)`. For the
piecewise-linear relaxation of width `nu`, the FoBG is unbiased, its per-sample
variance grows like `1/nu` as `nu -> 0`, and the coverage of its nominal interval
falls far below 95% once `N * P(sample lands in the ramp) < 1`.
*Refuted if* measured variance does not match the closed form I derive within
its interval, or coverage stays near 95% in that regime.

**H2 (strict discontinuity).** On *throw*, with both contact models, the FoBG
has a bias that does not shrink with `N`, and it equals
`- sum_j J_j p_sigma(theta_j - theta)` where `J_j` are the jumps of the
deterministic landscape (derived in `docs/DERIVATIONS.md`). ZoBG and ZoBG-anti
are unbiased. *Refuted if* the FoBG mean error is inside the reference interval
near the jump, or the measured bias differs from the jump formula by more than
its interval.

**H3 (stiffness and variance).** On *push* and *hop* with the penalty model, the
per-sample variance of the FoBG increases monotonically with `k` over
`1e2 .. 1e5`; the per-sample variance of the ZoBG changes by less than a factor
10 over the same range. On *push*, FoBG variance is below ZoBG variance at
`k = 1e2` and above it at `k = 1e5`. *Refuted if* the FoBG variance is flat or
decreasing in `k`, or FoBG variance stays below ZoBG at `k = 1e5`.
(I am least sure of the crossover: the paper's pushing example has a persistent
spring between two blocks, mine has an impact followed by sliding.)

**H4 (empirical bias with a continuous stiff model).** On *push* with the
penalty model the step map is continuous, so the FoBG is unbiased in
expectation (mean error inside the reference interval at every `k`). At
`k >= 1e4` and `N <= 100`, at parameters within one `sigma` of a contact-making
threshold, coverage of the FoBG's nominal interval is below 80%.
*Refuted if* coverage stays at or above 90% there, or if the FoBG shows a true
bias at large `N` (which would mean my penalty map is not effectively
Lipschitz at the scale of the noise).

**H5 (complementarity model).** Suh et al. conjecture (Section 6) that
implicit time-stepping suffers less from stiffness while geometric
discontinuities remain a problem, and leave the study to future work. I predict:
on *push* and *hop* the FoBG through the complementarity model is unbiased and
its per-sample variance is at least 10 times lower than the penalty model's at
`k = 1e5`; on *throw* it is biased exactly as in H2. *Refuted if* the
complementarity FoBG is biased on push or hop, or its variance is within a
factor 10 of the `k = 1e5` penalty model.

**H6 (horizon).** On *hop*, FoBG per-sample variance grows with horizon faster
than ZoBG's (I expect roughly exponential against roughly flat), and there is a
horizon beyond which ZoBG has the lower variance. *Refuted if* FoBG variance
stays below ZoBG's at the longest horizon tested (2000 steps).

**H7 (noise scale).** FoBG bias at a jump scales as `J / (sqrt(2 pi) sigma)`
at the jump and the band of parameters where its relative bias exceeds 50%
widens in proportion to `sigma`. ZoBG variance near a jump grows as `sigma`
shrinks. *Refuted if* the bias-versus-sigma slope on log axes at the jump differs
from -1 by more than 0.2.

**H8 (downstream).** At equal rollouts per step:
(a) on *throw*, FoBG's success rate is at least 30 percentage points below
ZoBG's and AoBG's when the start is on the far side of the jump from the optimum;
(b) on *push* with soft contact (`k = 1e2`) and with the complementarity model,
FoBG reaches a final cost no worse than ZoBG's (paired difference interval
includes zero or favours FoBG);
(c) on *push* with `k = 1e5`, ZoBG reaches a lower final cost than FoBG;
(d) AoBG is never the worst of {FoBG, ZoBG, AoBG} by more than its interval.
Each part is refuted by the opposite ordering with an interval excluding zero.

**H9 (interpolation needs the accuracy constraint).** AoBG-inf (minimum
empirical variance only) does no better than FoBG on *throw* (success rates
within 10 points), because the FoBG's empirical variance is small exactly where
it is wrong. *Refuted if* AoBG-inf matches AoBG on throw.

**H10 (diagnostic).** S1 (empirical variance alone) has held-out AUROC below
0.7; S2 (mode-mismatch fraction) and S3 (paired discrepancy) have held-out
AUROC of at least 0.8, on both kinds of held-out split. *Refuted if* S1 is as
good as S2/S3 (difference interval includes zero) or S2 and S3 are both below
0.8.

## Multiple comparisons

Ten hypotheses with several parts are tested on three tasks; I do not correct
for multiplicity. A single part passing or failing narrowly should be read as
weak evidence. The claims I would stand behind are those that hold on every task
they apply to.

## Changes (2026-12-07, after the simulator tests and the landscape plot, before any estimator experiment)

No hypothesis above was edited. Task constants were fixed as follows, for
reasons found while building and testing the simulator:

- **Coordinates.** All parameters are rescaled to the unit box; `sigma = 0.05`
  (5% of each parameter's range) is the default smoothing scale.
- **throw: the wall became a ledge.** With a zero-thickness wall the penalty
  model has to give the wall some thickness, and a ball that just cleared the top
  and dropped into that slab was thrown out at up to 47 m/s (a cost spike of
  5000). The obstacle is now a step: ground at height 1 m beyond x = 1.5 m with
  a vertical face, and inside the corner the nearer surface pushes. The jump
  between "lands on the ledge" and "hits the face" is kept.
- **Stiffness grids.** `k = 1e2` is used on push only. On throw the ball passes
  through so soft a face; on hop the foot sinks 0.2 m and the hopper never hops.
- **hop.** Foot mass 1 kg (with 0.2 kg the explicit integrator diverged at
  `k = 1e5`); drop height in [0.1, 0.4] m.
- **gamma** is computed per (task, contact model) on the 41-point grid of the
  scalar slice, not on a 2-D grid: the reference gradient exists only for scalar
  slices.
- **An extra sweep, not predicted above.** While testing gradients through one
  bounce I derived and verified (`docs/DERIVATIONS.md` 4.4) that the pathwise
  derivative through a penalty impact has a touchdown-phase error of up to
  `(h k / m) * tau`. I add a time-step sweep on push (`k = 1e4`, `h` four times
  smaller) to check that FoBG variance follows `h k / m` and not `k` alone.
  This is a post-hoc hypothesis and is labelled as such in the note.
