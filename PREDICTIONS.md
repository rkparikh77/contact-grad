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

## Outcome (2026-12-07)

Numbers are from `results/*.json`, produced by the scripts named in the README.
Variances are per sample, medians over 9 parameter values; intervals are 95%.
Verdicts use the refutation criteria written above.

| | verdict | evidence |
|---|---|---|
| H1 scalar anchor | **confirmed** | FoBG variance matches `beta (1 - beta) / nu^2` (61.0 measured, 61.3 closed form at nu = 0.02); coverage at N = 100 falls from 0.92 (nu = 0.02) to 0.40 (0.004) to 0.10 (0.0008); Heaviside FoBG identically 0. |
| H2 strict discontinuity | **confirmed** | throw: measured FoBG bias equals `-sum_j J_j p_sigma(theta_j - theta)` within 1.2 standard errors at all 9 parameters, and within 1.1% where the bias is large (12.53 measured, 12.53 predicted at the worst point), for the complementarity model (2 jumps) and penalty k = 1e3 (14 jumps). ZoBG unbiased everywhere. At k = 1e5 the FoBG variance (1e12) hides any bias. |
| H3 stiffness and variance | **mostly confirmed, one part refuted** | push: FoBG 0.049, 0.071, 0.69, 3.1e5 for k = 1e2 .. 1e5 against ZoBG 1.11, 0.92, 0.93, 1.01; below ZoBG at 1e2, above at 1e5. hop: FoBG 0.84, 0.45, 1.8e13, so **not monotone** between 1e3 and 1e4. ZoBG changes by less than 5x. |
| H4 empirical bias with a continuous stiff model | **first part confirmed, second part refuted** | push, penalty: FoBG unbiased at every k (0 of 36 parameter values with \|z\| > 3). But coverage of its own interval stays at 0.91 to 1.00 at N = 100 for k >= 1e4, and at 0.91 and 0.87 at N = 10 next to the contact-making threshold. Lowest seen: 0.77 (N = 10, k = 1e4). The stiff penalty model's FoBG is very noisy, and its own standard error says so. |
| H5 complementarity model | **confirmed as written; the prediction missed the main effect** | FoBG unbiased on push and hop (0 of 18), variance 5.5 and 1.06 against 3.1e5 and 1.8e13 for the k = 1e5 penalty model; biased on throw as in H2. Not predicted: on push its FoBG variance (5.5) is 6 times the ZoBG's and 77 times the k = 1e3 penalty model's, and coverage at N = 100 is 0.58 (0.32 to 0.95). The cause is derived in `docs/DERIVATIONS.md` 4.5 and 4.6. |
| H6 horizon | **confirmed** | hop, 250 to 2000 steps: FoBG 0.0018 to 219 (complementarity), 1.5e-5 to 6.5 (k = 1e3), 8.6e-5 to 391 (k = 1e4); ZoBG stays between 0.09 and 3.0. ZoBG is lower at 2000 steps in all three; the crossover is near 1000. |
| H7 noise scale | **confirmed** | bias at the jump against sigma: slope -0.999 (complementarity), -1.036 (k = 1e4). ZoBG variance at the jump 7130, 1990, 610, 169 for sigma = 0.0125 .. 0.1. |
| H8a throw, far-side starts | **not confirmed** | success from starts that hit the face: FoBG 27%, ZoBG 36%, AoBG 27% (complementarity, n = 11); 20%, 30%, 50% (k = 1e3, n = 10); 42%, 33%, 50% (k = 1e5, n = 12). Over all 20 starts FoBG is behind ZoBG by 10 [0, 25], 20 [-5, 45] and 20 [-15, 55] points, and its final smoothed cost is higher by 0.23 [0.02, 0.53], 0.49 [-0.11, 1.09], 1.27 [0.10, 2.40]. The direction is as predicted over all starts; the 30-point gap is not there. |
| H8b push, soft and complementarity | **confirmed** | final cost FoBG minus ZoBG: +0.0001 [-0.0007, +0.0012] (k = 1e2), +0.0039 [-0.0002, +0.0116] (complementarity; the point estimate goes against FoBG). |
| H8c push, k = 1e5 | **confirmed** | FoBG succeeds on 2 of 20 seeds against 20 of 20, final cost higher by 0.313 [0.264, 0.349]. |
| H8d AoBG never worst | **refuted on 1 of 9** | hop with k = 1e3: AoBG is the worst of the three, behind ZoBG by 0.038 [0.003, 0.081]. Holds in the other 8 cells. Its mean weight on the FoBG was 0.00 to 0.40 and exactly zero in 38% to 95% of steps, so in descent it was mostly the ZoBG on half the budget. |
| H9 interpolation needs the constraint | **clear for the estimator, inconclusive in descent** | At the jump with the complementarity model AoBG-inf has the FoBG's error (12.4 against 12.5 at N = 100) and AoBG has 2.6 (ZoBG 2.0). In descent on throw, AoBG-inf against FoBG and AoBG: 50%, 55%, 55% (complementarity), 55%, 45%, 75% (k = 1e3), 70%, 35%, 65% (k = 1e5): no consistent ordering at 20 seeds. With penalty models the FoBG's empirical variance is large near the jump, so minimum variance alone already avoids it. |
| H10 diagnostic | **refuted** | 251 settings in 27 simulator groups. S1 (empirical standard error alone) is the best single score: AUROC 0.82 [0.71, 0.92]; held out 0.88 (hop), 0.75 (push), 0.80 (throw), 0.79 (stiffness). S2 mode mismatch 0.69 (held out 0.80, 0.47, 0.74, 0.64); S3 paired z 0.70 (0.57, 0.77, 0.72, 0.69). I predicted S1 below 0.7 and S2, S3 at 0.8 or more. |

Post hoc analyses (not predicted above, so weaker evidence):

- **Time step, penalty** (`DERIVATIONS` 4.4): at k = 1e4, a four times smaller
  step cut the FoBG variance on push by 8.5x [3.1, 18.1] (0.69 to 0.096), to
  about the k = 1e3 level (0.071), while ZoBG stayed at 0.93 and 0.86. Consistent
  with `h k / m` governing the variance rather than `k` alone.
- **Time step, complementarity** (`DERIVATIONS` 4.6): the derivation predicts the
  FoBG variance grows like `1/h`. Measured on push: 5.5 to 21.0, a factor 4.2
  [3.6, 5.6] for a four times smaller step; coverage at N = 100 fell from 0.58
  to 0.18. Refining the step makes this model's first-order gradient worse.
- **Diagnostic.** S1 misses 48% of the 25 settings where the FoBG is
  demonstrably biased; S3 flags all of them. Flagging when either exceeds its
  threshold gives held-out AUROC 0.85, 0.90, 0.83 and 0.78.

Note on experiment 3. The descent numbers above are from the reproducible run.
A first run seeded its noise with Python's `hash()` of a string, which differs
between processes, so it could not be regenerated; the seed now uses
`zlib.crc32` and a second run reproduces the file exactly. The first run's
cells differed from these by up to 35 points of success rate (hop,
complementarity, FoBG: 50% then, 15% now), which is a fair picture of the noise
at 20 seeds and 16 rollouts per step. H8b and H8c had the same verdict in both runs, and H8d was refuted
in one cell in both (a different cell each time).

## Correction (2026-12-07, after the experiments)

The Changes section says `k = 1e2` was left out of throw because the ball
passes through so soft a face. That was observed with the first geometry (the
thin wall). With the ledge that was actually used, a probe shows the ball does
not pass through at `k = 1e2` (the cost along the slice keeps its jump). So
leaving `k = 1e2` out of throw was not necessary; it is simply not covered.
The reason given for hop still holds (static sag 0.196 m, a median of 1
contact-mode change per rollout).

## Reviewer corrections (2026-12-07, independent review after the Outcome)

Nothing above was edited. An independent review changed how some outcomes
should be read; the note, appendix and README were revised accordingly.

- **"h k / m governs the variance" is withdrawn as a law.** `h k / m` has units
  of 1/s. What is derived and tested is a bound for one undamped bounce,
  `h w^2 tau = (h w)(w tau)` with `w^2 = k/m`. The time-step check above shows
  only that a smaller step helps at fixed `k`, which Suh et al. already say
  (Section 3.3); it cannot separate `h w^2` from `h^2 w^2`, and across `k` the
  variance follows no power law. The effect is known (Paulus et al.,
  arXiv:2506.14186); it is not a new result.
- **k = 1e5 at h = 0.002 s** resolves the contact half-period with 5 steps.
  The variances quoted for it (3.1e5, 1.8e13) are medians of heavy-tailed
  values that span up to ten orders of magnitude across parameter values.
- **H2.** The ZoBG is unbiased in expectation, but within a few sigma of
  throw's jump its own 100-sample interval covers the reference only 4% to 61%
  of the time, at three of nine parameter values.
- **H5 coverage.** 0.58 is the median over 9 parameter values of the fraction
  of 100 batches whose interval (mean +/- 1.96 s / sqrt(100)) contains the
  quadrature reference. A rerun with fresh noise and 2070 batches gave a median
  of 0.57 and a pooled 0.60 [0.58, 0.62]. The 0.18 at the smaller step is a
  median [0.16, 0.24] over 900 batches (pooled: 0.29 [0.26, 0.32]); not rerun.
- **H8c.** Five of the 20 starting points on push, k = 1e5, already meet the
  success threshold, so the FoBG's 2 of 20 is worse than not moving. Its tuned
  step was the smallest on the grid; with steps up to 100 times smaller the
  smallest was chosen again and gave 3 of 20. The verdict stands, but the step
  sweep is not bracketed and clipped steps were not tried. Wilson
  intervals: 2/20 is 3% to 30%, 20/20 is 84% to 100%.
- **H10.** The 27 groups were 24 distinct simulators (hop at 1000 steps was
  counted twice); intervals are now 0.82 [0.70, 0.92] for S1, and S2 minus S1,
  S3 minus S1 are -0.13 [-0.26, +0.01] and -0.12 [-0.29, +0.05]. The AUROCs
  use each score's median over 100 batches and involve no fitting, so "held
  out" applies only to the balanced accuracy (0.63 to 0.78 for S1). From a
  single batch: S1 0.80, S2 0.69, S3 0.59. Score and label share rollouts.
- New tests: scalar re-implementations of both contact models that do not use
  the simulator, and the jump-bias identity (eq. 21).
