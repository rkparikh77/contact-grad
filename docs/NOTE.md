# First-order and zeroth-order gradients through contact on three 2-D toy systems

Technical note for `contact-grad`, 2026-12-07, revised after an independent
review the same day. **A small study, simulation only, on 2-D point-mass toys.
It tests published claims and reports where it agrees and disagrees. It makes
no statement about any production simulator.** Every number comes from a
committed script. Full tables, definitions and provenance are in
[`APPENDIX.md`](APPENDIX.md); derivations are in [`DERIVATIONS.md`](DERIVATIONS.md).

## 1. Question

A differentiable simulator gives the exact derivative of one rollout. For
optimisation one usually wants the derivative of a smoothed cost
$F(\theta) = \mathbb{E}_w f(\theta + w)$, $w \sim N(0, \sigma^2 I)$. Suh,
Simchowitz, Zhang and Tedrake (ICML 2022) argue that under stiff or
discontinuous contact the average of pathwise derivatives (first-order batched
gradient, FoBG) can be biased, can look confident while wrong ("empirical
bias", their Definition 3.4), and can have higher variance than the
zeroth-order estimate (ZoBG) that uses only cost values. They leave
optimisation-based implicit time-stepping simulators to future work (their
Section 6).

I ask three things on a simulator written from scratch, where every Jacobian
and discontinuity is known in closed form: do those claims reproduce on
different tasks and code; what happens with a time-stepping complementarity
model; and can cheap statistics of a FoBG batch warn that it should not be
trusted?

## 2. Method

**Simulator.** Point masses in 2-D, affine smooth forces, contacts with linear
gap functions, time step $h = 0.002$ s. *Penalty* contact:
$f_n = k\delta(1 + c\dot\delta)_+$, friction
$-\mu f_n\,\mathrm{clip}(v_t/v_s, -1, 1)$, semi-implicit Euler; the step map is
continuous. *Complementarity* contact: inelastic time stepping,
$0 \le \lambda_n \perp \phi/h + n^\top v^+ \ge 0$, exact 2-D Coulomb friction,
solved by enumerating contact modes; the step is piecewise affine. Analytic
Jacobians of both are checked against finite differences and against scalar
re-implementations that do not use the simulator's code (59 tests in all).

**Tasks**, two open-loop parameters each, rescaled to the unit box: *throw* (a
ball launched at a ledge; the cost jumps), *push* (a driven disc hits and
shoves an object held by Coulomb friction), *hop* (a two-mass hopper driven by
a sinusoid; 6 to 40 contact-mode changes per rollout).

**Estimators**, all given $N$ rollouts: FoBG; ZoBG with the zero-noise baseline;
ZoBG with antithetic pairs; AoBG, the interpolation of Suh et al. (their Eq. 4
and Lemma 4.4), on two independent halves of the budget; AoBG-inf, the same
without the accuracy constraint.

**Reference.** On a scalar slice of each task, $F'(\theta)$ by deterministic
quadrature on 44001 grid points, correct across jumps. Its half-grid error is
below 0.13% of the largest gradient in each group (Appendix B).

**Measurements.** Per setting, 10000 rollouts: error of the overall mean (true
bias), RMSE at $N \in \{10, 100, 1000\}$, per-sample variance, and *coverage*:
the fraction of disjoint 100-rollout batches whose own interval, batch mean
$\pm 1.96\,s/\sqrt{100}$, contains the reference. Descent: plain projected
gradient descent, 16 rollouts per step, 40 steps, 20 seeds with shared
starting points, step size chosen per estimator on 5 other seeds; success
criterion fixed in advance.

**Pre-registration.** Ten hypotheses and the analysis were committed in
`PREDICTIONS.md` before the simulator existed. Post hoc analyses are marked.

## 3. Results

Variances are per sample, medians over 9 parameter values, $\sigma = 0.05$.
Intervals are 95%.

**Bias across a jump (agrees).** On throw the FoBG is biased with every contact
model. The bias equals $-\sum_j J_j\,p_\sigma(\theta_j - \theta)$, jump size
times noise density, an elementary identity of which Suh et al.'s Example 3.3
is the unit-step case: measured 12.525 (standard error 0.022), predicted
12.531, where the reference gradient is $-15.31$. At the jump it scales as
$1/\sigma$ (fitted slopes $-1.00$ and $-1.04$). The ZoBG is unbiased, but on
within a few $\sigma$ of the jump its 100-sample interval also under-covers
(4% to 61% at three parameter values): rare large terms hurt both estimators'
error bars.

**Stiffness (agrees, with a caveat about resolution).**

| push | $k=10^2$ | $10^3$ | $10^4$ | $10^5$ | complementarity |
|---|---|---|---|---|---|
| FoBG variance | 0.049 | 0.071 | 0.69 | about $3\times10^5$ | 5.5 |
| ZoBG variance | 1.11 | 0.92 | 0.93 | 1.01 | 0.85 |
| steps per contact half-period | 157 | 50 | 16 | 5 | |

FoBG variance rises with stiffness and ZoBG variance does not, as in Suh et
al.'s Example 3.8 and Figure 5; with soft contact the FoBG is 23 times lower.
The last penalty column is a stable but under-resolved contact, and its nine
per-parameter values span $10^2$ to $10^{12}$, so only the order of magnitude
is meaningful. Contrary to my prediction, the penalty FoBG's own interval
stayed honest (coverage 0.91 to 1.00 at every stiffness): stiffness here gave
large variance that the batch could see, not empirical bias.

**A bound for one penalty impact (derived here, not new).** The exact
derivative of a discrete rollout through one undamped penalty bounce differs
from the secant slope by at most about
$h\omega^2\tau = (h\omega)(\omega\tau)$, with $\omega^2 = k/m$ and $\tau$ the
time since impact. $hk/m$ by itself is a rate (1/s), the size of the one-step
Jacobian entry; the dimensionless error is the stability number $h\omega$
times the contact phase $\omega\tau$ that fits in the remaining time. The
cause is that the contact lasts a whole number of steps. The bound holds and
is tight within a factor 4 over $hk/m = 0.25$ to $200$ s$^{-1}$. That such
gradients degrade with stiffness and step size is known (Suh et al., Section
3.3 and footnote 2; Paulus et al., arXiv:2506.14186, who show the same
bouncing-mass oscillation and fix it with adaptive integration); the standard
stability limit is $h\omega < 2$. Post hoc, a four times smaller step at
$k = 10^4$ cut FoBG variance on push 8.5 times [3.1, 18.1]. I have no scaling
law for the variance on the tasks.

**Complementarity model.** It avoids the stiff-contact variance in these tasks
(5.5 against about $3\times10^5$ on push; 1.06 against $10^{13}$ on hop) and
is biased on throw exactly as above, as Suh et al. anticipated for implicit
time stepping. Not predicted: on push its FoBG has 6 times the ZoBG's variance
and its own 100-sample interval covers the reference in only 58% of batches
(median over 9 parameter values, interval [0.51, 0.64], range 0.32 to 0.95; a
rerun with fresh noise and 2070 batches gave 0.57, pooled 0.60 [0.58, 0.62];
ZoBG: 0.92). The
derivation explains it: when friction can hold the object during the impact
step, almost every rollout reports $-\tfrac12$ where the answer is 0, and a
fraction $\beta = \mu m_o g h/(m_p v_p) = 0.0065$ reports $+76$. The mean is
right; a batch that misses the rare case is confidently wrong. This is
empirical bias in Suh et al.'s sense, caused by time discretisation, and since
$\beta \propto h$ a four times smaller step made it worse (variance up 4.2
times [3.6, 5.6]; median coverage 0.18 [0.16, 0.24], pooled 0.29 [0.26, 0.32],
on 900 batches, not rerun). Gradient errors of
time-stepping schemes that do not vanish with the step are known in general
(Stewart and Anitescu 2010).

**Horizon.** On hop, from 250 to 2000 steps FoBG variance grows from 0.0018 to
219 (complementarity) while ZoBG stays between 0.09 and 3.0; the crossover is
near 1000 steps. Same trend as Suh et al.'s Figure 6; I did not test for chaos.

**Descent.** On push with $k = 10^5$, FoBG descent reached the success
threshold on 2 of 20 seeds (Wilson interval 3% to 30%) and ZoBG on 20 of 20
(84% to 100%); exact sign test on the 18 discordant seeds, $p = 8\times10^{-6}$.
Five of the 20 starting points already meet the threshold, so first-order
descent did worse than not moving. FoBG's tuned step was the smallest offered;
with steps up to 100 times smaller the best was again the smallest, at 3 of
20. On the tuning seeds all eight step sizes, multipliers 0.001 to 3, left
the mean cost at 0.27 to 0.36 against the ZoBG's 0.01; the sweep is not
bracketed from below. Gradient clipping or
normalisation, the obvious remedy for heavy-tailed gradients, was not tried.
With soft contact ($k = 10^2$) the two end
level ($+0.0001$ [$-0.0007$, $+0.0012$]). Throw and hop are **unresolved**:
success rates differ by 10 to 20 points with intervals of about $\pm 20$, and
an earlier run with different noise moved single cells by up to 35 points. The
comparison is at equal rollouts; a rollout with sensitivities took about 5 to
6 times as long as one without for penalty contact (1.1 times for
complementarity), so equal compute would favour ZoBG further. With
my tolerance rule and 8 + 8 rollouts, AoBG put zero weight on the FoBG in 38%
to 95% of steps; that reflects my settings, not the method in general.

**Diagnostic (my prediction failed).** Label: FoBG RMSE above ZoBG RMSE at
$N = 100$; base rate 56% of 251 settings (24 simulators). The relative
standard error of the batch (S1) ranks settings with AUROC 0.82 [0.70, 0.92]
(interval resamples simulators); from a single batch, 0.80 [0.69, 0.90]. I had
predicted it would be the worst score. AUROC involves no fitting; the only
fitted quantity, a threshold fitted on other tasks or stiffnesses, gives
held-out balanced accuracy of 0.63 to 0.78. S1 shares its rollouts with the
label and is close to the label's numerator when the FoBG is unbiased, so this
is partly built in; it misses 48% of the 25 strictly biased settings.

**Where this differs from Suh et al.** Their examples and mine are different
systems (theirs include a 1-D spring-damper push, a double pendulum, a tennis
policy; mine are three 2-D point-mass toys with open-loop parameters). My
ramp is not the relaxation printed in their Example 3.6. My interpolation uses
a normal-approximation radius, where they use a Bernstein bound with a
user-chosen range, and a tolerance rule of my own. The empirical-bias signature appeared in the
complementarity model and not in the continuous penalty model.

## 4. Limitations

- Three hand-built tasks with two parameters each; bias and variance on scalar
  slices only. Nothing here is a policy with feedback.
- Point masses, constant contact normals, at most three contacts.
- One time step (0.002 s) for the main sweeps. At $k = 10^5$ the contact is
  resolved by 5 steps per half-period. The two time-step checks are post hoc
  and use one task.
- The penalty and complementarity versions of a task are not the same physics
  (`DERIVATIONS` 2.4), so costs are compared within a model only.
- The throw task has a 0.03%-wide band of parameters where the ball crosses the
  ledge corner within one step of the complementarity model and tunnels; it is
  the second of the two jumps in the bias check.
- Descent: 20 seeds, 40 steps, one budget, plain gradient descent without
  clipping, a four-value step-size grid (8 of 45 choices on an edge). Success
  rates have intervals of about $\pm 20$ points, and an earlier run with
  different noise moved individual cells by up to 35 points.
- `k = 10^2` was not run on throw (see the correction in `PREDICTIONS.md`).
- The diagnostic was evaluated on settings that share simulators and rollouts
  with its label; there are only three tasks to hold out, and 27 of the 251
  settings repeat another with fresh noise.
- Thirteen hypothesis parts and several post hoc looks, with no correction for
  multiplicity. Two of 117 ZoBG-anti mean errors exceeded 3 standard errors
  (one is a zero-variance case next to throw's jump; one, z = 3.05 on push,
  is unexplained).
- The interpolated estimator uses a normal-approximation radius and a
  $\gamma$ fixed by a rule of mine, not the paper's Bernstein bound.
- `results/bias_variance.json` is one full run plus two merged partial reruns;
  7 of 251 settings were rerun and matched exactly (Appendix B).
- Uniqueness of the complementarity solution is checked numerically, not proved.

## 5. What not to conclude

- Not that any production simulator (MuJoCo, Drake, Isaac, Brax, ...) has these
  numbers. Their contact models, integrators and geometry differ; MuJoCo's soft
  convex model and implicit integrators are not represented here at all.
- Not that zeroth-order gradients are better in general. With soft contact, a
  short horizon and no geometric jump the first-order gradient was 13 to 23
  times lower in variance.
- Not that the complementarity findings carry to convex relaxations or to
  analytically smoothed contact (Pang et al.), which change exactly the
  mode-switching behaviour responsible.
- Not that $hk/m$ is a new or universal law: it is a bound for one bounce.
- Not that the diagnostic thresholds transfer.
- Nothing about hardware. This is simulation only.

## Sources

Listed in `docs/DERIVATIONS.md` ("Sources opened"), with background papers that
were not consulted marked as such. Compute: experiment 2 took 108
worker-minutes, experiment 3 about 18, the reviewer checks about 8.
