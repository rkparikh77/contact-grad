# When are gradients through contact worth using?

Technical note for `contact-grad`, 2026-12-07. **Simulation only, on 2-D toy
systems.** Every number below comes from a committed script; the file and
command are named next to it.

## 1. Question

A differentiable simulator gives the exact derivative of one rollout. For
optimisation one usually wants the derivative of an *average* over rollouts
(the randomised-smoothed cost $F(\theta) = \mathbb{E}_w f(\theta + w)$,
$w \sim N(0, \sigma^2 I)$). Suh, Simchowitz, Zhang and Tedrake (ICML 2022)
argue that under stiff or discontinuous contact the average of pathwise
derivatives (the first-order batched gradient, FoBG) can be biased, can *look*
confident while wrong ("empirical bias"), and can have higher variance than the
zeroth-order estimate (ZoBG) that uses only cost values. They leave implicit
time-stepping contact models to future work.

This note asks the same question on a simulator I wrote from scratch, so that
every Jacobian and every discontinuity is known in closed form:

1. Do their claims reproduce on new tasks and a new code base?
2. Does a time-stepping complementarity model escape the problem?
3. Can cheap statistics of a FoBG batch predict when not to trust it?

## 2. Method

**Simulator** (`src/contact_grad/sim.py`, derived in `docs/DERIVATIONS.md`).
Point masses in 2-D, affine smooth forces, contacts with linear gap functions,
time step $h = 0.002$ s. Two contact models:

- *Penalty*: $f_n = k\delta(1 + c\dot\delta)_+$ in the penetration $\delta$,
  friction $-\mu f_n\,\mathrm{clip}(v_t/v_s, -1, 1)$, semi-implicit Euler. The
  force vanishes at zero penetration, so the step map is continuous.
- *Complementarity*: inelastic time stepping,
  $0 \le \lambda_n \perp \phi/h + n^\top v^+ \ge 0$, exact 2-D Coulomb friction,
  solved exactly by enumerating contact modes. Inside a mode the step is affine.

Both have analytic Jacobians with respect to state, action and parameters,
checked against finite differences. 50 tests cover energy, momentum, friction,
the penalty model's restitution law, the stiff limit, the Jacobians, the jumps
at mode switches, and three trajectory-level gradient laws.

**Tasks** (`src/contact_grad/tasks.py`), two parameters each, rescaled to the
unit box:

- *throw*: a ball is launched at a ledge. It lands on top or hits the face and
  drops, so the cost jumps (a geometric discontinuity).
- *push*: a pusher disc is driven by two force levels and shoves an object that
  has Coulomb friction with the ground (impact, then stick-slip).
- *hop*: a two-mass hopper with a leg spring driven open loop by a sinusoid;
  the contact mode changes a median of 8 times per rollout with the
  complementarity model and 6 to 40 times with the penalty models.

**Estimators** (`src/contact_grad/estimators.py`), all given $N$ rollouts: FoBG;
ZoBG with the zero-noise baseline; ZoBG with antithetic pairs; AoBG, the
interpolation of Suh et al. with their accuracy constraint; AoBG-inf, the same
without the constraint (minimum empirical variance only).

**Reference.** On a scalar slice of each task, $F'(\theta)$ is computed by
deterministic quadrature of
$\sigma^{-2}\int f(t)(t - \theta)p_\sigma(t - \theta)dt$ on 44001 grid points,
which is exact across jumps up to grid error. The error estimate (difference
from the half grid) is reported with the results.

**Measurements.** For each setting (task, model, stiffness, $\sigma$, horizon,
parameter value) I draw 10000 rollouts and report four things separately,
because the FoBG's expectation does not depend on $N$: the error of the mean of
all samples (true bias); the RMSE and median error of batches of
$N \in \{10, 100, 1000\}$; the per-sample variance; and the *coverage* of each
batch's own nominal 95% interval. Low coverage with no true bias is the
empirical-bias signature.

**Pre-registration.** Ten hypotheses, their refutation criteria and all analysis
choices were committed in `PREDICTIONS.md` before the simulator existed. Task
constants fixed afterwards are logged there. One sweep (time step) was added
after a derivation; it is marked post hoc.

## 3. Results

Variances are per sample, medians over 9 parameter values on the scalar slice,
$\sigma = 0.05$ in unit-box coordinates. Intervals are 95% bootstrap. The
quadrature error of the reference is at most 0.13% of the largest gradient in
its group (`results/bias_variance_summary.json`).

### 3.1 The scalar example reproduces (`scripts/exp_toy.py`)

For the ramp of width $\nu$ the measured FoBG variance follows the closed form
$\beta(1 - \beta)/\nu^2$ (61.0 against 61.3 at $\nu = 0.02$), ZoBG variance
stays near 3.9, and the coverage of a 100-sample FoBG batch's own interval
falls from 0.92 to 0.40 to 0.10 as $\nu$ goes 0.02, 0.004, 0.0008. For the
Heaviside step the FoBG is identically zero. This is Suh et al.'s empirical
bias, with my own derivation of the moments (`DERIVATIONS` 5.3).

![toy](figures/toy.png)

### 3.2 Two discretisation laws found while testing the simulator

Before any estimator experiment, checking trajectory gradients against
continuous-time saltation matrices turned up two effects that are derived in
`DERIVATIONS.md` and verified by unit tests.

- **Penalty model (4.4).** The exact derivative of the discrete rollout through
  one impact differs from the true sensitivity by up to $(hk/m)\,\tau$, where
  $\tau$ is the time since the impact. The error depends on where inside a time
  step the touchdown fell, averages to zero over that phase, and is governed by
  $hk/m$, not by the stability number $h\sqrt{k/m}$. At $h = 0.002$ s and
  $k = 10^5$ ($hk/m = 200$, still stable) the derivative of the bounce height
  ranges from $-24.7$ to $+2.3$ around a secant slope of $-0.22$
  (`scripts/derivation_checks.py`).
- **Complementarity model (4.5, 4.6).** The step is piecewise affine and its
  $1/h$ transient at touchdown cancels after one step, so sliding impacts give
  the right gradient. But when friction can hold a body during the impact step,
  the sensitivity to the *time* of contact is carried by a fraction $\beta$ of
  rollouts only. A ball that sticks on landing reports $\partial x_T/\partial
  y_0 = \mu$ with probability $\beta = v_x/(\mu v_n)$ and exactly $0$ otherwise.
  A pusher hitting a resting object reports $-\tfrac12$ with probability
  $1 - \beta$ and $+76$ with probability $\beta = \mu m_o g h/(m_p v_p) =
  0.0065$, where the true answer is $0$. The mean is right in both cases. This
  is empirical bias in the sense of Suh et al.'s Definition 3.4, in a model
  with no stiffness parameter, and since $\beta \propto h$ its variance grows
  like $1/h$.

### 3.3 Bias across a discontinuity (H2, H7: confirmed)

On *throw* the FoBG is biased with every contact model, and the bias is
exactly the jump times the noise density,
$\mathbb{E}[\hat g_1] - F' = -\sum_j J_j\,p_\sigma(\theta_j - \theta)$
(`DERIVATIONS` 5.2). Measured and predicted agree within 1.2 standard errors at
all 9 parameter values and within 1.1% where the bias is large (12.53 against
12.53 at the worst point, where the true gradient is $-15.3$). At the jump the
bias scales as $1/\sigma$ (fitted slopes $-0.999$ and $-1.036$). On the flat
"hit the face" side 94% to 100% of rollouts have zero gradient, the FoBG's
empirical variance is 0.01 to 1.3, and its own interval covers the truth 0% to
4% of the time. ZoBG is unbiased throughout, with variance 71 to 151.

![bias](figures/bias_jump.png)

### 3.4 Stiffness (H3, H4) and time step

| per-sample variance | $k=10^2$ | $10^3$ | $10^4$ | $10^5$ | complementarity |
|---|---|---|---|---|---|
| push, FoBG | 0.049 | 0.071 | 0.69 | $3.1\times10^5$ | 5.5 |
| push, ZoBG | 1.11 | 0.92 | 0.93 | 1.01 | 0.85 |
| hop, FoBG | | 0.84 | 0.45 | $1.8\times10^{13}$ | 1.06 |
| hop, ZoBG | | 2.84 | 0.65 | 0.62 | 1.43 |
| throw, FoBG | | 30 | 595 | $1.1\times10^{12}$ | 3.4 |
| throw, ZoBG | | 151 | 136 | 91 | 71 |

($hk/m = 0.2, 2, 20, 200$ for the four stiffnesses.)

- With soft contact the FoBG is far better: on push at $k = 10^2$ its variance
  is 23 times lower than the ZoBG's. The crossover is between $10^4$ and
  $10^5$, and at $10^5$ the FoBG is unusable. ZoBG variance barely moves. This
  agrees with Suh et al.'s stiffness claim.
- The increase is not monotone on hop between $10^3$ and $10^4$ (H3 refuted in
  that part).
- **Where I disagree with my own prediction (H4 refuted).** With the continuous
  penalty model the FoBG is unbiased at every stiffness, and the coverage of
  its own interval stays between 0.91 and 1.00 at $N = 100$, even at
  $k = 10^5$. Stiffness here produces honest variance: the batch's standard
  error tells you the estimate is bad. I expected the "confident but wrong"
  signature and did not find it for penalty contact.
- **Post hoc: it is $hk/m$, not $k$.** At $k = 10^4$, a four times smaller step
  cut the FoBG variance on push by 8.5x [3.1, 18.1], from 0.69 to 0.096, close
  to the $k = 10^3$ value of 0.071; ZoBG stayed at 0.93 and 0.86.

![stiffness](figures/stiffness.png)

### 3.5 The complementarity model (H5: confirmed as written, but it missed the point)

Suh et al. expect implicit time stepping to suffer less from stiffness while
geometric discontinuities remain. Both halves hold: FoBG variance is 5.5 and
1.06 against $3.1\times10^5$ and $1.8\times10^{13}$ for the stiffest penalty
model, the FoBG is unbiased on push and hop, and it is biased on throw exactly
as in 3.3.

What I did not predict: on push the complementarity FoBG has 6 times the
ZoBG's variance and 77 times that of the $k = 10^3$ penalty model, and the
coverage of its own interval at $N = 100$ is 0.58 (range 0.32 to 0.95; at
$N = 10$ it is as low as 0.08). This is the mechanism of 3.2: most rollouts
agree with each other and are jointly off; rare ones carry the correction. A
second post hoc check confirms the derived $1/h$ law: with a four times smaller
step the variance rose by 4.2x [3.6, 5.6] (5.5 to 21.0) and coverage fell to
0.18. Refining the time step helps the penalty model's gradient and hurts this
one's.

### 3.6 Horizon (H6: confirmed)

On hop, from 250 to 2000 steps the FoBG variance grows from 0.0018 to 219
(complementarity), $1.5\times10^{-5}$ to 6.5 ($k = 10^3$) and
$8.6\times10^{-5}$ to 391 ($k = 10^4$), while ZoBG stays between 0.09 and 3.0.
The FoBG is the better estimator up to about 1000 steps (4 hops) and the worse
one beyond, in line with Suh et al.'s chaos scenario and Metz et al.

![horizon](figures/horizon.png)

### 3.7 Optimisation (H8, H9)

Projected gradient descent, 16 rollouts per step, 40 steps, 20 seeds paired by
start, step size chosen on 5 separate seeds (`scripts/exp_descent.py`).

| success rate | FoBG | ZoBG | ZoBG-anti | AoBG | AoBG-inf |
|---|---|---|---|---|---|
| throw, complementarity | 50% | 70% | 60% | 65% | 55% |
| throw, $k=10^3$ | 40% | 65% | 70% | 60% | 55% |
| throw, $k=10^5$ | 30% | 60% | 50% | 55% | 70% |
| push, complementarity | 95% | 100% | 100% | 95% | 100% |
| push, $k=10^2$ | 100% | 100% | 100% | 100% | 100% |
| push, $k=10^5$ | 0% | 100% | 100% | 100% | 100% |
| hop, complementarity | 50% | 25% | 30% | 20% | 30% |
| hop, $k=10^3$ | 5% | 5% | 5% | 0% | 0% |
| hop, $k=10^5$ | 0% | 0% | 0% | 0% | 0% |

Each rate is over 20 seeds, so its interval is about $\pm 20$ points.

- *throw*: FoBG ends with a higher smoothed cost than ZoBG on all three models
  (paired differences 0.38 [0.07, 0.78], 0.60 [0.12, 1.12], 3.0 [1.3, 5.3]) and
  succeeds less often by 20 to 30 points. From starts on the far side of the
  jump it succeeds in 18%, 10% and 33% of runs against 45%, 40% and 33% for
  ZoBG ($n = 10$ to 12). The direction is as predicted; the 30-point gap I
  predicted is reached in only some cells (H8a not confirmed at that size).
- *push*: with soft contact FoBG converges fastest and ends level with ZoBG
  ($-0.0011$ [$-0.0041$, $+0.0009$]); at $k = 10^5$ it never succeeds (H8b, H8c
  confirmed). With the complementarity model FoBG stalls at a cost about twice
  the ZoBG's (0.018 against 0.0096; difference $+0.0084$ [$-0.0003$, $+0.0255$]),
  which is what the empirical bias of 3.5 would do.
- *hop*: nobody solves it reliably at this budget. FoBG with the
  complementarity model succeeds more often than ZoBG (+25 points [10, 45]),
  which I did not predict; the horizon (1000 steps) is at the crossover of 3.6.
- *interpolation*: AoBG is never the worst of {FoBG, ZoBG, AoBG} except on hop
  with the complementarity model, where it is behind ZoBG by 0.053 [0.008,
  0.110] (H8d refuted there). It is also rarely the best: at equal budget each
  half gets $N/2$ rollouts. Dropping the accuracy constraint (AoBG-inf) costs
  nothing with penalty models, where the FoBG's large empirical variance near
  the jump already steers the weight away, and costs as predicted with the
  complementarity model, where the FoBG looks confident: at the jump AoBG-inf
  has the FoBG's error (12.4 at $N = 100$) and AoBG has 2.6 (H9 confirmed for
  one model family, refuted for the other).

Step sizes were chosen from a four-value grid and 7 of 45 choices fell on an
edge of it, so a wider grid could change individual cells.

![descent](figures/descent.png)

### 3.8 A diagnostic for "do not trust this FoBG batch" (H10: refuted)

Label: the FoBG's RMSE exceeds the ZoBG's at $N = 100$ (true in 56% of 251
settings). Scores come from one batch of 100 FoBG rollouts. Intervals resample
the 27 simulator groups.

| score | AUROC, all | hold out hop | push | throw | hold out stiffness |
|---|---|---|---|---|---|
| S1 relative standard error | 0.82 [0.71, 0.92] | 0.88 | 0.75 | 0.80 | 0.79 |
| S2 contact-mode mismatch | 0.69 [0.58, 0.80] | 0.80 | 0.47 | 0.74 | 0.64 |
| S3 paired FoBG minus ZoBG, z | 0.70 [0.58, 0.80] | 0.57 | 0.77 | 0.72 | 0.69 |

I predicted that empirical variance alone (S1) would fail and the other two
would work. The opposite happened: S1 is the best single score (the differences
S2 minus S1 and S3 minus S1 are $-0.13$ [$-0.25$, $0.00$] and $-0.12$
[$-0.29$, $+0.03$]). The reason is in 3.4: most failures in these tasks are
variance failures, and the batch's own standard error sees those. Counting
contact-mode changes is a poor guide: modes change in most rollouts whether or
not the gradient is good.

Post hoc: S1 does miss the case Suh et al. warn about. Of the 25 settings where
the FoBG is demonstrably biased, S1 flags 52% and S3, which costs no extra
rollouts, flags 100%. Flagging when either exceeds its threshold gives held-out
AUROC 0.85, 0.90, 0.83 and 0.78. Balanced accuracy with a threshold fitted on
other tasks or other stiffnesses is only 0.63 to 0.78 for S1, so this is a warning light, not a
decision rule.

![diagnostic](figures/diagnostic.png)

### 3.9 Where this agrees and disagrees with Suh et al. (2022)

Agrees: strict bias under discontinuities, with the size given by the jump
formula; empirical bias in the scalar example; FoBG variance rising with contact
stiffness and with horizon while ZoBG variance does not; FoBG clearly better
when contact is soft; descent with FoBG failing on the discontinuous and the
stiff tasks; an interpolation with an accuracy constraint avoiding the worst
outcomes.

Differs or adds:

1. With a penalty model whose force is continuous, stiffness gave large but
   *honest* variance. The low-coverage signature of empirical bias did not
   appear there.
2. It appeared instead in the complementarity model, as a consequence of time
   discretisation, and it gets worse as the step shrinks. So "use implicit time
   stepping" removes the stiffness problem and brings another.
3. For the penalty model the governing number is $hk/m$.
4. At an equal rollout budget the interpolated estimator was almost never the
   best of the three, and without its constraint it was as good as with it on
   penalty models.
5. A batch's own standard error predicted FoBG failure better than I expected
   (AUROC 0.82), but not the strictly biased cases.

## 4. Limitations

- Three hand-built tasks with two parameters each; bias and variance on scalar
  slices only. Nothing here is a policy with feedback.
- Point masses, constant contact normals, at most three contacts.
- One time step (0.002 s) for the main sweeps; the two time-step checks are post
  hoc and use one task.
- The penalty and complementarity versions of a task are not the same physics
  (`DERIVATIONS` 2.4), so costs are compared within a model only.
- The throw task has a 0.03%-wide band of parameters where the ball crosses the
  ledge corner within one step of the complementarity model and tunnels; it
  shows up as the second of the two jumps in 3.3.
- Descent: 20 seeds, 40 steps, one budget, a four-value step-size grid. Success
  rates have intervals of about $\pm 20$ points.
- The diagnostic was evaluated on settings that share simulators; intervals
  resample simulator groups, but there are only three tasks to hold out.
- Thirteen hypothesis parts and several post hoc looks, with no correction for
  multiplicity. Two of 117 ZoBG-anti mean errors exceeded 3 standard errors.
- The interpolated estimator uses a normal-approximation radius and a
  $\gamma$ fixed by a rule of mine, not the paper's Bernstein bound.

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
- Not that the diagnostic thresholds transfer. Only the ranking of the scores
  was tested out of sample.
- Nothing about hardware. This is simulation only.

## Sources

Listed in `docs/DERIVATIONS.md` ("Sources opened"), with the papers that are
named but were not opened marked as such.
