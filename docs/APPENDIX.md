# Appendix to the technical note: full results

Detail moved out of [`NOTE.md`](NOTE.md). **Simulation only, on 2-D toy
systems.** Every number comes from a committed script; hypothesis labels (H1 to
H10) refer to `PREDICTIONS.md`. Variances are per sample, medians over 9
parameter values on the scalar slice, $\sigma = 0.05$ in unit-box coordinates.
Intervals are 95% bootstrap unless stated.

## A. Results in full

Variances are per sample, medians over 9 parameter values on the scalar slice,
$\sigma = 0.05$ in unit-box coordinates. Intervals are 95% bootstrap. The
quadrature error of the reference is at most 0.13% of the largest gradient in
its group (`results/bias_variance_summary.json`).

### A.1 The scalar example reproduces (`scripts/exp_toy.py`)

For the ramp of width $\nu$ the measured FoBG variance follows the closed form
$\beta(1 - \beta)/\nu^2$ (61.0 against 61.3 at $\nu = 0.02$), ZoBG variance
stays near 3.9, and the coverage of a 100-sample FoBG batch's own interval
falls from 0.92 to 0.40 to 0.10 as $\nu$ goes 0.02, 0.004, 0.0008. For the
Heaviside step the FoBG is identically zero. This is Suh et al.'s empirical
bias (their Definition 3.4 and Example 3.6), on a ramp that is not the
function printed in their example, with the moments derived in `DERIVATIONS`
5.3.

![toy](figures/toy.png)

### A.2 Two discretisation effects derived while testing the simulator

Before any estimator experiment, checking trajectory gradients against
continuous-time saltation matrices turned up two effects that are derived in
`DERIVATIONS.md` and verified by unit tests.

- **Penalty model (4.4).** The exact derivative of the discrete rollout through
  one impact differs from the secant slope by up to
  $h\omega^2\tau = (h\omega)(\omega\tau)$, where $\omega^2 = k/m$ and $\tau$ is
  the time since the impact. The error depends on where inside a time step the
  touchdown fell and averages to zero over that phase. The phenomenon is known
  (Suh et al. Section 3.3; Paulus et al. 2025); the closed-form bound for one
  bounce is derived here. At $h = 0.002$ s and $k = 10^5$ ($h\omega = 0.63$,
  stable, but the contact half-period is 5 steps) the derivative of the bounce height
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
  like $1/h$. Gradient errors of time-stepping schemes that do not vanish with
  the step are a known phenomenon (Stewart and Anitescu 2010, abstract); these
  are two closed-form instances.

### A.3 Bias across a discontinuity (H2, H7: confirmed)

On *throw* the FoBG is biased with every contact model, and the bias is
the jump times the noise density (an elementary identity, not in Suh et al.
in this form; their Example 3.3 is the unit-step case),
$\mathbb{E}[\hat g_1] - F' = -\sum_j J_j\,p_\sigma(\theta_j - \theta)$
(`DERIVATIONS` 5.2). Measured and predicted agree within 1.2 standard errors at
all 9 parameter values and within 1.1% where the bias is large (12.525 against
12.531 predicted at the worst point, standard error 0.022, where the reference
gradient is $-15.308$ with quadrature error 0.0025). At the jump the
bias scales as $1/\sigma$ (fitted slopes $-0.999$ and $-1.036$). On the flat
"hit the face" side 94% to 100% of rollouts have zero gradient, the FoBG's
empirical variance is 0.01 to 1.3, and its own interval covers the truth 0% to
4% of the time. ZoBG is unbiased in expectation throughout, with variance 71 to
151. Its batches are not all honest either: within a few $\sigma$ of the jump,
where most samples sit on one side and rare ones cross, the 100-sample
ZoBG interval covers the reference 56%, 4% and 61% of the time at three of the
nine parameter values (92% to 95% elsewhere). Low coverage from rare large
terms is not special to the first-order estimator.

![bias](figures/bias_jump.png)

### A.4 Stiffness (H3, H4) and time step

| per-sample variance, median [IQR over 9 parameter values] | $k=10^2$ | $10^3$ | $10^4$ | $10^5$ | complementarity |
|---|---|---|---|---|---|
| push, FoBG | 0.049 [0.016, 0.15] | 0.071 [0.041, 0.16] | 0.69 [0.61, 1.2] | $3.1\times10^5$ [$4.7\times10^3$, $3.4\times10^7$] | 5.5 [2.5, 17] |
| push, ZoBG | 1.11 [0.55, 1.5] | 0.92 [0.79, 1.2] | 0.93 [0.57, 1.1] | 1.01 [0.55, 1.0] | 0.85 [0.44, 1.1] |
| hop, FoBG | | 0.84 [0.30, 2.9] | 0.45 [0.20, 5.9] | $1.8\times10^{13}$ [$1.4\times10^{13}$, $3.7\times10^{13}$] | 1.06 [0.15, 12] |
| hop, ZoBG | | 2.84 [0.87, 3.9] | 0.65 [0.15, 3.7] | 0.62 [0.53, 3.2] | 1.43 [0.50, 5.6] |
| throw, FoBG | | 30 [5.3, 91] | 595 [69, 1300] | $1.1\times10^{12}$ [$1.1\times10^{10}$, $2.5\times10^{13}$] | 3.4 [1.3, 4.7] |
| throw, ZoBG | | 151 [91, 220] | 136 [87, 320] | 91 [51, 300] | 71 [16, 210] |

The brackets are the spread across parameter values, not sampling error: each
variance is estimated from 10000 rollouts. At $k = 10^5$ the per-sample
distribution is heavy-tailed and the nine values on push run from $1\times10^2$
to $1\times10^{12}$, so only the order of magnitude of the median means
anything.

| | $k=10^2$ | $10^3$ | $10^4$ | $10^5$ |
|---|---|---|---|---|
| stability number $h\omega$ (must be below 2) | 0.02 | 0.063 | 0.2 | 0.63 |
| steps per contact half-period, $\pi/(h\omega)$ | 157 | 50 | 16 | 5 |
| $h\omega^2 = hk/m$ (1/s) | 0.2 | 2 | 20 | 200 |

So the stiffest setting is a stable but badly under-resolved contact, the
regime of Suh et al.'s Figure 5 just before their integrator goes unstable.

- With soft contact the FoBG is far better: on push at $k = 10^2$ its variance
  is 23 times lower than the ZoBG's. The crossover is between $10^4$ and
  $10^5$, and at $10^5$ the FoBG is unusable. ZoBG variance barely moves. This
  agrees with Suh et al.'s stiffness claim (their Example 3.8 and Figure 5: a
  1-D push through a spring-damper, variance against $k$ at a fixed step; and
  Section 5.2, descent with $k = 10$ against $k = 1000$). My push differs: 2-D
  discs, an impact followed by sliding under Coulomb friction, and a different
  damping law.
- The increase is not monotone on hop between $10^3$ and $10^4$ (H3 refuted in
  that part; the two interquartile ranges overlap).
- **Where I disagree with my own prediction (H4 refuted).** With the continuous
  penalty model the FoBG is unbiased at every stiffness, and the coverage of
  its own interval stays between 0.91 and 1.00 at $N = 100$, even at
  $k = 10^5$. Stiffness here produces honest variance: the batch's standard
  error tells you the estimate is bad. I expected the "confident but wrong"
  signature and did not find it for penalty contact.
- **Post hoc: the step size matters at fixed $k$.** At $k = 10^4$, a four times
  smaller step cut the FoBG variance on push by 8.5x [3.1, 18.1], from 0.69 to
  0.096; ZoBG stayed at 0.93 and 0.86. This agrees with Suh et al.'s remark
  that a smaller time step alleviates stiffness (their Section 3.3). It is one
  comparison on one task and cannot separate $h\omega^2$ from $h^2\omega^2$;
  squaring the one-impact bound of A.2 would predict 16x, which is inside the
  interval. Across $k$ at fixed $h$ the variance rises by 1.4x, 10x and
  $4.5\times10^5$x per decade, which no single power of $hk/m$ describes.

![stiffness](figures/stiffness.png)

### A.5 The complementarity model (H5: confirmed as written, but it missed the point)

Suh et al. (Section 6) expect optimisation-based implicit time-stepping
simulators (they name MuJoCo, Bullet, Dojo and others) to suffer less from
stiffness while geometric discontinuities remain, and leave the study to future
work. My model is a small exact complementarity solver, not one of those
simulators. For it, both halves hold: FoBG variance is 5.5 and
1.06 against $3.1\times10^5$ and $1.8\times10^{13}$ for the stiffest penalty
model, the FoBG is unbiased on push and hop, and it is biased on throw exactly
as in A.3.

What I did not predict: on push the complementarity FoBG has 6 times the
ZoBG's variance and 77 times that of the $k = 10^3$ penalty model, and the
coverage of its own interval at $N = 100$ is 0.58 (range 0.32 to 0.95; at
$N = 10$ it is as low as 0.08). Exact definition: a batch is 100 rollouts; its
interval is mean $\pm 1.96\,s/\sqrt{100}$ with $s$ the batch standard deviation;
it "covers" if the quadrature reference lies inside. Each parameter value has
100 disjoint batches and 0.58 is the median of the nine coverages (binomial
resampling of the nine: [0.51, 0.64]; pooled over the 900 batches: 0.58). A reviewer rerun with fresh noise and 2070 batches
gives a median of 0.57 and a pooled 0.60 [0.58, 0.62]
(`scripts/review_checks.py`). For comparison the ZoBG's interval covers 0.92
on the same settings, and the penalty FoBG's 0.94 to 0.96. This is the mechanism of A.2: most rollouts
agree with each other and are jointly off; rare ones carry the correction. A
second post hoc check confirms the derived $1/h$ law: with a four times smaller
step the variance rose by 4.2x [3.6, 5.6] (5.5 to 21.0) and the median
coverage fell to 0.18 [0.16, 0.24] (pooled over 900 batches: 0.29 [0.26,
0.32], because one parameter value stays at 0.91; these numbers rest on those
900 batches and were not rerun). The two-point law of `DERIVATIONS` (22) alone gives 0.48 and 0.15 for
the two step sizes. Refining the time step helps the penalty model's gradient and hurts this
one's.

### A.6 Horizon (H6: confirmed)

On hop, from 250 to 2000 steps the FoBG variance grows from 0.0018 to 219
(complementarity), $1.5\times10^{-5}$ to 6.5 ($k = 10^3$) and
$8.6\times10^{-5}$ to 391 ($k = 10^4$), while ZoBG stays between 0.09 and 3.0.
The FoBG is the better estimator up to about 1000 steps (4 hops) and the worse
one beyond. This is the trend of Suh et al.'s Figure 6 (a double pendulum,
Example 3.9) and of Metz et al.; I did not test whether the hopper is chaotic,
and its contact switches may be the cause instead.

![horizon](figures/horizon.png)

### A.7 Noise scale and sample count

Variance of one sample at the middle of each slice, FoBG / ZoBG:

| | $\sigma = 0.0125$ | 0.025 | 0.05 | 0.1 |
|---|---|---|---|---|
| throw, complementarity (next to the jump) | 1.4 / 4260 | 4.1 / 1890 | 4.7 / 415 | 4.5 / 96 |
| push, complementarity | 5.4 / 0.92 | 5.5 / 0.97 | 7.0 / 0.80 | 5.8 / 0.71 |
| push, $k = 10^4$ | 0.66 / 0.38 | 0.62 / 0.47 | 0.63 / 0.56 | 0.60 / 0.60 |
| hop, complementarity | 0.052 / 0.20 | 0.26 / 0.35 | 1.12 / 1.45 | 5.97 / 1.95 |
| hop, $k = 10^4$ | 0.030 / 0.17 | 2.02 / 0.83 | 5.75 / 1.31 | 6.33 / 1.88 |

Next to a jump, less smoothing makes the ZoBG much noisier (variance 44 times
higher at $\sigma = 0.0125$ than at 0.1) and makes the FoBG's bias larger
(A.3); the FoBG's own interval covers the truth 0% of the time at every
$\sigma$. On push the noise scale hardly matters. On the hopper the FoBG's
variance rises about 100-fold with $\sigma$, because wider noise reaches more
distinct contact sequences, while the ZoBG's rises about 10-fold.

Sample count. Away from jumps every estimator's RMSE falls like $1/\sqrt{N}$
(figure; medians over the 9 parameter values). The informative case is the
worst parameter value. On throw with the complementarity model, next to the
jump (true gradient $-15.3$), the RMSE at $N = 10, 100, 1000$ is

| FoBG | AoBG-inf | AoBG | ZoBG |
|---|---|---|---|
| 12.54, 12.53, 12.52 | 12.43, 12.41, 12.39 | 9.33, 2.62, 1.08 | 6.58, 2.01, 0.68 |

More samples do nothing for the FoBG or for the interpolation without its
accuracy constraint; with the constraint the interpolation follows the ZoBG at
about 1.3 to 1.6 times its error, the price of giving each half $N/2$ rollouts.

![samples](figures/samples.png)

### A.8 Optimisation (H8, H9)

Projected gradient descent, 16 rollouts per step, 40 steps, 20 seeds paired by
start, step size chosen on 5 separate seeds (`scripts/exp_descent.py`).

| success rate | FoBG | ZoBG | ZoBG-anti | AoBG | AoBG-inf |
|---|---|---|---|---|---|
| throw, complementarity | 55% | 65% | 70% | 55% | 50% |
| throw, $k=10^3$ | 45% | 65% | 70% | 75% | 55% |
| throw, $k=10^5$ | 35% | 55% | 40% | 65% | 70% |
| push, complementarity | 95% | 100% | 100% | 100% | 100% |
| push, $k=10^2$ | 100% | 100% | 100% | 100% | 100% |
| push, $k=10^5$ | 10% | 100% | 100% | 100% | 100% |
| hop, complementarity | 15% | 20% | 30% | 10% | 25% |
| hop, $k=10^3$ | 5% | 5% | 10% | 0% | 0% |
| hop, $k=10^5$ | 0% | 0% | 0% | 0% | 5% |

Each rate is over 20 seeds, so its interval is about $\pm 20$ points (Wilson
intervals are in `results/descent_summary.json`), and only large gaps mean
anything. Plain gradient descent with a fixed step and projection onto the
box: no momentum, no gradient clipping or normalisation, which would be the
first thing to try against heavy-tailed first-order gradients.

- *push* gives the two clear results. With soft contact FoBG is among the fastest
  to converge (figure) and ends level with ZoBG (final cost difference $+0.0001$ [$-0.0007$,
  $+0.0012$]). At $k = 10^5$ it succeeds on 2 of 20 seeds (Wilson interval 3%
  to 30%) against 20 of 20 (84% to 100%); on the 18 seeds where exactly one of
  the two succeeded it was always ZoBG (exact sign test $p = 8\times10^{-6}$),
  and FoBG ends 0.313 [0.264, 0.349] higher (H8b, H8c confirmed). Five of
  the 20 starting points already meet the threshold, so FoBG descent did worse
  than not moving. Its tuned step was the smallest of the four on offer, so a
  reviewer check repeated the cell with steps 3 to 100 times smaller than that
  (`scripts/review_checks.py`, post hoc): the smallest was again chosen and
  reached 3 of 20. On the tuning seeds all eight step sizes (multipliers
  0.001 to 3) left the mean smoothed cost at 0.27 to 0.36, against 0.010 for
  the ZoBG; the sweep is still not bracketed from below, and clipped or
  normalised steps were not tried. With the
  complementarity model it ends slightly higher than ZoBG, $+0.0039$
  [$-0.0002$, $+0.0116$], not a clear difference.
- *throw*: over all starts FoBG ends with a higher smoothed cost than ZoBG
  (paired differences 0.23 [0.02, 0.53], 0.49 [$-0.11$, 1.09], 1.27 [0.10,
  2.40]) and succeeds 10 to 20 points less often. From starts on the far side
  of the jump it succeeds in 27%, 20% and 42% of runs against 36%, 30% and 33%
  for ZoBG ($n = 10$ to 12). The predicted 30-point gap is not there (H8a not
  confirmed): ZoBG itself often fails to cross the plateau in 40 steps.
- *hop*: nobody solves it reliably at this budget and no difference between
  estimators is clear.
- *interpolation*: AoBG is the worst of {FoBG, ZoBG, AoBG} beyond its interval
  in 1 of 9 cells (hop, $k = 10^3$; H8d refuted there). Its mean weight on the
  FoBG was between 0.00 and 0.40 and exactly zero in 38% to 95% of steps: with
  8 + 8 rollouts the ZoBG half is too noisy to certify the FoBG half, so in
  descent AoBG was mostly the ZoBG on half the budget. Whether the accuracy
  constraint matters in descent is not resolved at 20 seeds (H9); at the
  estimator level it clearly does (A.7).

Step sizes were chosen separately for every (task, model, estimator) from the
same four-value grid, on 5 tuning seeds that are not among the 20 evaluation
seeds; all estimators share the 20 starting points. 8 of 45 choices fell on an
edge of the grid, so a wider grid could change individual cells. (On throw
with $k = 10^5$ the FoBG also sat on the bottom edge; the same check with
smaller steps gave 7 of 20, as before; 3 of those 20 starts already meet the
threshold.) The success criterion was fixed in
`PREDICTIONS.md` before the experiments.

Cost. The comparison is at equal rollouts, not equal compute. A first-order
rollout also propagates sensitivities: timed directly on 2000 rollouts it took
4.7 to 6.2 times as long as a rollout without them for penalty contact and 1.1
times for the complementarity model, where mode enumeration dominates (per
descent job, run four at a time, the FoBG took 2.9 to 4.9 and 1.1 to 1.2 times
the ZoBG's wall-clock). At equal compute
the FoBG would get fewer samples, so equal rollouts favours it.

A caution about this experiment. Its first run used a noise seed that was not
stable across processes (a bug: Python's `hash()` of a string). After the fix
(`zlib.crc32`) the run reproduces exactly, and the table above is from it; the
reviewer reran three of the 45 jobs and got the committed numbers to the last
digit. The first run's
cells differed by up to 35 points of success rate (hop, complementarity, FoBG:
50% then, 15% now). The two push results above were the same in both runs; the
throw and hop cells were not stable, which is why I do not read more into them.

![descent](figures/descent.png)

### A.9 A diagnostic for "do not trust this FoBG batch" (H10: refuted)

Label: the FoBG's RMSE exceeds the ZoBG's at $N = 100$ (true in 56% of 251
settings: this is the base rate; 224 of the settings are distinct, the rest
repeat a setting with fresh noise). Each score is defined on one batch of 100
FoBG rollouts; the table uses its median over a setting's 100 batches.
Intervals resample the 24 distinct simulators.

What "held out" means here. An AUROC has no fitted parameter, so the 0.82 is
simply the ranking quality over all settings, and the "hold out" columns are
the same statistic on subsets (their intervals are wide: 0.47 to 0.96 for
push). The only fitted quantity is a threshold, always fitted on the training
side of a split; the balanced accuracy it gives on the held-out side is 0.63
to 0.78 for S1. Score and label are computed from the same 10000 rollouts, and
S1 times the gradient's magnitude is close to the FoBG's RMSE whenever the FoBG
is unbiased, so S1 is tied to the label by construction. Two checks: scoring
on batches 1 to 50 and taking the FoBG error for the label from batches 51 to
100 (the ZoBG error still from all 100) gives 0.82; scoring one
batch rather than the median of 100 gives 0.80 [0.69, 0.90] for S1, 0.69 for
S2 and 0.59 [0.53, 0.65] for S3.

| score | AUROC, all | hold out hop | push | throw | hold out stiffness |
|---|---|---|---|---|---|
| S1 relative standard error | 0.82 [0.70, 0.92] | 0.88 | 0.75 | 0.80 | 0.79 |
| S2 contact-mode mismatch | 0.69 [0.58, 0.80] | 0.80 | 0.47 | 0.74 | 0.64 |
| S3 paired FoBG minus ZoBG, z | 0.70 [0.57, 0.81] | 0.57 | 0.77 | 0.72 | 0.69 |

I predicted that empirical variance alone (S1) would fail and the other two
would work. The opposite happened: S1 is the best single score (the differences
S2 minus S1 and S3 minus S1 are $-0.13$ [$-0.26$, $+0.01$] and $-0.12$
[$-0.29$, $+0.05$], so S1 is not separated from the other two at 95%). The reason is in A.4: most failures in these tasks are
variance failures, and the batch's own standard error sees those. Counting
contact-mode changes is a poor guide: modes change in most rollouts whether or
not the gradient is good.

Post hoc: S1 does miss the case Suh et al. warn about. Of the 25 settings where
the FoBG is demonstrably biased, S1 flags 52% and S3, which costs no extra
rollouts, flags 100% (using the median over 100 batches; from a single batch
S3 is a weak score, see above). Flagging when either exceeds its threshold gives held-out
AUROC 0.85, 0.90, 0.83 and 0.78. Balanced accuracy with a threshold fitted on
other tasks or other stiffnesses is only 0.63 to 0.78 for S1, so this is a warning light, not a
decision rule.

![diagnostic](figures/diagnostic.png)

## B. Provenance of the result files

- Two of 117 ZoBG-anti mean errors on the main grid exceeded 3 standard
  errors: the zero-variance case described below, and z = 3.05 on push,
  $k = 10^3$, which I cannot explain beyond chance among several hundred checks.
- `results/bias_variance.json` (251 settings) was produced by one full run of
  `scripts/exp_bias_variance.py` plus two partial reruns merged by setting id
  (`--only throw`, after the throw task's interpolation tolerance was
  recomputed for the ledge geometry, and `--only dt_compl`, a sweep added
  later). Each setting's noise is seeded by `[2026, id]`; the git history of the
  script shows the `dt_compl` settings were appended after all others, so no
  id moved; every stored `gamma` equals the one in the committed
  `results/landscapes.json`; and the reference gradient recomputed from the
  current code's landscapes equals the stored one in all 251 settings, so no
  setting comes from an older task definition. The reviewer reran 7 settings
  in full (two from the throw rerun, one from `dt_compl`, four from the full
  run) and got identical numbers. The file was not regenerated in one run (108
  worker-minutes), so for the sampled statistics of the other 244 settings
  this rests on the seeding argument.
- `results/descent.json` is from the run after the seed fix; 3 of its 45 jobs
  were rerun and are identical.
- `results/review_checks.json` holds the reviewer checks quoted above.
- The quadrature reference: its half-grid error is below 0.13% of the largest
  gradient in each (task, model) group, and below a third of the ZoBG-anti
  standard error of the mean in all but two settings. The exceptions are on
  the flat side of throw, where the zeroth-order estimators returned zero for
  essentially every sample (no sample crossed the jump), so their standard
  error is zero; that is the heavy-tail effect of A.3, not a reference error.
  Next to the jump at the smallest $\sigma$ the reference error (0.2% of the
  gradient) is 4 times the FoBG's standard error; the FoBG's bias there is 77%
  of the gradient, so nothing depends on it.
