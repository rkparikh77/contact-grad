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
  the foot lands and lifts off 9 to 40 times in a rollout.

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

RESULTS_PLACEHOLDER
