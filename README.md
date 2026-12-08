# contact-grad: when can you trust a gradient through contact?

A small differentiable 2-D contact simulator written from scratch (numpy only,
hand-derived Jacobians), with two contact models, and a study that measures
when the first-order gradient through contact helps optimisation and when it
misleads. It tests the claims of Suh, Simchowitz, Zhang and Tedrake, "Do
Differentiable Simulators Give Better Policy Gradients?" (ICML 2022) on three
toy tasks.

**Simulation only. 2-D point masses. This says nothing about any production simulator.**

## What it found

Numbers are from the committed scripts below; variances are per sample, medians
over 9 parameter values, intervals are 95%. The full write-up with every
interval is in [`docs/NOTE.md`](https://github.com/rkparikh77/contact-grad/blob/main/docs/NOTE.md).

| variance of one gradient sample (push task) | k=1e2 | k=1e3 | k=1e4 | k=1e5 | complementarity |
|---|---|---|---|---|---|
| first-order | 0.049 | 0.071 | 0.69 | 310000 | 5.5 |
| zeroth-order | 1.11 | 0.92 | 0.93 | 1.01 | 0.85 |

- **Agrees with Suh et al.** Across a jump in the cost the first-order gradient
  is biased by exactly the jump times the noise density (measured 12.53,
  predicted 12.53, true gradient -15.3), and no number of samples fixes it.
  First-order variance grows with contact stiffness and with horizon (0.0018 to
  219 on the hopper with the complementarity model, from 250 to 2000 steps)
  while zeroth-order variance barely moves. With soft contact the first-order gradient is 23 times lower in
  variance.
- **Adds: the governing number is `h k / m`.** The exact derivative of a
  penalty-contact rollout through one impact is off by up to `(h k / m) * tau`,
  far more than the trajectory error. A four times smaller step at fixed k cut
  first-order variance by 8.5x [3.1, 18.1].
- **Adds: the complementarity model has its own problem.** It removes the
  stiffness blow-up (5.5 against 310000), but its time step hides the moment of
  impact: most rollouts report the same slightly wrong gradient and rare ones
  carry the correction. A 100-sample batch's own 95% interval covered the truth
  58% of the time on the push task, and 18% with a four times smaller step.
- **Optimisation.** At 16 rollouts per step, first-order descent solved the
  stiff push task on 2 of 20 seeds (zeroth-order: 20 of 20), and on the soft
  push task it was among the fastest to converge and ended level. On the throw task it ended
  with a higher cost on average, but success rates differed by only 10 to 20
  points with intervals of about 20, so that comparison is not resolved. The
  interpolated estimator put zero weight on the first-order term in 38% to 95%
  of steps: at this budget it was mostly the zeroth-order estimator on half the
  samples.
- **A prediction of mine that failed.** I expected a batch's empirical variance
  to be a poor warning sign. It was the best single one (AUROC 0.82 [0.71,
  0.92] over 251 settings), though it missed half of the strictly biased cases,
  which a free paired comparison with the zeroth-order estimate caught.

Of 13 pre-registered hypothesis parts, 7 were confirmed, 3 were mixed or
inconclusive, and 3 were refuted or not confirmed. See the Outcome table in
[`PREDICTIONS.md`](https://github.com/rkparikh77/contact-grad/blob/main/PREDICTIONS.md).

![stiffness](https://raw.githubusercontent.com/rkparikh77/contact-grad/main/docs/figures/stiffness.png)

## Install

```bash
pip install contact-grad            # core: numpy only
pip install "contact-grad[plots]"   # plus matplotlib, to regenerate the figures
```

From a clone: `pip install -e ".[test,plots]"` then `pytest -q`.

## A real example

[`examples/quickstart.py`](https://github.com/rkparikh77/contact-grad/blob/main/examples/quickstart.py)
drops a ball with a little sideways speed onto frictional ground and asks how
its resting position changes with the drop height. Output on this machine:

```text
continuous-time answer: d x_T / d y0 = vx / v_n = 0.1010

complementarity  smoothed gradient (quadrature) +0.1009
                 first-order : mean +0.1017  per-sample std    0.201  samples with zero gradient 80%
                 zeroth-order: mean +0.1012  per-sample std    0.146
penalty k=1e3    smoothed gradient (quadrature) +0.0994
                 first-order : mean +0.0938  per-sample std    1.889  samples with zero gradient 0%
                 zeroth-order: mean +0.0988  per-sample std    0.131
penalty k=1e5    smoothed gradient (quadrature) -0.2367
                 first-order : mean -27.0574  per-sample std 11093.137  samples with zero gradient 0%
                 zeroth-order: mean -0.7664  per-sample std   16.150
```

The complementarity model gets the right answer on average, but 80% of its
samples report a gradient of exactly zero and the rest report the friction
coefficient 0.5: the time step hides the moment of impact from most rollouts
([derivation](https://github.com/rkparikh77/contact-grad/blob/main/docs/DERIVATIONS.md), section 4.5).
At k = 1e5 the penalty model's first-order samples are useless (standard
deviation 11093), and with this time step the model is coarse enough that even
its smoothed gradient differs from the other two.

## Usage

```python
import numpy as np
from contact_grad import System, Contact, Penalty, Complementarity, rollout

# one point mass, coordinates (x, y); the ground is the contact  y >= 0
sys = System(mass=[1.0, 1.0], h=0.002, f0=[0.0, -9.81],
             contacts=[Contact(n=[0, 1], t=[1, 0], d=0.0, mu=0.5)])

model = Complementarity(sys)          # or Penalty(sys, k=1e4, c=0.5, vs=0.05)
x0 = np.array([[0.0, 0.8, 2.0, 0.0]])  # batch of states (q, v)
U = np.zeros((1, 500, 1))              # actions (batch, steps, nu)

# one step with its analytic Jacobians and the contact mode
x1, A, B, mode = model.step(x0, U[:, 0], jac=True)

# a rollout with forward sensitivities d x_T / d x_0
out = rollout(model, x0, U, dx0=np.eye(4)[None])
out["x"], out["S"], out["switches"]
```

Gradient estimators live in `contact_grad.estimators` (`draw`, `fo_terms`,
`zo_terms`, `zo_anti_terms`, `aobg`, `smoothed_reference_1d`, `diagnostics_1d`)
and the three tasks in `contact_grad.tasks` (`make_throw`, `make_push`,
`make_hop`).

## How it works

- **State and forces.** Point masses in 2-D with affine smooth forces (gravity,
  linear springs, actuators) and contacts whose gap is linear in the
  coordinates.
- **Penalty model.** Normal force `k d (1 + c d_dot)` in the penetration `d`,
  regularised Coulomb friction, semi-implicit Euler.
- **Complementarity model.** Inelastic time stepping with exact 2-D Coulomb
  friction, solved exactly by enumerating contact modes. Inside a mode the step
  is affine, so its Jacobian is a constant matrix.
- **Gradients.** Analytic Jacobians of both steps with respect to state, action
  and parameters, propagated forward along the rollout and checked against
  finite differences.
- **Estimators.** First-order (pathwise), zeroth-order (score function with a
  baseline, and antithetic pairs), and the interpolation of Suh et al. The
  reference gradient of the smoothed cost is a deterministic quadrature, which
  stays correct across jumps.

All of it is derived step by step in
[`docs/DERIVATIONS.md`](https://github.com/rkparikh77/contact-grad/blob/main/docs/DERIVATIONS.md),
with a table mapping each formula to the test that checks it. The write-up is
[`docs/NOTE.md`](https://github.com/rkparikh77/contact-grad/blob/main/docs/NOTE.md).
Hypotheses were committed before any experiment in
[`PREDICTIONS.md`](https://github.com/rkparikh77/contact-grad/blob/main/PREDICTIONS.md),
with outcomes appended, refuted ones included.

## Reproduce every number and figure

```bash
python scripts/exp_toy.py             # scalar anchor            -> results/toy.json, docs/figures/toy.png
python scripts/fig_landscapes.py      # experiment 1             -> results/landscapes.json, landscapes.png
python scripts/exp_bias_variance.py   # experiment 2 (4 cores)   -> results/bias_variance.json
python scripts/fig_bias_variance.py   #                          -> stiffness.png, bias_jump.png, horizon.png, samples.png
python scripts/exp_descent.py         # experiment 3 (4 cores)   -> results/descent.json
python scripts/fig_descent.py         #                          -> descent.png
python scripts/exp_diagnostic.py      # experiment 4             -> results/diagnostic.json, diagnostic.png
python scripts/derivation_checks.py   # numbers quoted in docs/DERIVATIONS.md
python examples/quickstart.py
```

Seeds are fixed in the scripts. Experiment 2 used 108 worker-minutes on this
machine (about 30 minutes on 4 processes) and experiment 3 about 18
worker-minutes (5 minutes on 4 processes). The
committed `results/bias_variance.json` was produced by one full run plus two
merged partial runs (`--only throw` after the throw task's interpolation
tolerance was recomputed for the ledge geometry, and `--only dt_compl` for a
sweep added later); a fresh full run does all of it in one go with the same
seeds.

## Limitations

- 2-D point masses only: no rotation, no curved geometry, constant contact
  normals. Three hand-built tasks with one or two parameters each.
- The complementarity model is inelastic and is solved by enumeration, which
  only scales to a handful of contacts.
- The penalty model uses explicit integration at a fixed step of 0.002 s. Much
  of the first-order variance found here depends on `h k / m`; an implicit or
  finer integrator would move the numbers.
- Bias and variance are measured on scalar slices of each task, because that is
  where an exact reference is cheap.
- Open-loop parameters only; no feedback policies, no learned models.
- The interpolated estimator uses a normal-approximation confidence radius, not
  the paper's Bernstein bound.

Not yet: 3-D, articulated robots, rotation and rolling friction, restitution in
the complementarity model, convex (Anitescu-style) relaxation alongside the
exact law, implicit integration of the penalty model, GPU, comparison with
MuJoCo or MJX gradients.

## Related work

Links I opened while building this:

- Suh, Simchowitz, Zhang, Tedrake, [Do Differentiable Simulators Give Better Policy Gradients?](https://arxiv.org/abs/2202.00817) (ICML 2022). The claims tested here. Their code, [hjsuh94/alpha_gradient](https://github.com/hjsuh94/alpha_gradient), is GPL-3.0; nothing was copied from it.
- Zhong, Han, Brikis, [Differentiable Physics Simulations with Contacts: Do They Have Correct Gradients w.r.t. Position, Velocity and Control?](https://arxiv.org/abs/2207.05060), code at [DesmondZhong/diff_sim_grads](https://github.com/DesmondZhong/diff_sim_grads). Compares gradients of existing simulators on collisions. This project instead builds the two contact models from scratch and measures estimator bias and variance against an exact smoothed reference.
- Pang, Suh, Yang, Tedrake, [Global Planning for Contact-Rich Manipulation via Local Smoothing of Quasi-dynamic Contact Models](https://arxiv.org/abs/2206.10787). Analytic versus randomised smoothing of contact.
- Metz, Freeman, Schoenholz, Kachman, [Gradients are Not All You Need](https://arxiv.org/abs/2111.05803). Chaos and exploding gradient variance.
- [A Tutorial on Complementarity-Based Contact Models for Robotics](https://arxiv.org/abs/2611.26600) (2026). The time-stepping formulations used here follow its description.
- [MuJoCo documentation, Computation chapter](https://mujoco.readthedocs.io/en/stable/computation/index.html). Soft convex contact.

Search record (2026-12-07): `gh search repos` for "differentiable simulator",
"differentiable contact", "differentiable simulator contact gradient",
"policy gradients differentiable simulators", "bundled gradients contact"; PyPI
name check for `contact-grad` (free). I found no package that pairs
from-scratch contact models with a bias and variance study of gradient
estimators.

## Licence

MIT.
