# Derivations

Every formula the code or the note relies on is derived here and checked by a
test (table in section 6). Simulation only, 2-D point masses.

## 0. Notation and assumptions

- Generalised coordinates $q \in \mathbb{R}^{n_q}$, velocities $v = \dot q$, state
  $x = (q, v)$, action $u$, diagonal mass matrix $M$, time step $h$.
- Bodies are point masses (discs that do not rotate).
- **A1.** Smooth forces are affine: $F(q, v, u) = f_0 - K q - C v + B_u u$
  (gravity, linear springs and dampers, actuators).
- **A2.** Every contact $i$ has a gap that is linear in $q$:
  $\phi_i(q) = n_i^\top q - d_i$, with constant normal row $n_i^\top$ and
  tangent row $t_i^\top$. Ground, vertical faces, and disc-disc contact along a
  fixed line all have this form. $J_n$ and $J_t$ stack these rows, $J = [J_n; J_t]$.
- **A3.** A contact may carry a geometric predicate (for example "the ball is
  below the top of the ledge"). The predicate is the only place where the step
  map itself is discontinuous.
- $\delta_i = -\phi_i$ is the penetration, $\dot\delta_i = -n_i^\top v$,
  $v_{t,i} = t_i^\top v$.
- $p_\sigma$ is the density of $N(0, \sigma^2)$.

## 1. Equations of motion

Newton's second law with contact forces $\lambda_n \ge 0$ along the normals and
$\lambda_t$ along the tangents:

$$M \dot v = f_0 - K q - C v + B_u u + J_n^\top \lambda_n + J_t^\top \lambda_t, \qquad \dot q = v. \tag{1}$$

The two contact models differ only in how $\lambda$ is defined.

## 2. Penalty (spring-damper) contact

### 2.1 Force law

For an enabled contact with $\delta > 0$:

$$f_n = k\,\delta\,(1 + c\,\dot\delta)_+, \qquad f_t = -\mu f_n\,\mathrm{clip}(v_t / v_s, -1, 1), \tag{2}$$

and $f_n = f_t = 0$ otherwise. $k$ is the stiffness, $c$ a damping coefficient
(s/m), $v_s$ the slip tolerance of the regularised Coulomb law.

Why this form and not $k\delta + c'\dot\delta$: the latter is non-zero at
$\delta = 0$ when the bodies approach, so the force, and therefore the discrete
step map, would jump at touchdown by $h c' |\dot\delta| / m$. Form (2) vanishes
at $\delta = 0$, so the step map is continuous and locally Lipschitz. That keeps
"continuous but stiff" separate from "strictly discontinuous" in the
experiments. A force of the form $k\delta^n(1 + c\dot\delta)$ is usually
attributed to Hunt and Crossley (1975), whom Suh et al. name for spring-like
contact. That paper is background I did not consult; everything used here is
derived below.

### 2.2 Discrete update (semi-implicit Euler)

$$v^+ = v + h M^{-1}\big(F(q, v, u) + J_n^\top f_n + J_t^\top f_t\big), \qquad q^+ = q + h v^+. \tag{3}$$

Stability. For one mass on an undamped contact spring, (3) in the variables
$(\delta, \dot\delta)$ is the linear map

$$\begin{pmatrix}\delta^+\\ \dot\delta^+\end{pmatrix} = \underbrace{\begin{pmatrix}1 - h^2\omega^2 & h\\ -h\omega^2 & 1\end{pmatrix}}_{M_c}\begin{pmatrix}\delta\\ \dot\delta\end{pmatrix}, \qquad \omega^2 = k/m, \tag{4}$$

with $\det M_c = 1$ and $\mathrm{tr}\,M_c = 2 - h^2\omega^2$. Its eigenvalues lie
on the unit circle iff $|\mathrm{tr}| < 2$, that is $h\omega < 2$. The
constructor rejects $h\sqrt{k/m_{\min}} \ge 2$.

This is the standard limit, not a result of this project. Eliminating
$\dot\delta$ from (4) gives $\delta_{j+1} - 2\delta_j + \delta_{j-1} = -h^2\omega^2\delta_j$,
the Stormer-Verlet (leapfrog) recurrence, whose stability condition for
oscillatory motion is $h < 2/\omega$ (stated, for example, on the Wikipedia
page "Leapfrog integration"). The dimensionless number is $h\omega$; the
contact half-period $\pi/\omega$ is resolved by $\pi/(h\omega)$ steps: 157, 50,
16 and 5 steps for $k = 10^2 \dots 10^5$ at $h = 0.002$ s, $m = 1$ kg. At
$k = 10^5$ the integrator is stable but the contact is badly under-resolved.

### 2.3 Restitution of the penalty model

Take one mass, no gravity during the (short) contact, entering with speed
$v_{in} > 0$. With $w = \dot\delta$, (2) gives $m \dot w = -k\delta(1 + c w)$.
Using $\dot w = w\, dw/d\delta$ and separating variables:

$$\frac{w\,dw}{1 + c w} = -\omega^2 \delta\, d\delta.$$

Integrate from entry ($\delta = 0$, $w = v_{in}$) to exit ($\delta = 0$,
$w = -v_{out}$). The right side integrates to zero because $\delta$ returns to
zero. With $\int \frac{w}{1 + cw}dw = \frac{w}{c} - \frac{\ln(1 + cw)}{c^2}$:

$$a - \ln(1 + a) = -b - \ln(1 - b), \qquad a = c\,v_{in},\quad b = c\,v_{out} = e\,a. \tag{5}$$

So the coefficient of restitution $e$ depends on $c\,v_{in}$ only, **not on
$k$**. Limits: $a \to 0$ gives $e \to 1$; $a \to \infty$ gives $b \to 1$, i.e.
$v_{out} \to 1/c$. Since $b < 1$, $1 + c\dot\delta > 0$ throughout, so the
clamp $(\cdot)_+$ never acts in continuous time; it only guards the discrete map.

### 2.4 The stiff limit, and what it is the limit of

As $k \to \infty$ the contact lasts a time $\sim \pi/\omega \to 0$ and the
penalty model tends to an impact law with restitution $e(c\,v_{in})$ from (5).
The complementarity model of section 3 is inelastic ($e = 0$). So the two models
agree in the stiff limit only if also $c\,v_{in} \to \infty$. Likewise the
regularised friction in (2) is a viscous damper of coefficient $\mu f_n / v_s$
inside the band $|v_t| < v_s$: under a tangential load $F_t < \mu f_n$ the body
creeps at $v_t = v_s F_t / (\mu f_n)$ instead of sticking, so true stiction also
needs $v_s \to 0$. Persistent contact converges without conditions on $c$: at
rest $k\delta = mg$, so $\delta = mg/k$.

Measured on the pushing task (object displacement, penalty minus
complementarity, $h\sqrt{k}$ fixed at 0.2; `scripts/derivation_checks.py`,
asserted in `tests/test_sim.py`):

| case | $k=10^3$ | $10^4$ | $10^5$ | $10^6$ |
|---|---|---|---|---|
| impact, $c = 0.5$, $v_s = 0.05$ | 50.7 mm | 12.6 mm | 11.4 mm | 11.3 mm (plateau) |
| impact, $c = 5$, $v_s = 0.005$ | 20.8 mm | 6.4 mm | 2.0 mm | 0.65 mm |
| no impact, $c = 0.5$, $v_s = 0.05$ | 58.7 mm | 26.4 mm | 15.9 mm | 14.9 mm (plateau) |
| no impact, $c = 0.5$, $v_s = 0.005$ | 51.1 mm | 15.7 mm | 6.1 mm | 2.6 mm |

The experiments use $c = 0.5$ s/m and $v_s = 0.05$ m/s, so the penalty tasks
are close to, but not the same as, the complementarity tasks. The note compares
estimators within a model, not costs across models.

### 2.5 Derivative of the step

Write $\mathbb{1}_{on}$ for "enabled, $\delta > 0$ and $1 + c\dot\delta > 0$",
$s = \mathrm{clip}(v_t/v_s, -1, 1)$, and $\mathbb{1}_{band}$ for $|v_t| < v_s$.
From (2), using $\partial\delta/\partial q = -n^\top$,
$\partial\dot\delta/\partial v = -n^\top$:

$$\frac{\partial f_n}{\partial q} = -k(1 + c\dot\delta)\,\mathbb{1}_{on}\,n^\top, \qquad \frac{\partial f_n}{\partial v} = -k\,\delta\,c\,\mathbb{1}_{on}\,n^\top,$$

$$\frac{\partial f_t}{\partial q} = -\mu s\frac{\partial f_n}{\partial q}, \qquad \frac{\partial f_t}{\partial v} = -\mu s \frac{\partial f_n}{\partial v} - \frac{\mu f_n}{v_s}\mathbb{1}_{band}\,t^\top.$$

Let $F_q = -K + \sum_i (n_i\,\partial_q f_{n,i} + t_i\,\partial_q f_{t,i})$ and
$F_v$ likewise with $-C$. Differentiating (3):

$$\frac{\partial x^+}{\partial x} = \begin{pmatrix} I + h^2 M^{-1} F_q & h (I + h M^{-1} F_v)\\ h M^{-1} F_q & I + h M^{-1} F_v\end{pmatrix}, \qquad \frac{\partial x^+}{\partial u} = \begin{pmatrix} h^2 M^{-1} B_u\\ h M^{-1} B_u\end{pmatrix}. \tag{6}$$

Parameters. With $g = \sum_i (n_i\,\partial_p f_{n,i} + t_i\,\partial_p f_{t,i})$,
$\partial x^+/\partial p = (h^2 M^{-1} g,\ h M^{-1} g)$ and

$$\partial_k f_n = f_n / k,\quad \partial_k f_t = f_t / k;\qquad \partial_c f_n = k\,\delta\,\dot\delta\,\mathbb{1}_{on},\quad \partial_c f_t = -\mu s\,\partial_c f_n;\qquad \partial_{\mu_i} f_{t,i} = -f_{n,i}\,s_i.$$

### 2.6 Where the derivative jumps

The map (3) is continuous, and its Jacobian (6) is piecewise continuous. It
jumps on:

- **touchdown / lift-off**, $\delta = 0$: $\partial v^+/\partial q$ along the
  normal jumps from $0$ to $-h k (1 + c\dot\delta)/m$;
- **the damping clamp**, $1 + c\dot\delta = 0$ with $\delta > 0$;
- **the edges of the slip band**, $|v_t| = v_s$: $\partial f_t/\partial v$ loses
  the term $\mu f_n / v_s$;
- **a geometric predicate** (A3): here the map itself jumps.

## 3. Time-stepping complementarity contact

### 3.1 Conditions

Impulses $\lambda$ over one step, inelastic, gap-stabilised (a scheme of the
Stewart-Trinkle / Anitescu-Hart type as the tutorial of Beker et al. describes
them; the originals are background I did not consult):

$$v^+ = v_f + M^{-1} J^\top \lambda, \qquad v_f = v + h M^{-1} F(q, v, u), \qquad q^+ = q + h v^+, \tag{7}$$

$$0 \le \lambda_{n,i}\ \perp\ \phi_i(q)/h + n_i^\top v^+ \ge 0, \tag{8}$$

$$|\lambda_{t,i}| \le \mu_i \lambda_{n,i}, \qquad \lambda_{t,i} = -\mu_i \lambda_{n,i}\,\mathrm{sign}(t_i^\top v^+)\ \text{ if } t_i^\top v^+ \ne 0. \tag{9}$$

(8) says: no impulse unless the linearised gap at the end of the step,
$\phi + h\,n^\top v^+$, would be negative, and then just enough to bring it to
zero. (9) is Coulomb friction with maximum dissipation. In 2-D the friction cone
is the interval $[-\mu\lambda_n, \mu\lambda_n]$, so (8)-(9) are the exact
Coulomb law with no polyhedral approximation and no convex relaxation.

### 3.2 Solution by contact mode

Define the pre-impulse slack and the Delassus matrix

$$s = \begin{pmatrix}\phi/h + J_n v_f\\ J_t v_f\end{pmatrix}, \qquad W = J M^{-1} J^\top, \qquad s^+ = s + W\lambda .$$

Each contact is in one of four modes, each a pair of linear equations:

| mode | equations | validity |
|---|---|---|
| open | $\lambda_n = 0,\ \lambda_t = 0$ | $s^+_n \ge 0$ (or contact disabled) |
| stick | $s^+_n = 0,\ s^+_t = 0$ | $\lambda_n \ge 0,\ \lvert\lambda_t\rvert \le \mu\lambda_n$ |
| slide$+$ | $s^+_n = 0,\ \lambda_t = -\mu\lambda_n$ | $\lambda_n \ge 0,\ s^+_t \ge 0$ |
| slide$-$ | $s^+_n = 0,\ \lambda_t = +\mu\lambda_n$ | $\lambda_n \ge 0,\ s^+_t \le 0$ |

(For $\mu = 0$: open, or closed with $\lambda_t = 0$.) For a mode vector $m$
the equations stack to $A_m \lambda = -P_m s$, with $P_m$ the 0/1 diagonal that
picks the rows of the form "$s^+ = 0$". Hence

$$\lambda = L_m s, \qquad L_m = -A_m^{-1} P_m. \tag{10}$$

The code enumerates all modes ($4^K$ for $K$ frictional contacts; $K \le 3$
here), keeps those with invertible $A_m$, and takes the first valid one. A
sample with no valid mode is an error. I do not prove that the valid mode is
unique for several coupled frictional contacts; the tests check that a valid
mode exists on every sample tried and that tied modes give the same state.

Single ball on the ground ($W = I/m$), in closed form:

$$\lambda_n = m\,\max(0, -s_n), \qquad \lambda_t = \mathrm{clip}(-m\,s_t,\ -\mu\lambda_n,\ \mu\lambda_n). \tag{11}$$

Both expressions are continuous in $s$, so the step map is continuous, with
Lipschitz constant of order $1/h$ through $s_n = \phi/h + \dots$.

### 3.3 Derivative of the step

By A1 and A2, $s = s_x x + s_u u + s_0$ is affine in $(x, u)$ with constant
matrices, where, with $v_f = V_x x + V_u u + V_0$,
$V_x = [-hM^{-1}K,\ I - hM^{-1}C]$, $V_u = hM^{-1}B_u$:

$$s_x = J V_x + \begin{pmatrix}[J_n/h,\ 0]\\ 0\end{pmatrix}, \qquad s_u = J V_u .$$

Inside a mode, (7) and (10) give an **affine** step,

$$v^+ = (V_x + T_m s_x)\,x + (V_u + T_m s_u)\,u + \text{const}, \qquad T_m = M^{-1} J^\top L_m, \tag{12}$$

so $\partial x^+/\partial x = G_m$ and $\partial x^+/\partial u = H_m$ are
constant matrices per mode, with $q^+$ rows $[I, 0] + h\,\partial v^+/\partial x$.
The model is a continuous piecewise-affine map.

Friction coefficient. Only $A_m$ depends on $\mu_i$ (the entry $\pm 1$ in a
slide row), so

$$\frac{\partial L_m}{\partial \mu_i} = -A_m^{-1}\frac{\partial A_m}{\partial\mu_i} L_m, \qquad \frac{\partial v^+}{\partial\mu_i} = M^{-1}J^\top \frac{\partial L_m}{\partial\mu_i}\, s . \tag{13}$$

### 3.4 Where the derivative jumps: a ball striking the ground

Ball of mass $m$ at height $y$, vertical velocity $v$, frictionless. From (11),
with $v_f = v - gh$:

$$v^+ = \max(v - gh,\ -y/h) .$$

- open ($y/h + v - gh > 0$): $\ \partial v^+/\partial y = 0$, $\ \partial v^+/\partial v = 1$;
- closed: $\ \partial v^+/\partial y = -1/h$, $\ \partial v^+/\partial v = 0$.

**The one-step Jacobian jumps by exactly $-1/h$ in $\partial v^+/\partial y$ and
by $-1$ in $\partial v^+/\partial v$ at the switch surface $y = -h(v - gh)$,
while $v^+$ itself is continuous there.** In the closed mode $y^+ = y + h v^+ = 0$.
On the next step ($y = 0$) $v^{++} = \max(v^+ - gh, 0) = 0$, with zero
derivative: the $-1/h$ transient lasts one step and is then annihilated. Total
normal impulse over the two steps: $m(-y/h - v_f) + m(y/h + gh) = m(gh - v_f)$,
independent of $y$, as it must be.

Energy. In free flight, $E = \tfrac12 m v^2 + m g y$ changes per step by
$\tfrac12 m (v^+ - v)(v^+ + v) + m g h v^+ = -\tfrac12 m g^2 h^2 < 0$. In a
step with a normal impulse, $v^+ = -y/h \in [v - gh, 0]$ (the gap is linear, so
$y \ge 0$ always), and $\Delta E/m = \tfrac12 (v^{+2} - v^2) + g h v^+$ is convex
in $v^+$ with value $-\tfrac12 g^2h^2$ at $v^+ = v - gh$ and $-\tfrac12 v^2$ at
$v^+ = 0$, so it is $\le 0$ on the whole interval. Friction opposes the
tangential velocity. So the ball's energy never increases.

## 4. Gradients along a trajectory, against continuous time

Sensitivities are propagated forward: $S_{t+1} = A_t S_t + B_t\,\partial u_t/\partial\theta$,
$S_0 = \partial x_0/\partial\theta$, and $\nabla_\theta f = \nabla c(x_T)^\top S_T$.
This is the exact derivative of the discrete rollout wherever it exists.

### 4.1 Saltation matrix of an impact

For a hybrid system with flow $\dot x = \mathsf{f}(x)$, guard $g(x) = 0$ and
reset $x^+ = R(x^-)$, a perturbation $\delta x^-$ just before the event maps to
$\delta x^+ = \Xi\,\delta x^-$ with

$$\Xi = D R + \frac{\big(\mathsf{f}^+ - D R\,\mathsf{f}^-\big)\,\nabla g^\top}{\nabla g^\top \mathsf{f}^-} .$$

The second term accounts for the change in event time,
$\delta t = -\nabla g^\top\delta x^- / \nabla g^\top \mathsf{f}^-$. For a ball
with restitution $e$: $x = (y, v)$, $g = y$, $R = (y, -ev)$,
$\mathsf{f}^- = (v^-, -g)$, $\mathsf{f}^+ = (-e v^-, -g)$:

$$\Xi = \begin{pmatrix} -e & 0\\ -(1 + e)\,g / v^- & -e\end{pmatrix}, \qquad v^- < 0. \tag{14}$$

**Size of the jump in sensitivity at the impact:** $\partial y/\partial y$ goes
from $+1$ to $-e$, a jump of $-(1 + e)$, and a position perturbation creates a
velocity perturbation $(1 + e)\,g/|v^-|$.

### 4.2 Inelastic impact with friction

Ball dropped from $y_0$ with horizontal speed $v_x$, friction $\mu$. It hits at
$t_i = \sqrt{2y_0/g}$ with normal speed $v_n = g t_i$. The impact removes
$\mu v_n$ of tangential speed (if $v_x > \mu v_n$), then the ball slides to rest
over $(v_x - \mu v_n)^2/(2\mu g)$:

$$x_T = v_x t_i + \frac{(v_x - \mu v_n)^2}{2\mu g} .$$

With $dt_i/dy_0 = 1/v_n$ and $dv_n/dy_0 = g/v_n$:

$$\frac{dx_T}{dy_0} = \frac{v_x}{v_n} - \frac{v_x - \mu v_n}{\mu g}\cdot\frac{\mu g}{v_n} = \mu, \qquad \frac{dx_T}{dv_x} = t_i + \frac{v_x - \mu v_n}{\mu g} . \tag{15}$$

The complementarity model reproduces both to $O(h)$.

### 4.3 Elastic bounce

Ball dropped from rest at $y_0$, elastic. It bounces at $t_b = \sqrt{2y_0/g}$
with speed $v_b = g t_b$, and at time $T = t_b + \tau$,
$y(T) = v_b\tau - \tfrac12 g\tau^2$. With $dv_b/dy_0 = g/v_b$,
$d\tau/dy_0 = -1/v_b$:

$$\frac{dy(T)}{dy_0} = \frac{g\tau}{v_b} - \frac{v_b - g\tau}{v_b} = \frac{2g\tau}{v_b} - 1 . \tag{16}$$

This is (14) with $e = 1$ applied to $\delta x^- = (1, 0)$: $\delta y^+ = -1$,
$\delta v^+ = 2g/v_b$. The penalty model with $c = 0$ tends to (16) with error
$\propto 1/\sqrt{k}$ (the finite contact time $\pi/\omega$), **if** the slope is
measured as a secant over many touchdown phases.

### 4.4 Pathwise derivative through a penalty impact: a phase error bounded by $h\omega^2\tau$

The pointwise derivative of the discrete penalty map is not (16). In contact
(no damping) the state follows (4), so over the $n$ contact steps of a given
rollout the sensitivity is multiplied by $M_c^n$. For a unimodular $2\times 2$
matrix with $\mathrm{tr} = 2\cos\varphi$,
$M_c^n = \frac{\sin n\varphi}{\sin\varphi} M_c - \frac{\sin (n-1)\varphi}{\sin\varphi} I$,
so the entry that maps an entry-position perturbation to an exit-velocity
perturbation is

$$[M_c^n]_{21} = -h\omega^2\,\frac{\sin n\varphi}{\sin\varphi}, \qquad \cos\varphi = 1 - \tfrac12 h^2\omega^2 .$$

A half oscillation needs $n\varphi = \pi$, but $n$ is an integer:
$n\varphi = \pi + \varepsilon$ with $|\varepsilon| \le \varphi$, where
$\varepsilon$ depends on where inside a time step touchdown happened. Then

$$\big|[M_c^n]_{21}\big| = h\omega^2\,\frac{|\sin\varepsilon|}{\sin\varphi} \le h\omega^2 = \frac{h k}{m} . \tag{17}$$

Units: this entry maps a position perturbation to a velocity perturbation, so
$hk/m = h\omega^2$ is a rate (1/s), not a dimensionless number. It is also
exactly the size of the one-step Jacobian entry $\partial v^+/\partial q$ of
section 2.6. What (17) adds is that the product over the whole contact phase
does not grow beyond that one-step size. (With gravity acting during contact
the half oscillation is longer in phase by $2\arctan(g/(\omega v_b))$, which is how the
penalty model produces the $2g/v_b$ of (16); the deviation from it is still
bounded by about $h\omega^2$.)

In continuous time this entry is exactly zero for a half oscillation; the true
position-to-velocity coupling, $2g/v_b$ in (16), comes from the event time, and
the discrete map only recovers it on average over the phase. A velocity error of
up to $h\omega^2$ per unit of entry perturbation, carried for a time $\tau$ after
the impact, gives the dimensionless error

$$\Big|\frac{\partial y(T)}{\partial y_0}\Big|_{\text{pathwise}} - \text{secant slope}\Big| \ \lesssim\ h\omega^2\tau = \frac{h k}{m}\,\tau = (h\omega)\,(\omega\tau) . \tag{18}$$

In words: the number of steps spent in contact is an integer, so the contact
duration is quantised to one step $h$; the exit velocity's sensitivity to the
entry position changes at rate $\omega^2$ per unit of contact duration; and the
resulting velocity error is integrated over the remaining time $\tau$. The
dimensionless group is the stability number $h\omega$ times $\omega\tau$, the
contact-oscillation phase that fits in the time left after the impact.

Consequences:

- For this one-impact derivative the error follows $h\omega^2\tau$, not the
  stability number $h\omega$ alone (the table below has rows with larger
  $h\omega$ and smaller error). Stability needs $h\omega < 2$; an accurate
  pathwise derivative needs $h\omega \ll 1/(\omega\tau)$, which is stricter by the
  factor $\omega\tau$. At $h = 0.002$ s, $m = 1$ kg:
  $hk/m = 0.2, 2, 20, 200\ \mathrm{s}^{-1}$ for $k = 10^2 \dots 10^5$.
- The map is continuous, so the average of the derivative over the phase is the
  secant slope: the FoBG is unbiased in expectation. But the error is
  concentrated on a few phases (measured: at $hk/m = 200$ the derivative ranges
  from $-24.7$ to $+2.3$ around a secant slope of $-0.22$), which is the
  structure Suh et al. call empirical bias.
- I do **not** have a law for the FoBG variance on the tasks. Squaring (18)
  suggests a variance of order $(h\omega^2\tau)^2$ after one impact, but on the
  push task the measured variance rises by factors 1.4, 10 and $4.5\times10^5$
  per decade of $k$, which is no power law, and the one time-step check
  (a 4 times smaller $h$ at $k = 10^4$ cut the variance 8.5 times, interval
  3.1 to 18.1) cannot tell $h\omega^2$ from $h^2\omega^2$.

**Is this new? No.** That gradients through penalty contact degrade with
stiffness and step size is known. Suh et al. define a discrete system as stiff
when its one-step map has a large gradient, note that a stiff spring makes it
so (their footnotes 1 and 2), and say that lowering the time step alleviates
the variance at more computation (Section 3.3; their Figure 5 varies $k$ at a
fixed step until the semi-implicit integrator goes unstable). Paulus et al.
(arXiv:2506.14186, Section 3) show a point mass bouncing on a penalty contact
under semi-implicit Euler whose loss and gradient oscillate with the initial
height, report that the error grows with stiffness, contact velocity and step
size, and fix it with adaptive integration; they give no closed form. Hu et
al.'s time-of-impact correction addresses the analogous error for impulse
contact (as described by Paulus et al.; I did not open Hu et al.). What is
derived here, and checked by tests, is only the closed-form bound (17)-(18)
for one undamped bounce.

Bound (18) is measured to hold, and to be tight within a factor of about 4, for
$hk/m$ from 0.25 to 200 s$^{-1}$ (`scripts/derivation_checks.py`; $\tau = 0.131$ s):

| $k$ | $h$ | $hk/m$ (1/s) | $h\omega$ | secant slope | pathwise min | pathwise max | max error | bound |
|---|---|---|---|---|---|---|---|---|
| $10^4$ | $2.5\times10^{-5}$ | 0.25 | 0.003 | $-0.380$ | $-0.398$ | $-0.372$ | 0.018 | 0.033 |
| $10^4$ | $10^{-4}$ | 1 | 0.010 | $-0.380$ | $-0.425$ | $-0.320$ | 0.060 | 0.131 |
| $10^4$ | $4\times10^{-4}$ | 4 | 0.040 | $-0.379$ | $-0.430$ | $-0.004$ | 0.375 | 0.523 |
| $10^5$ | $10^{-4}$ | 10 | 0.032 | $-0.243$ | $-1.414$ | $-0.202$ | 1.171 | 1.307 |
| $10^3$ | $2\times10^{-3}$ | 2 | 0.063 | $-0.818$ | $-0.910$ | $-0.746$ | 0.092 | 0.261 |
| $10^4$ | $2\times10^{-3}$ | 20 | 0.200 | $-0.373$ | $-2.373$ | $-0.300$ | 2.000 | 2.614 |
| $10^5$ | $2\times10^{-3}$ | 200 | 0.632 | $-0.216$ | $-24.677$ | $+2.315$ | 24.461 | 26.145 |

### 4.5 Pathwise derivative through a sticking impact in the complementarity model

Same drop as 4.2 but with $v_x < \mu v_n$, so the ball sticks on impact. In
continuous time $x_T = v_x t_i$ and

$$\frac{dx_T}{dy_0} = \frac{v_x}{v_n} . \tag{19}$$

In the discrete model let step $j$ be the first with an impulse,
$\lambda_1 = m(-\phi/h - v_f)$, where $\phi$ is the gap before that step. As
the drop height varies, $-\phi/h - v_f$ sweeps $(0, v_n)$ uniformly (to $O(h)$).

- If $\mu\lambda_1 \ge m v_x$ the ball sticks at once: $x_T = x_j$, which does
  not depend on $\phi$. **Derivative exactly 0.**
- Otherwise it slides for one step with $v_x^+ = v_x - \mu\lambda_1/m = v_x + \mu(\phi/h + v_f)$
  and sticks on the next: $x_T = x_j + h v_x^+$, so
  $\partial x_T/\partial\phi = \mu$. **Derivative exactly $\mu$.**

The second case has probability $\beta = P(\mu\lambda_1 < m v_x) = v_x/(\mu v_n)$.
So the pathwise derivative is the random variable

$$\frac{\partial x_T}{\partial y_0} = \begin{cases}\mu & \text{with probability } \beta = \dfrac{v_x}{\mu v_n}\\[4pt] 0 & \text{with probability } 1 - \beta\end{cases}, \qquad \text{mean } \beta\mu = \frac{v_x}{v_n}. \tag{20}$$

The mean equals (19), so the FoBG is unbiased, but for $v_x \ll \mu v_n$ nearly
every sample reports zero. A batch of $N$ reports exactly zero with zero
empirical variance with probability $(1 - \beta)^N$. This is
$(\beta, \Delta, 0)$-empirical bias in the sense of Suh et al. Definition 3.4
(event: the derivative is 0, probability $1 - \beta$, $\Delta = v_x/v_n$, spread $S = 0$),
produced by the time discretisation of an inelastic impact, in a model with no
stiffness parameter at all.

### 4.6 Impact onto a body held by friction: the contact time hides in rare samples

A pusher (mass $m_p$, speed $v_p$, frictionless) hits an object at rest (mass
$m_o$, ground friction $\mu$); no other forces. In continuous time the impact
is inelastic, $v_c = m_p v_p/(m_p + m_o)$, friction then stops both, and the
object's travel does not depend on the initial gap $g_0$ between them:
$\partial(\text{travel})/\partial g_0 = 0$.

Discrete model. Let step $j$ be the first with a contact impulse, with gap
$\phi$ before it and pusher free velocity $v_{p,f}$.

- *Typical case: the object slides during the impact step.* The contact closes
  the gap at the end of the step, $v_p^+ - v_o^+ = \phi/h$, and momentum is
  shared, so $v_o^+ = v_{cm} - \frac{m_p}{m_p + m_o}\frac{\phi}{h}$ with
  $v_{cm}$ independent of $\phi$. The object's position moves by $h v_o^+$;
  on the next step the relative velocity is zeroed and every later step is the
  same for all $\phi$. Hence

$$\frac{\partial(\text{travel})}{\partial g_0} = -\frac{m_p}{m_p + m_o} .$$

- *Rare case: the object sticks during the impact step.* If the impulse needed
  to close the gap, $\lambda_c = m_p(v_{p,f} - \phi/h)$, is below the friction
  capacity $\mu m_o g h$, the object does not move and the ground absorbs
  $\lambda_c$. As $g_0$ varies, $v_{p,f} - \phi/h$ sweeps $(0, v_p)$
  uniformly, so this happens on a fraction

$$\beta = \frac{\mu\,m_o\,g\,h}{m_p\,v_p}$$

  of touchdown phases. There $v_p^+ = \phi/h$, so
  $\partial v_p^+/\partial\phi = 1/h$ and the common velocity after the next
  step changes by $\frac{m_p}{m_p + m_o}\frac{1}{h}$ per unit gap.

Directly: after the next step the pair moves with a common velocity
$v_c \approx m_p v_p/(m_p + m_o)$ and friction stops it with deceleration
$a = \mu m_o g/(m_p + m_o)$, so the travel changes by $v_c/a$ per unit of $v_c$,
and $\partial(\text{travel})/\partial\phi \approx \frac{m_p}{(m_p + m_o)h}\cdot\frac{m_p v_p}{\mu m_o g} = \frac{m_p}{m_p + m_o}\cdot\frac{1}{\beta}$
(76.5 for the numbers below). The same value follows, to leading order in
$\beta$, from continuity: the average derivative over the phase must be the
continuous-time value 0, which gives

$$\frac{\partial(\text{travel})}{\partial g_0} = \begin{cases} -\dfrac{m_p}{m_p + m_o} & \text{w.p. } 1 - \beta\\[6pt] +\dfrac{1 - \beta}{\beta}\dfrac{m_p}{m_p + m_o} & \text{w.p. } \beta\end{cases}, \qquad \mathrm{Var} = \Big(\frac{m_p}{m_p + m_o}\Big)^2\frac{1 - \beta}{\beta} \propto \frac{1}{h}. \tag{22}$$

With $m_p = m_o$, $\mu = 0.5$, $v_p = 1.5$ m/s, $h = 0.002$ s:
$\beta = 0.0065$, values $-0.5$ and $+76$, variance 38. (Consistent with Suh et
al. Lemma 3.5, $\mathrm{Var} \ge (1 - \beta)^2\Delta^2/\beta$ with
$\Delta = m_p/(m_p + m_o)$ and zero mean: 37.7.) So:

- almost every rollout reports $-0.5$ where the answer is $0$, with no spread
  at all: a batch of $N$ misses the rare case with probability
  $(1 - \beta)^N$ (52% at $N = 100$);
- **refining the time step makes it worse**: $\beta \propto h$, so the
  variance grows like $1/h$. This is the opposite of the penalty model, whose
  phase error (18) shrinks with $h$.

Stewart and Anitescu (2010) study exactly this kind of failure: according to
its abstract (the only part I read, on the OSTI record) differentiating a
time-stepping simulation of a system with a discontinuous right-hand side can
give gradient errors that do not vanish with the step size, and smoothing
recovers the gradient when the step shrinks faster than the smoothing
parameter. (20) and (22) are two concrete instances in this model, so they are
examples of a known phenomenon, worked out in closed form for these two cases.

## 5. Gradient estimators

Objective $F(\theta) = \mathbb{E}_w f(\theta + w)$, $w \sim N(0, \sigma^2 I)$.

### 5.1 Zeroth order

$\nabla F(\theta) = \nabla_\theta \int f(t)\,p_\sigma(t - \theta)\,dt = \int f(t)\frac{t - \theta}{\sigma^2}p_\sigma(t - \theta)\,dt = \frac{1}{\sigma^2}\mathbb{E}[f(\theta + w)\,w]$,
valid for any $f$ of polynomial growth, jumps included. Since
$\mathbb{E}[w] = 0$, subtracting the baseline $f(\theta)$ keeps the mean:

$$\hat g_0 = \frac{(f(\theta + w) - f(\theta))\,w}{\sigma^2}, \qquad \hat g_{0,\text{anti}} = \frac{(f(\theta + w) - f(\theta - w))\,w}{2\sigma^2},$$

the second because $w$ and $-w$ have the same law. The quadrature reference
evaluates the integral above on a fine grid of $t$.

### 5.2 First order, and its bias across jumps

$\hat g_1 = \nabla f(\theta + w)$. Let scalar $f$ be piecewise $C^1$ with jumps
$J_j = f(\theta_j^+) - f(\theta_j^-)$. Integrating
$F'(\theta) = -\int f(t)\,p_\sigma'(t - \theta)\,dt$ by parts on each smooth
piece leaves the boundary terms:

$$F'(\theta) = \mathbb{E}[f'(\theta + w)] + \sum_j J_j\,p_\sigma(\theta_j - \theta) \quad\Longrightarrow\quad \mathbb{E}[\hat g_1] - F'(\theta) = -\sum_j J_j\,p_\sigma(\theta_j - \theta). \tag{21}$$

At a jump ($\theta = \theta_j$) the bias is $-J_j/(\sqrt{2\pi}\sigma)$: it
grows as the smoothing shrinks and no number of samples removes it.

Independent check: for a pure step $f = J\,\mathbb{1}[t > \theta_j]$,
$F(\theta) = J\,\Phi((\theta - \theta_j)/\sigma)$, so
$F' = J\,p_\sigma(\theta - \theta_j)$ while $\hat g_1 \equiv 0$: bias
$-J\,p_\sigma$, and (21) is this plus linearity. Suh et al. state the bias
qualitatively (FoBG unbiased under Lipschitz dynamics, Lemma 3.2; biased for
the Heaviside, Example 3.3, which is the case $J = 1$). Identity (21) is
elementary and is not claimed as new.

### 5.3 The ramp (soft Heaviside)

$f(t) = \mathrm{clip}(t/\nu + \tfrac12, 0, 1)$. $f' = 1/\nu$ on $|t| < \nu/2$,
else 0. With $\beta = P(|\theta + w| < \nu/2) = \Phi\big(\tfrac{\nu/2 - \theta}{\sigma}\big) - \Phi\big(\tfrac{-\nu/2 - \theta}{\sigma}\big)$:

$$F'(\theta) = \frac{\beta}{\nu}, \qquad \mathrm{Var}[\hat g_1] = \frac{\beta(1 - \beta)}{\nu^2} \approx \frac{p_\sigma(\theta)}{\nu}\ (\nu \to 0), \qquad P(\text{all } N \text{ samples are } 0) = (1 - \beta)^N .$$

At $\nu = 0$ (Heaviside): $\hat g_1 \equiv 0$ and $F' = p_\sigma(\theta)$.
(The paper's Example 3.6 prints the relaxation as $2t/\nu$ on
$|t| \le \nu/2$ and the Heaviside outside, which equals $-1$ at $t = -\nu/2$
where the Heaviside is 0, so I use this ramp instead and derive its moments
here. It is a different function from theirs, with the same qualitative
behaviour.)

### 5.4 Interpolation (AoBG), after Suh et al. Section 4

$\bar g_\alpha = \alpha \bar g_1 + (1 - \alpha)\bar g_0$ from independent
samples. Minimising $\alpha^2\hat\sigma_1^2 + (1 - \alpha)^2\hat\sigma_0^2$
gives $\alpha_\infty = \hat\sigma_0^2/(\hat\sigma_1^2 + \hat\sigma_0^2)$; the
accuracy constraint $\epsilon + \alpha\,\lVert\bar g_1 - \bar g_0\rVert \le \gamma$
caps it at $(\gamma - \epsilon)/\lVert\bar g_1 - \bar g_0\rVert$, and
$\alpha = 0$ if $\epsilon > \gamma$. **Deviation from the paper:** I use
$\epsilon = 1.96\sqrt{\hat\sigma_0^2/N_0}$ instead of their Bernstein radius,
which needs a user-chosen range.

## 6. Which test checks which formula

| formula | test (`tests/`) |
|---|---|
| (3) free flight, semi-implicit Euler closed form | `test_free_flight_matches_semi_implicit_euler` |
| (4) stability bound | `test_unstable_stiffness_is_rejected` |
| (5) restitution of the penalty model | `test_penalty_restitution_matches_derived_formula` |
| 2.4 stiff limit and its plateaus | `test_stiff_limit_persistent_contact_converges_to_complementarity`, `test_stiff_limit_of_pushing_needs_damping_and_slip_tolerance_too` |
| (6), (12), (13) Jacobians | `test_step_jacobians_match_finite_differences`, `test_parameter_derivatives_match_finite_differences`, `test_rollout_gradient_matches_finite_differences` |
| 2.6, 3.4 Jacobian jumps at touchdown | `test_penalty_one_step_jacobian_jump_at_touchdown`, `test_complementarity_one_step_jacobian_jump_at_touchdown` |
| (10) a valid mode always exists; ties agree | `test_every_sample_has_a_valid_mode`, `test_tie_between_modes_gives_the_same_state` |
| 3.4 energy; momentum; friction | `test_complementarity_energy_never_increases`, `test_penalty_elastic_bounce_conserves_energy_to_first_order`, `test_collision_conserves_momentum_both_models`, `test_sliding_stops_after_v2_over_2mug`, `test_static_friction_holds_below_mu_m_g` |
| (15) inelastic impact gradient | `test_inelastic_impact_gradient_matches_saltation` |
| (16) elastic bounce, secant slope | `test_stiff_elastic_bounce_secant_slope_tends_to_saltation` |
| (17), (18) phase error $h\omega^2\tau$ | `test_contact_rotation_residual_is_bounded_by_h_omega_squared`, `test_pathwise_derivative_through_penalty_bounce_has_phase_error_h_k_over_m`, `test_pathwise_derivative_is_accurate_only_when_h_k_over_m_is_small` |
| (20) sticking impact: 0 or $\mu$ | `test_sticking_impact_gradient_is_zero_or_mu_and_right_only_on_average` |
| (22) impact onto a frictional body: $-1/2$ or $+(1-\beta)/(2\beta)$ | `test_impact_onto_a_frictional_body_hides_the_contact_time_in_rare_samples` |
| 5.1 unbiased zeroth order, reference | `test_all_estimators_agree_on_a_smooth_function`, `test_reference_quadrature_matches_closed_form_across_a_jump`, `test_reference_agrees_with_antithetic_zobg_on_a_contact_task` |
| 5.3 ramp moments | `test_heaviside_fobg_is_zero_and_zobg_matches_the_gaussian_density`, `test_ramp_fobg_mean_and_variance_match_closed_form`, `test_ramp_variance_grows_like_one_over_nu` |
| 5.4 interpolation weight | `test_alpha_rule_cases` |
| (21) FoBG bias across a jump | `test_fobg_bias_across_jumps_is_minus_jump_times_density`; also measured on the throw task, figure `docs/figures/bias_jump.png` |
| (11), (3) and their derivatives, against scalar re-implementations that do not use `sim.py` | `test_complementarity_ball_matches_an_independent_scalar_implementation`, `test_penalty_bounce_matches_an_independent_scalar_implementation` |

## Sources opened

- H. J. T. Suh, M. Simchowitz, K. Zhang, R. Tedrake, "Do Differentiable Simulators Give Better Policy Gradients?", ICML 2022, arXiv:2202.00817 (main text and Appendix C).
- T. Pang, H. J. T. Suh, L. Yang, R. Tedrake, "Global Planning for Contact-Rich Manipulation via Local Smoothing of Quasi-dynamic Contact Models", arXiv:2206.10787 (abstract and the passages on Anitescu's relaxation and log-barrier smoothing).
- L. Metz, C. D. Freeman, S. S. Schoenholz, T. Kachman, "Gradients are Not All You Need", arXiv:2111.05803 (first six pages).
- O. Beker, A. R. Geist, M. Posa, M. Toussaint, J. Carpentier, G. Martius, "A Tutorial on Complementarity-Based Contact Models for Robotics", arXiv:2611.26600 (introduction, transcription overview and related-work passages; not every section).
- MuJoCo documentation, "Computation" chapter, https://mujoco.readthedocs.io/en/stable/computation/index.html.
- A. Paulus, A. R. Geist, P. Schumacher, V. Musil, S. Rappenecker, G. Martius, "Differentiable Simulation of Hard Contacts with Soft Gradients for Learning and Control", arXiv:2506.14186 (Sections 1 and 3).
- D. E. Stewart, M. Anitescu, "Optimal control of systems with discontinuous differential equations", Numerische Mathematik 114(4), 2010, doi:10.1007/s00211-009-0262-2 (abstract only, at https://www.osti.gov/biblio/972578).
- Wikipedia, "Leapfrog integration", https://en.wikipedia.org/wiki/Leapfrog_integration (the stability limit $\Delta t < 2/\omega$).

Background, not consulted. These are named only as Suh et al., the tutorial
or Paulus et al. describe them, and nothing here relies on their content:
Stewart and Trinkle (time-stepping complementarity schemes); Anitescu, and
Anitescu and Hart (convex relaxation, constraint stabilisation); Hunt and
Crossley 1975 (nonlinear spring-damper contact); Hu et al. 2020 (DiffTaichi).
