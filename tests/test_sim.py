"""Simulator checks with known answers. Each formula is derived in docs/DERIVATIONS.md."""
import numpy as np
import pytest

from contact_grad import Complementarity, Contact, Penalty, System, rollout
from contact_grad.tasks import G, make_hop, make_push, make_throw

H = 0.002


def ball(mu=0.5, h=H, g=G):
    return System(mass=[1.0, 1.0], h=h, f0=[0.0, -g], contacts=[Contact(n=[0, 1], t=[1, 0], mu=mu)])


def run(model, x0, steps, u=None, **kw):
    x0 = np.atleast_2d(np.asarray(x0, float))
    U = np.zeros((len(x0), steps, model.sys.nu)) if u is None else u
    return rollout(model, x0, U, **kw)


# ---------- free flight, energy, momentum ----------

@pytest.mark.parametrize("make", [lambda s: Complementarity(s), lambda s: Penalty(s, 1e4)])
def test_free_flight_matches_semi_implicit_euler(make):
    n = 100
    x = run(make(ball()), [0.0, 5.0, 1.0, 2.0], n)["x"][0]
    t = n * H
    # v_n = v0 - g n h ; y_n = y0 + h sum_{j=1..n} v_j = y0 + v0 t - g h^2 n (n+1) / 2
    assert x[3] == pytest.approx(2.0 - G * t)
    assert x[1] == pytest.approx(5.0 + 2.0 * t - G * H * H * n * (n + 1) / 2)
    assert x[0] == pytest.approx(1.0 * t) and x[2] == pytest.approx(1.0)


def test_complementarity_energy_never_increases():
    m = Complementarity(ball())
    r = run(m, [0.0, 1.0, 2.0, 0.0], 600, traj=True)
    E = m.sys.energy(r["xs"][0])
    assert (np.diff(E) <= 1e-12).all()
    assert E[-1] == pytest.approx(0.0, abs=1e-9)  # at rest on the ground


def test_penalty_elastic_bounce_conserves_energy_to_first_order():
    # no damping, no friction: energy error is O(h * omega); halving h roughly halves it
    errs = []
    for h in (4e-4, 2e-4):
        m = Penalty(ball(mu=0.0, h=h), k=1e4, c=0.0)
        x0 = np.array([[0.0, 0.5, 0.0, 0.0]])
        x1 = run(m, x0, int(0.55 / h))["x"]  # one bounce, back in the air
        assert x1[0, 1] > 0 and x1[0, 3] > 0
        errs.append(abs(m.sys.energy(x1)[0] - m.sys.energy(x0)[0]) / m.sys.energy(x0)[0])
    assert errs[0] < 0.02 and errs[1] < 0.7 * errs[0]


def two_body(h=H):
    # two masses on a frictionless line, collision contact only: coordinates (x1, x2)
    return System(mass=[1.0, 3.0], h=h, contacts=[Contact(n=[-1, 1], t=[0, 0], d=0.2)])


def test_collision_conserves_momentum_both_models():
    x0 = [0.0, 0.5, 2.0, 0.0]
    for m in (Complementarity(two_body()), Penalty(two_body(), 1e4, c=0.5)):
        x = run(m, x0, 400)["x"][0]
        assert 1.0 * x[2] + 3.0 * x[3] == pytest.approx(2.0, abs=1e-9)
    # inelastic: common velocity m1 v / (m1 + m2)
    x = run(Complementarity(two_body()), x0, 400)["x"][0]
    assert x[2] == pytest.approx(0.5) and x[3] == pytest.approx(0.5)


# ---------- friction ----------

def test_sliding_stops_after_v2_over_2mug():
    v0, mu = 2.0, 0.5
    x = run(Complementarity(ball(mu)), [0.0, 0.0, v0, 0.0], 500)["x"][0]
    assert x[2] == pytest.approx(0.0, abs=1e-12)
    assert x[0] == pytest.approx(v0**2 / (2 * mu * G), rel=5e-3)
    xp = run(Penalty(ball(mu), 1e5), [0.0, -G / 1e5, v0, 0.0], 800)["x"][0]
    assert xp[0] == pytest.approx(v0**2 / (2 * mu * G), rel=3e-2)


def test_static_friction_holds_below_mu_m_g():
    s = System(mass=[1.0, 1.0], h=H, f0=[0.0, -G], Bu=[[1.0], [0.0]], contacts=[Contact(n=[0, 1], t=[1, 0], mu=0.5)])
    U = np.full((1, 300, 1), 0.9 * 0.5 * G)
    x = run(Complementarity(s), [0.0, 0.0, 0.0, 0.0], 300, U)["x"][0]
    assert x[0] == 0.0 and x[2] == 0.0
    U = np.full((1, 300, 1), 1.5 * 0.5 * G)
    x = run(Complementarity(s), [0.0, 0.0, 0.0, 0.0], 300, U)["x"][0]
    assert x[2] == pytest.approx(0.5 * 0.5 * G * 0.6)  # a = (F - mu m g) / m


# ---------- penalty restitution and the stiff limit ----------

def hc_restitution(a):
    """Root e of  a - ln(1 + a) = -e a - ln(1 - e a),  a = c * v_in (DERIVATIONS 2.3)."""
    lo, hi = 0.0, min(1.0, 1.0 / a) * (1 - 1e-12)
    lhs = a - np.log1p(a)
    for _ in range(200):
        e = 0.5 * (lo + hi)
        lo, hi = (e, hi) if -e * a - np.log1p(-e * a) < lhs else (lo, e)
    return e


@pytest.mark.parametrize("c,v", [(0.0, 2.0), (0.2, 2.0), (0.5, 3.0), (2.0, 1.0)])
def test_penalty_restitution_matches_derived_formula(c, v):
    h = 2e-5
    m = Penalty(ball(mu=0.0, h=h, g=0.0), k=1e4, c=c)
    x = run(m, [0.0, 0.01, 0.0, -v], int(0.3 / h))["x"][0]
    assert x[1] > 0
    assert x[3] / v == pytest.approx(1.0 if c == 0 else hc_restitution(c * v), rel=5e-3)


def test_stiff_limit_persistent_contact_converges_to_complementarity():
    # resting penetration m g / k
    for k in (1e3, 1e5):
        x = run(Penalty(ball(), k, c=2.0), [0.0, 0.0, 0.0, 0.0], 3000)["x"][0]
        assert -x[1] == pytest.approx(G / k, rel=1e-3)


def push_gap(k, c, vs, gap0):
    """Final object position, penalty minus complementarity, with h * sqrt(k) = 0.2."""
    import contact_grad.tasks as T

    theta, old = np.array([[8.0, -2.0]]), T.H_STEP
    try:
        T.H_STEP = 0.2 / np.sqrt(k)
        n = int(round(1.0 / T.H_STEP))
        ref = T.make_push(None, H=n, gap0=gap0)(theta, grad=False)[2]["x"][0, 2]
        task = T.make_push(k, H=n, gap0=gap0)
        task.model.c, task.model.vs = c, vs
        return task(theta, grad=False)[2]["x"][0, 2] - ref
    finally:
        T.H_STEP = old


def test_stiff_limit_of_pushing_needs_damping_and_slip_tolerance_too():
    """The penalty model tends to the inelastic complementarity model only when
    k -> inf together with c -> inf (restitution -> 0) and vs -> 0 (true stiction).
    With c or vs held fixed the gap plateaus at a non-zero value (DERIVATIONS 2.4)."""
    ks = (1e3, 1e4, 1e5, 1e6)
    # with an impact, strong damping, small slip tolerance: converges
    e = [abs(push_gap(k, 5.0, 0.005, 0.2)) for k in ks]
    assert e[0] > e[1] > e[2] > e[3] and e[3] < 1e-3
    # no impact (pusher starts touching): only the slip tolerance matters
    e = [abs(push_gap(k, 0.5, 0.005, 0.0)) for k in ks]
    assert e[0] > e[1] > e[2] > e[3] and e[3] < 4e-3
    # plateaus: weak damping with an impact, or a wide slip band without one
    for c, vs, gap0 in ((0.5, 0.005, 0.2), (0.5, 0.05, 0.0)):
        e5, e6 = abs(push_gap(1e5, c, vs, gap0)), abs(push_gap(1e6, c, vs, gap0))
        assert e6 > 0.008 and abs(e5 - e6) < 0.1 * e6


# ---------- analytic Jacobians against finite differences ----------

def fd_check(model, x, u, rng, eps=1e-6):
    """Compare A, B and parameter derivatives with central differences, on samples
    whose contact mode is unchanged by every perturbation. Returns number checked."""
    x1, A, B, mode, P = model.step(x, u, jac=True, params=True)
    nx, nu = x.shape[1], u.shape[1]
    keep = np.ones(len(x), bool)
    Afd, Bfd = np.zeros_like(A), np.zeros((len(x), nx, nu))
    for j in range(nx + nu):
        dx, du = np.zeros(nx), np.zeros(nu)
        (dx if j < nx else du)[j if j < nx else j - nx] = eps
        p, _, _, mp = model.step(x + dx, u + du)
        m, _, _, mm = model.step(x - dx, u - du)
        keep &= (mp == mode) & (mm == mode)
        (Afd[:, :, j] if j < nx else Bfd[:, :, j - nx])[:] = (p - m) / (2 * eps)
    Bfull = np.broadcast_to(B, Bfd.shape)
    assert keep.sum() > 0.5 * len(x)
    np.testing.assert_allclose(A[keep], Afd[keep], atol=2e-5 * (1 + np.abs(Afd[keep]).max()))
    np.testing.assert_allclose(Bfull[keep], Bfd[keep], atol=1e-6)
    return keep, P, x1


def random_states(task, rng, n=4000):
    """States drawn around real trajectories so that every contact mode shows up."""
    th = rng.uniform(task.lo, task.hi, (40, 2))
    xs = task(th, grad=False, traj=True)[2]["xs"].reshape(-1, task.model.sys.nq * 2)
    x = xs[rng.integers(len(xs), size=n)] + 1e-3 * rng.standard_normal((n, xs.shape[1]))
    return x, rng.uniform(-5, 5, (n, task.model.sys.nu))


@pytest.mark.parametrize("make", [make_throw, make_push, make_hop])
@pytest.mark.parametrize("k", [None, 1e3])
def test_step_jacobians_match_finite_differences(make, k):
    rng = np.random.default_rng(0)
    task = make(k)
    x, u = random_states(task, rng)
    keep, P, _ = fd_check(task.model, x, u, rng)
    modes = np.unique(task.model.step(x, u)[3][keep])
    assert len(modes) >= (2 if make is make_hop else 3)  # several contact modes were exercised


@pytest.mark.parametrize("make", [make_throw, make_push])
def test_parameter_derivatives_match_finite_differences(make):
    rng = np.random.default_rng(1)
    eps = 1e-6
    for k in (None, 1e3):
        task = make(k)
        model, s = task.model, task.model.sys
        x, u = random_states(task, rng, 2000)
        _, _, _, mode, P = model.step(x, u, params=True)

        def moved(attr, i, sign):
            old = getattr(model, attr) if i is None else s.mu[i]
            if i is None:
                setattr(model, attr, old + sign * eps)
                m2 = model
            else:
                s.mu[i] = old + sign * eps
                m2 = Complementarity(s) if k is None else model
            out = m2.step(x, u)
            if i is None:
                setattr(model, attr, old)
            else:
                s.mu[i] = old
            return out[0], out[3]

        cases = [("mu", i) for i in range(s.nc) if s.mu[i] > 0] + ([] if k is None else [("k", None), ("c", None)])
        for name, i in cases:
            (p, mp), (m, mm) = moved(name, i, +1), moved(name, i, -1)
            keep = (mp == mode) & (mm == mode)
            an = P[name][:, :, i] if i is not None else P[name]
            np.testing.assert_allclose(an[keep], ((p - m) / (2 * eps))[keep], atol=1e-5)
            assert np.abs(an[keep]).max() > 0  # the derivative is exercised, not trivially zero


def test_rollout_gradient_matches_finite_differences():
    rng = np.random.default_rng(2)
    eps = 1e-6
    for make in (make_throw, make_push, make_hop):
        for k in (None, 1e3):
            task = make(k, H=300)
            th = rng.uniform(task.lo, task.hi, (60, 2))
            f, g, r = task(th)
            ok = np.ones(len(th), bool)
            gfd = np.zeros_like(g)
            for j in range(2):
                d = np.zeros(2)
                d[j] = eps
                fp, _, rp = task(th + d, grad=False)
                fm, _, rm = task(th - d, grad=False)
                ok &= (rp["sig"] == r["sig"]) & (rm["sig"] == r["sig"])
                gfd[:, j] = (fp - fm) / (2 * eps)
            assert ok.sum() >= 20
            np.testing.assert_allclose(g[ok], gfd[ok], rtol=2e-4, atol=2e-5 * (1 + np.abs(gfd[ok]).max()))


# ---------- mode switches ----------

def test_complementarity_one_step_jacobian_jump_at_touchdown():
    """Ball above ground, falling. Open: dv+/dy = 0, dv+/dv = 1. Closed:
    dv+/dy = -1/h, dv+/dv = 0. The map itself is continuous at the switch."""
    m = Complementarity(ball(mu=0.0))
    v = -1.0
    y_switch = -H * (v - G * H)  # gap/h + v_free = 0
    u = np.zeros((1, 1))
    for y, dvdy, dvdv in ((y_switch + 1e-9, 0.0, 1.0), (y_switch - 1e-9, -1 / H, 0.0)):
        x1, A, _, _ = m.step(np.array([[0.0, y, 0.0, v]]), u, jac=True)
        assert A[0, 3, 1] == pytest.approx(dvdy) and A[0, 3, 3] == pytest.approx(dvdv)
    a = m.step(np.array([[0.0, y_switch + 1e-9, 0.0, v]]), u)[0]
    b = m.step(np.array([[0.0, y_switch - 1e-9, 0.0, v]]), u)[0]
    np.testing.assert_allclose(a, b, atol=1e-5)  # continuous, with slope 1/h on one side


def test_penalty_one_step_jacobian_jump_at_touchdown():
    """Across zero penetration dv+/dy jumps from 0 to -h k (1 + c d_dot) / m,
    and the state itself is continuous."""
    k, c, v = 1e4, 0.5, -1.0
    m = Penalty(ball(mu=0.0), k, c)
    u = np.zeros((1, 1))
    A_out = m.step(np.array([[0.0, 1e-9, 0.0, v]]), u, jac=True)[1]
    A_in = m.step(np.array([[0.0, -1e-9, 0.0, v]]), u, jac=True)[1]
    assert A_out[0, 3, 1] == 0.0
    assert A_in[0, 3, 1] == pytest.approx(-H * k * (1 + c * 1.0))
    a = m.step(np.array([[0.0, 1e-9, 0.0, v]]), u)[0]
    b = m.step(np.array([[0.0, -1e-9, 0.0, v]]), u)[0]
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_tie_between_modes_gives_the_same_state():
    m = Complementarity(ball(mu=0.5))
    x = np.array([[0.0, 0.0, 1.0, G * H]])  # v_free normal = 0 exactly: open and closed both valid
    outs = [x @ m.G[j].T + m.c0[j] for j in range(len(m.modes)) if m.modes[j][0] in (0, 2)]
    np.testing.assert_allclose(outs[0], outs[1], atol=1e-12)


def test_every_sample_has_a_valid_mode():
    rng = np.random.default_rng(3)
    for make in (make_throw, make_push, make_hop):
        task = make(None)
        x, u = random_states(task, rng, 20000)
        task.model.solve_mode(x, u)  # raises if any sample has none


# ---------- trajectory-level gradients against continuous-time theory ----------

def test_inelastic_impact_gradient_matches_saltation():
    """Ball dropped from y0 with horizontal speed vx onto frictional ground,
    inelastic. Continuous time: x_T = vx t_i + (vx - mu v_n)^2 / (2 mu g) with
    t_i = sqrt(2 y0 / g), v_n = g t_i, so dx_T/dy0 = mu and
    dx_T/dvx = t_i + (vx - mu v_n) / (mu g)   (DERIVATIONS 4.2)."""
    mu, y0, vx = 0.5, 0.8, 4.0
    errs = []
    for h in (2e-3, 5e-4):
        m = Complementarity(ball(mu, h=h))
        S0 = np.zeros((1, 4, 2))
        S0[0, 1, 0] = S0[0, 2, 1] = 1  # d/dy0, d/dvx
        r = run(m, [0.0, y0, vx, 0.0], int(1.5 / h), dx0=S0)
        ti = np.sqrt(2 * y0 / G)
        vn = G * ti
        assert r["x"][0, 2] == 0.0  # came to rest
        assert r["x"][0, 0] == pytest.approx(vx * ti + (vx - mu * vn) ** 2 / (2 * mu * G), rel=1e-2)
        errs.append([abs(r["S"][0, 0, 0] - mu), abs(r["S"][0, 0, 1] - (ti + (vx - mu * vn) / (mu * G)))])
    errs = np.array(errs)
    assert (errs[1] < 2e-2).all()


def bounce_sensitivity(k, h, T=0.45, y0=0.5, n=400):
    """d y(T) / d y0 through one elastic penalty bounce, for n drop heights that
    sweep the sub-step phase of touchdown; also the secant slope over the sweep."""
    m = Penalty(ball(mu=0.0, h=h), k=k, c=0.0)
    vb = np.sqrt(2 * G * y0)
    ys = y0 + np.linspace(-5, 5, n) * vb * h  # ten steps' worth of touchdown phase
    x0 = np.zeros((n, 4))
    x0[:, 1] = ys
    S0 = np.zeros((n, 4, 1))
    S0[:, 1, 0] = 1
    r = rollout(m, x0, np.zeros((n, int(round(T / h)), 1)), dx0=S0)
    assert (r["x"][:, 3] > 0).all()  # all on the way up after exactly one bounce
    return r["S"][:, 1, 0], np.polyfit(ys, r["x"][:, 1], 1)[0], T - vb / G, vb


def test_stiff_elastic_bounce_secant_slope_tends_to_saltation():
    """Continuous time, instantaneous elastic bounce: dy(T)/dy0 = 2 g tau / v_b - 1
    (the sensitivity flips sign across the impact, DERIVATIONS 4.3). The penalty
    model's slope tends to it with an error that shrinks like 1 / sqrt(k)."""
    err = []
    for k in (1e4, 1e5, 1e6):
        _, slope, tau, vb = bounce_sensitivity(k, h=0.02 / np.sqrt(k))
        err.append(abs(slope - (2 * G * tau / vb - 1)))
    assert err[2] < 0.03
    assert 2.0 < err[0] / err[1] < 5.0 and 2.0 < err[1] / err[2] < 5.0  # sqrt(10) = 3.2


@pytest.mark.parametrize("k,h", [(1e4, 2.5e-5), (1e4, 1e-4), (1e4, 4e-4), (1e5, 1e-4), (1e3, 2e-3), (1e4, 2e-3), (1e5, 2e-3)])
def test_pathwise_derivative_through_penalty_bounce_has_phase_error_h_k_over_m(k, h):
    """The exact derivative of the discrete map is right on average over the
    touchdown phase (the map is continuous) but pointwise it is off by up to about
    (h k / m) * tau, far more than the trajectory error (DERIVATIONS 4.4)."""
    S, slope, tau, _ = bounce_sensitivity(k, h)
    bound = h * k * tau
    dev = np.abs(S - slope).max()
    assert dev <= 1.2 * bound  # the derived bound holds
    assert dev >= 0.25 * bound  # and is not loose: the spikes are really that large
    assert abs(S.mean() - slope) <= 0.15 * bound + 0.01  # no systematic error across phase


def test_pathwise_derivative_is_accurate_only_when_h_k_over_m_is_small():
    S, slope, _, _ = bounce_sensitivity(1e4, 2.5e-5)  # h k / m = 0.25
    assert np.abs(S - slope).max() < 0.02
    S, slope, _, _ = bounce_sensitivity(1e5, 2e-3)  # h k / m = 200, still stable (h omega = 0.63)
    assert np.abs(S - slope).max() > 10


def test_contact_rotation_residual_is_bounded_by_h_omega_squared():
    """In contact the discrete flow is M^n with M = [[1 - h^2 w^2, h], [-h w^2, 1]].
    A half turn takes pi / phi steps; with the integer number of steps the
    leftover entry d v_out / d delta_in is at most about h w^2 (DERIVATIONS 4.4)."""
    for h, w in ((1e-4, 100.0), (2e-3, 100.0), (2e-3, 316.0)):
        M = np.array([[1 - h * h * w * w, h], [-h * w * w, 1.0]])
        phi = np.arccos(1 - h * h * w * w / 2)
        for n in (int(np.floor(np.pi / phi)), int(np.ceil(np.pi / phi))):
            assert abs(np.linalg.matrix_power(M, n)[1, 0]) <= 1.05 * h * w * w


def test_unstable_stiffness_is_rejected():
    with pytest.raises(ValueError):
        Penalty(ball(mu=0.0), k=1e9)  # h * omega = 63 > 2
    with pytest.raises(FloatingPointError):
        m = Penalty(two_body(), 1e3)
        rollout(m, np.array([[0.0, 0.5, np.inf, 0.0]]), np.zeros((1, 3, 1)))


def test_sticking_impact_gradient_is_zero_or_mu_and_right_only_on_average():
    """Complementarity model, ball lands with small horizontal speed and sticks.
    Continuous time: x_T = vx t_i, so dx_T/dy0 = vx / v_n. The discrete map gives
    mu on the fraction beta = vx / (mu v_n) of touchdown phases (those that slide
    for one step) and exactly 0 on the rest; the average is right
    (DERIVATIONS 4.5). This is empirical bias in the sense of Suh et al. Def. 3.4."""
    mu, y0, vx, n = 0.5, 0.8, 0.4, 2000
    m = Complementarity(ball(mu))
    vn = np.sqrt(2 * G * y0)
    x0 = np.zeros((n, 4))
    x0[:, 1] = y0 + np.linspace(-10, 10, n) * vn * H  # twenty steps' worth of phase
    x0[:, 2] = vx
    S0 = np.zeros((n, 4, 1))
    S0[:, 1, 0] = 1
    S = run(m, x0, 400, dx0=S0)["S"][:, 0, 0]
    beta = vx / (mu * vn)
    nonzero = np.abs(S) > 1e-12
    np.testing.assert_allclose(S[nonzero], mu, atol=1e-9)
    assert nonzero.mean() == pytest.approx(beta, rel=0.05)
    assert S.mean() == pytest.approx(vx / vn, rel=0.05)


def test_impact_onto_a_frictional_body_hides_the_contact_time_in_rare_samples():
    """Complementarity model: a pusher at speed v_p hits a resting object that
    has ground friction; no other forces. In continuous time the object's travel
    v_p^2 / (4 mu g) does not depend on the initial gap. In the discrete model
    (DERIVATIONS 4.6) d(travel)/d(gap) is -m_p / (m_p + m_o) = -1/2 except on a
    fraction beta = mu m_o g h / (m_p v_p) of touchdown phases, where the object
    sticks during the impact step and the derivative is +(1 - beta) / (2 beta)."""
    from contact_grad.sim import STICK

    task = make_push(None)
    m, vp, n, steps = task.model, 1.5, 8000, 250
    beta = 0.5 * G * H / vp
    gap = 0.2 + np.linspace(0, 2, n, endpoint=False) * vp * H  # two steps' worth of phase
    x0 = np.zeros((n, 8))
    x0[:, 1] = x0[:, 3] = 0.1
    x0[:, 2], x0[:, 4] = 0.2 + gap, vp
    S0 = np.zeros((n, 8, 1))
    S0[:, 2, 0] = 1
    r = rollout(m, x0, np.zeros((n, steps, 1)), dx0=S0, traj=True)
    assert np.abs(r["x"][:, 4:]).max() < 1e-9  # everything has stopped (the frictionless pusher up to round-off)
    travel, S = r["x"][:, 2] - x0[:, 2], r["S"][:, 2, 0] - 1
    assert travel.mean() == pytest.approx(vp**2 / (4 * 0.5 * G), rel=0.02)  # O(h): 1.3% low at h = 0.002
    modes = m.modes[r["modes"]]  # (n, steps, contact)
    first = np.argmax(modes[:, :, 2] != 0, axis=1)  # the impact step
    stick = modes[np.arange(n), first, 1] == STICK
    assert stick.mean() == pytest.approx(beta, rel=0.1)
    np.testing.assert_allclose(S[~stick], -0.5, atol=1e-9)
    np.testing.assert_allclose(S[stick], (1 - beta) / (2 * beta), rtol=0.02)
    assert abs(S.mean()) < 0.03  # right on average: the continuous-time answer is 0
    assert S.var() == pytest.approx(0.25 * (1 - beta) / beta, rel=0.1)  # grows like 1 / h
