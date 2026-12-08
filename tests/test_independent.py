"""Reviewer checks: scalar re-implementations written without the simulator's
code path (plain Python loops with hand-propagated derivatives), compared with
`contact_grad.sim` and with finite differences; and DERIVATIONS eq. (21)."""
import numpy as np
import pytest

from contact_grad import Complementarity, Contact, Penalty, System, estimators as E, rollout

G, H = 9.81, 0.002


def ball_compl(y, vx, mu, n, h=H, m=1.0):
    """Frictional ball, complementarity model, closed form (11). Returns final
    (x, y, vx, vy) and their derivatives with respect to the initial height."""
    x, vy, dx, dy, dvx, dvy = 0.0, 0.0, 0.0, 1.0, 0.0, 0.0
    for _ in range(n):
        sn, dsn = y / h + vy - G * h, dy / h + dvy
        ln, dln = (-m * sn, -m * dsn) if sn < 0 else (0.0, 0.0)
        if abs(m * vx) <= mu * ln:  # stick
            lt, dlt = -m * vx, -m * dvx
        else:  # slide
            lt, dlt = -np.sign(vx) * mu * ln, -np.sign(vx) * mu * dln
        vy, dvy = vy - G * h + ln / m, dvy + dln / m
        vx, dvx = vx + lt / m, dvx + dlt / m
        x, dx, y, dy = x + h * vx, dx + h * dvx, y + h * vy, dy + h * dvy
    return np.array([x, y, vx, vy]), np.array([dx, dy, dvx, dvy])


def ball_penalty(y, k, n, h=H, m=1.0):
    """Vertical ball, undamped penalty contact. Returns (y, vy) and d/dy0."""
    vy, dy, dvy = 0.0, 1.0, 0.0
    for _ in range(n):
        f, df = (-k * y, -k * dy) if y < 0 else (0.0, 0.0)
        vy, dvy = vy + h * (f / m - G), dvy + h * df / m
        y, dy = y + h * vy, dy + h * dvy
    return np.array([y, vy]), np.array([dy, dvy])


def sim_ball(model, y0, vx, n):
    S0 = np.zeros((1, 4, 1))
    S0[0, 1, 0] = 1
    r = rollout(model, np.array([[0.0, y0, vx, 0.0]]), np.zeros((1, n, 1)), dx0=S0)
    return r["x"][0], r["S"][0, :, 0]


def system(mu):
    return System(mass=[1.0, 1.0], h=H, f0=[0.0, -G], contacts=[Contact(n=[0, 1], t=[1, 0], mu=mu)])


@pytest.mark.parametrize("y0,vx", [(0.8, 3.0), (0.8, 0.4), (0.8003, 0.4), (0.5, 0.0), (0.37, 1.0)])  # slides, sticks, no tangential motion
def test_complementarity_ball_matches_an_independent_scalar_implementation(y0, vx):
    x, d = ball_compl(y0, vx, 0.5, 600)
    xs, ds = sim_ball(Complementarity(system(0.5)), y0, vx, 600)
    np.testing.assert_allclose(xs, x, atol=1e-10)
    np.testing.assert_allclose(ds, d, atol=1e-8)
    eps = 1e-7  # the map is piecewise affine, so a secant inside one mode sequence is exact
    fd = (ball_compl(y0 + eps, vx, 0.5, 600)[0] - ball_compl(y0 - eps, vx, 0.5, 600)[0]) / (2 * eps)
    np.testing.assert_allclose(d, fd, atol=1e-5)


@pytest.mark.parametrize("k", [1e3, 1e4, 1e5])
def test_penalty_bounce_matches_an_independent_scalar_implementation(k):
    x, d = ball_penalty(0.5, k, 300)
    xs, ds = sim_ball(Penalty(system(0.0), k, c=0.0), 0.5, 0.0, 300)
    np.testing.assert_allclose(xs[[1, 3]], x, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(ds[[1, 3]], d, rtol=1e-8, atol=1e-8)
    eps = 1e-7
    fd = (ball_penalty(0.5 + eps, k, 300)[0] - ball_penalty(0.5 - eps, k, 300)[0]) / (2 * eps)
    np.testing.assert_allclose(d, fd, rtol=1e-4, atol=1e-5)


def test_fobg_bias_across_jumps_is_minus_jump_times_density():
    """DERIVATIONS eq. (21): E[FoBG] - F' = -sum_j J_j p_sigma(theta_j - theta),
    for a function with a smooth part and two jumps of opposite sign."""
    jumps, sigma, theta = [(0.2, 1.5), (0.5, -0.7)], 0.15, 0.3

    def fn(th, grad=True):
        t = th[:, 0]
        return np.sin(3 * t) + sum(J * (t > tj) for tj, J in jumps), (3 * np.cos(3 * t))[:, None], np.zeros(len(t), int)

    ref = E.smoothed_reference_1d(fn, theta, theta, sigma, np.array([theta]), n=200001)
    g = E.draw(fn, [theta], sigma, 400000, np.random.default_rng(0))["g"][:, 0]
    predicted = -sum(J * np.exp(-0.5 * ((tj - theta) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)) for tj, J in jumps)
    assert ref["dF_err"][0] < 1e-3
    assert abs(predicted) > 1.0  # the two jumps do not cancel here
    assert g.mean() - ref["dF"][0] == pytest.approx(predicted, abs=4 * g.std() / np.sqrt(len(g)) + 1e-3)
