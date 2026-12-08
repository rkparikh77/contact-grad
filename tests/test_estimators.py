import numpy as np
import pytest

from contact_grad import estimators as E
from contact_grad.tasks import make_throw


def quad_fn(th, grad=True):  # f = a . theta + theta' Q theta : smooth, known gradient
    a, Q = np.array([1.0, -2.0]), np.array([[2.0, 0.5], [0.5, 1.0]])
    return th @ a + np.einsum("bi,ij,bj->b", th, Q, th), a + 2 * th @ Q, np.zeros(len(th), int)


def test_all_estimators_agree_on_a_smooth_function():
    rng = np.random.default_rng(0)
    th, sigma = np.array([0.3, -0.7]), 0.2
    true = quad_fn(th[None])[1][0]  # smoothing a quadratic leaves its gradient unchanged
    s = E.draw(quad_fn, th, sigma, 40000, rng)
    fo, zo = E.fo_terms(s), E.zo_terms(s)
    anti = E.zo_anti_terms(quad_fn, th, sigma, 20000, rng)
    for terms in (fo, zo, anti):
        se = terms.std(0, ddof=1) / np.sqrt(len(terms))
        assert (np.abs(terms.mean(0) - true) < 4 * se + 1e-12).all()
    assert E.total_var(fo) < E.total_var(anti) < E.total_var(zo)
    g, a = E.aobg(fo[:20000], zo[20000:], gamma=np.inf)
    assert a == pytest.approx(E.total_var(zo[20000:]) / (E.total_var(zo[20000:]) + E.total_var(fo[:20000])))
    assert np.abs(g - true).max() < 0.02


def test_heaviside_fobg_is_zero_and_zobg_matches_the_gaussian_density():
    rng = np.random.default_rng(1)
    theta, sigma = 0.1, 0.3
    true, _, _ = E.ramp_closed_form(theta, sigma, 0)
    s = E.draw(E.ramp(0), [theta], sigma, 200000, rng)
    assert (E.fo_terms(s) == 0).all()
    zo = E.zo_terms(s)[:, 0]
    assert abs(zo.mean() - true) < 4 * zo.std() / np.sqrt(len(zo))
    assert true == pytest.approx(1.2579, abs=1e-4)  # N(0.1; 0, 0.3^2)


@pytest.mark.parametrize("nu", [0.5, 0.05, 0.005])
def test_ramp_fobg_mean_and_variance_match_closed_form(nu):
    rng = np.random.default_rng(2)
    theta, sigma = 0.1, 0.3
    true, beta, var = E.ramp_closed_form(theta, sigma, nu)
    g = E.fo_terms(E.draw(E.ramp(nu), [theta], sigma, 400000, rng))[:, 0]
    assert g.mean() == pytest.approx(true, rel=0.05)
    assert g.var() == pytest.approx(var, rel=0.05)
    assert (g > 0).mean() == pytest.approx(beta, rel=0.05)


def test_ramp_variance_grows_like_one_over_nu():
    v = [E.ramp_closed_form(0.1, 0.3, nu)[2] * nu for nu in (1e-2, 1e-3, 1e-4)]
    assert max(v) / min(v) < 1.02  # variance * nu is constant as nu -> 0


def test_alpha_rule_cases():
    rng = np.random.default_rng(3)
    zo = 1.0 + rng.standard_normal((400, 1))
    fo_good = 1.0 + 0.01 * rng.standard_normal((400, 1))
    fo_biased = np.zeros((400, 1))  # zero variance, wrong mean: the Heaviside case
    assert E.alpha_rule(fo_good, zo, np.inf) > 0.99
    assert E.alpha_rule(fo_biased, zo, np.inf) == 1.0  # minimum variance alone trusts the biased one
    a = E.alpha_rule(fo_biased, zo, 0.3)
    eps = 1.96 * np.sqrt(E.total_var(zo) / 400)
    assert a == pytest.approx((0.3 - eps) / abs(zo.mean()))  # the accuracy constraint binds
    assert E.alpha_rule(fo_good, zo, 0.5 * eps) == 0.0  # not enough samples for the tolerance


def test_reference_quadrature_matches_closed_form_across_a_jump():
    fn = E.ramp(0)
    thetas = np.array([-0.3, 0.0, 0.1, 0.5])
    ref = E.smoothed_reference_1d(fn, -1, 1, 0.3, thetas)
    true = [E.ramp_closed_form(t, 0.3, 0)[0] for t in thetas]
    np.testing.assert_allclose(ref["dF"], true, atol=2e-3)
    assert (ref["dF_err"] < 5e-3).all()


def test_reference_agrees_with_antithetic_zobg_on_a_contact_task():
    rng = np.random.default_rng(4)
    task = make_throw(None, H=600)
    fn = task.unit_slice(1, 0.5)  # launch vy varies, vx = 3
    u, su = (4.2 - 1) / 7, 0.3 / 7
    ref = E.smoothed_reference_1d(fn, u - 0.05, u + 0.05, su, np.array([u]), n=8001)
    anti = E.zo_anti_terms(fn, [u], su, 20000, rng)[:, 0]
    assert abs(anti.mean() - ref["dF"][0]) < 4 * anti.std() / np.sqrt(len(anti))
    assert ref["dF_err"][0] < 0.02 * abs(ref["dF"][0])


def test_diagnostics_flag_the_heaviside():
    rng = np.random.default_rng(5)
    d = E.diagnostics_1d(E.draw(E.ramp(0), [0.1], 0.3, 200, rng))
    assert d["paired_z"] > 5 and 0.2 < d["mode_mismatch"] < 0.6
    smooth = lambda th, grad=True: (th[:, 0] ** 2, 2 * th, np.zeros(len(th), int))
    d = E.diagnostics_1d(E.draw(smooth, [1.0], 0.3, 200, rng))
    assert d["paired_z"] < 4 and d["mode_mismatch"] == 0
