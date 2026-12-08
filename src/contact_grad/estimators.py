"""Gradient estimators for F(theta) = E_w f(theta + w), w ~ N(0, sigma^2 I).

`fn(theta (B,d), grad) -> f (B,), g (B,d) or None, sig (B,)` is one batch of
rollouts; `sig` identifies the contact-mode sequence. Notation follows Suh et
al. 2022 (FoBG, ZoBG, AoBG); formulas are in docs/DERIVATIONS.md section 5.
"""
from __future__ import annotations

from math import erf, sqrt

import numpy as np


def evaluate(fn, theta, grad=True, chunk=4000):
    """Call fn in chunks to bound memory."""
    outs = [fn(theta[i : i + chunk], grad) for i in range(0, len(theta), chunk)]
    f = np.concatenate([o[0] for o in outs])
    g = np.concatenate([o[1] for o in outs]) if grad else None
    return f, g, np.concatenate([o[2] for o in outs])


def draw(fn, theta, sigma, n, rng, grad=True):
    """n noisy rollouts around theta (d,) plus the zero-noise one."""
    theta = np.atleast_1d(np.asarray(theta, float))
    w = sigma * rng.standard_normal((n, len(theta)))
    f, g, sig = evaluate(fn, theta + w, grad)
    f0, _, sig0 = fn(theta[None], False)
    return {"w": w, "f": f, "g": g, "sig": sig, "f0": f0[0], "sig0": sig0[0], "sigma": sigma}


def fo_terms(s):
    return s["g"]


def zo_terms(s):
    """Score-function terms with the zero-noise baseline."""
    return (s["f"] - s["f0"])[:, None] * s["w"] / s["sigma"] ** 2


def zo_anti_terms(fn, theta, sigma, n_pairs, rng):
    """Central differences with common random numbers: 2 rollouts per term."""
    theta = np.atleast_1d(np.asarray(theta, float))
    w = sigma * rng.standard_normal((n_pairs, len(theta)))
    fp, fm = evaluate(fn, theta + w, False)[0], evaluate(fn, theta - w, False)[0]
    return (fp - fm)[:, None] * w / (2 * sigma**2)


def total_var(terms):
    """Empirical variance in the paper's sense: trace of the sample covariance."""
    return terms.var(0, ddof=1).sum() if len(terms) > 1 else np.inf


def alpha_rule(fo, zo, gamma):
    """Interpolation weight on the FoBG (Suh et al. Eq. 4-5), from independent
    FoBG terms `fo` and ZoBG terms `zo`. epsilon is a normal-approximation radius
    for the ZoBG mean (the paper uses a Bernstein bound with a user-set range)."""
    v1, v0 = total_var(fo), total_var(zo)
    a_inf = v0 / (v1 + v0) if v1 + v0 > 0 else 1.0
    if not np.isfinite(gamma):
        return a_inf
    eps = 1.96 * sqrt(v0 / len(zo))
    if eps > gamma:
        return 0.0
    B = np.linalg.norm(fo.mean(0) - zo.mean(0))
    return a_inf if a_inf * B <= gamma - eps else (gamma - eps) / B


def aobg(fo, zo, gamma):
    a = alpha_rule(fo, zo, gamma)
    return a * fo.mean(0) + (1 - a) * zo.mean(0), a


def smoothed_reference_1d(fn, lo, hi, sigma, thetas, n=40001, span=8.0, landscape=None):
    """Deterministic references for scalar theta: F and dF/dtheta at `thetas`
    by trapezoid quadrature of the deterministic landscape on a fine grid,
    dF/dtheta = (1/sigma^2) int f(t) (t - theta) p(t - theta) dt.
    Unbiased under jumps. Also returns the same from every second grid point,
    whose difference is the quadrature error estimate."""
    if landscape is None:
        t = np.linspace(lo - span * sigma, hi + span * sigma, n)
        f = evaluate(fn, t[:, None], False)[0]
    else:  # reuse a landscape computed for a wider kernel
        t, f = landscape

    def quad(tt, ff):
        dt = tt[1] - tt[0]
        z = tt[None, :] - np.asarray(thetas)[:, None]
        p = np.exp(-0.5 * (z / sigma) ** 2) / (sigma * sqrt(2 * np.pi)) * dt
        return (p * ff).sum(1), (p * ff * z).sum(1) / sigma**2

    F, dF = quad(t, f)
    F2, dF2 = quad(t[::2], f[::2])
    return {"F": F, "dF": dF, "dF_err": np.abs(dF - dF2), "t": t, "f": f}


def diagnostics_1d(s):
    """Cheap statistics from one FoBG batch (scalar theta). No extra rollouts
    beyond the zero-noise one."""
    g, z = fo_terms(s)[:, 0], zo_terms(s)[:, 0]
    n = len(g)
    se = g.std(ddof=1) / sqrt(n)
    d = g - z
    sd = d.std(ddof=1) / sqrt(n)
    return {
        "rel_se": se / (abs(g.mean()) + 1e-300),
        "mode_mismatch": float((s["sig"] != s["sig0"]).mean()),
        "paired_z": abs(d.mean()) / (sd + 1e-300),
    }


# ----- scalar toys with closed forms (Suh et al. Examples 3.3 and 3.6) -----

def Phi(x):
    return 0.5 * (1 + np.vectorize(erf)(np.asarray(x) / sqrt(2)))


def ramp(nu):
    """f(t) = clip(t / nu + 1/2, 0, 1); nu = 0 is the Heaviside step."""

    def fn(th, grad=True):
        t = th[:, 0]
        if nu == 0:
            return (t >= 0).astype(float), np.zeros_like(th), (t >= 0).astype(int)
        inside = np.abs(t) < nu / 2
        return np.clip(t / nu + 0.5, 0, 1), (inside / nu)[:, None], np.where(inside, 1, np.where(t > 0, 2, 0))

    return fn


def ramp_closed_form(theta, sigma, nu):
    """dF/dtheta, P(sample in ramp) = beta, and per-sample FoBG variance."""
    if nu == 0:
        return float(np.exp(-0.5 * (theta / sigma) ** 2) / (sigma * sqrt(2 * np.pi))), 0.0, 0.0
    beta = float(Phi((nu / 2 - theta) / sigma) - Phi((-nu / 2 - theta) / sigma))
    return beta / nu, beta, beta * (1 - beta) / nu**2
