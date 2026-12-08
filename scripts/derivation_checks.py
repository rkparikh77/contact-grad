"""Prints the measured numbers quoted in docs/DERIVATIONS.md sections 2.4 and 4.4
(the same quantities the unit tests assert on).

Run: python scripts/derivation_checks.py   (about a minute)
"""
import numpy as np

import common  # noqa: F401  (puts src on the path)
import contact_grad.tasks as T
from contact_grad import Contact, Penalty, System, rollout

G = T.G


def push_gap(k, c, vs, gap0):
    """Final object position, penalty minus complementarity, with h * sqrt(k) = 0.2."""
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


def bounce(k, h, T_end=0.45, y0=0.5, n=400):
    """Pathwise d y(T) / d y0 through one elastic penalty bounce over touchdown phases."""
    sys = System(mass=[1.0, 1.0], h=h, f0=[0.0, -G], contacts=[Contact(n=[0, 1], t=[1, 0])])
    vb = np.sqrt(2 * G * y0)
    ys = y0 + np.linspace(-5, 5, n) * vb * h
    x0 = np.zeros((n, 4)); x0[:, 1] = ys
    S0 = np.zeros((n, 4, 1)); S0[:, 1, 0] = 1
    r = rollout(Penalty(sys, k, c=0.0), x0, np.zeros((n, int(round(T_end / h)), 1)), dx0=S0)
    return r["S"][:, 1, 0], np.polyfit(ys, r["x"][:, 1], 1)[0], T_end - vb / G, vb


print("2.4 stiff limit of pushing: object position, penalty minus complementarity (mm)")
for label, c, vs, gap0 in (("impact, c=0.5, vs=0.05", 0.5, 0.05, 0.2), ("impact, c=5, vs=0.005", 5.0, 0.005, 0.2),
                           ("no impact, c=0.5, vs=0.05", 0.5, 0.05, 0.0), ("no impact, c=0.5, vs=0.005", 0.5, 0.005, 0.0)):
    print(f"  {label:28s}", "  ".join(f"k={k:.0e}: {1000 * push_gap(k, c, vs, gap0):6.2f}" for k in (1e3, 1e4, 1e5, 1e6)))

print("\n4.4 pathwise derivative of bounce height through one elastic penalty impact")
print("  continuous-time value 2 g tau / v_b - 1 =", round(2 * G * (0.45 - np.sqrt(2 * 0.5 / G)) / np.sqrt(2 * G * 0.5) - 1, 3))
for k, h in ((1e4, 2.5e-5), (1e4, 1e-4), (1e4, 4e-4), (1e5, 1e-4), (1e3, 2e-3), (1e4, 2e-3), (1e5, 2e-3)):
    S, slope, tau, _ = bounce(k, h)
    print(f"  k={k:.0e} h={h:.1e}  hk/m={h * k:6.2f}  h*omega={h * np.sqrt(k):.3f}  secant slope {slope:+.3f}  pathwise min {S.min():+8.3f} max {S.max():+7.3f}"
          f"  max |error| {np.abs(S - slope).max():7.3f}  bound (hk/m) tau {h * k * tau:7.3f}")
