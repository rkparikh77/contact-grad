"""Drop a ball onto frictional ground with both contact models and compare the
pathwise gradient of where it ends up with the gradient of the smoothed cost.

Run: python examples/quickstart.py
"""
import numpy as np

from contact_grad import Complementarity, Contact, Penalty, System, estimators as E, rollout

G, h, steps = 9.81, 0.002, 500
sys = System(mass=[1.0, 1.0], h=h, f0=[0.0, -G], contacts=[Contact(n=[0, 1], t=[1, 0], mu=0.5)])


def final_x(model):
    """f(y0) = final x of a ball dropped from height y0 with horizontal speed 0.4 m/s."""

    def fn(y0, grad=True):
        B = len(y0)
        x0 = np.column_stack([np.zeros(B), y0[:, 0], np.full(B, 0.4), np.zeros(B)])
        S0 = np.zeros((B, 4, 1))
        S0[:, 1, 0] = 1.0  # d x0 / d y0
        r = rollout(model, x0, np.zeros((B, steps, 1)), dx0=S0 if grad else None)
        return r["x"][:, 0], (r["S"][:, 0, :] if grad else None), r["sig"]

    return fn


rng = np.random.default_rng(0)
y0, sigma = 0.8, 0.02
print(f"continuous-time answer: d x_T / d y0 = vx / v_n = {0.4 / np.sqrt(2 * G * y0):.4f}\n")
for name, model in (("complementarity", Complementarity(sys)), ("penalty k=1e3", Penalty(sys, 1e3)), ("penalty k=1e5", Penalty(sys, 1e5))):
    fn = final_x(model)
    ref = E.smoothed_reference_1d(fn, y0, y0, sigma, np.array([y0]), n=20001)["dF"][0]
    s = E.draw(fn, [y0], sigma, 2000, rng)
    fo, zo = E.fo_terms(s)[:, 0], E.zo_terms(s)[:, 0]
    print(f"{name:16s} smoothed gradient (quadrature) {ref:+.4f}")
    print(f"{'':16s} first-order : mean {fo.mean():+.4f}  per-sample std {fo.std():8.3f}  samples with zero gradient {100 * (fo == 0).mean():.0f}%")
    print(f"{'':16s} zeroth-order: mean {zo.mean():+.4f}  per-sample std {zo.std():8.3f}")
