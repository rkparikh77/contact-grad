"""Shared experiment settings. Everything is in unit-box coordinates."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from contact_grad.tasks import MAKERS  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "docs", "figures")

# scalar slice per task: (axis that varies, unit value of the other coordinate)
SLICES = {"throw": (1, 0.5), "push": (0, 1 / 3), "hop": (0, 0.25)}
# contact models per task; None = complementarity, number = penalty stiffness.
# k = 1e2 is left out of hop because the foot sinks 0.2 m and the hopper never
# hops. It is also not run on throw; that omission turned out not to be
# necessary (see the Correction in PREDICTIONS.md).
MODELS = {"throw": [None, 1e3, 1e4, 1e5], "push": [None, 1e2, 1e3, 1e4, 1e5], "hop": [None, 1e3, 1e4, 1e5]}
SIGMA = 0.05  # default smoothing scale, in unit-box coordinates
COLORS = {"FoBG": "#c0392b", "ZoBG": "#2c6fbb", "ZoBG-anti": "#5fa8d3", "AoBG": "#2e8b57", "AoBG-inf": "#b8860b"}


def mname(k):
    return "complementarity" if k is None else f"penalty k={k:.0e}".replace("e+0", "e")


def boot_ci(x, stat=np.mean, n=2000, seed=0):
    """Percentile bootstrap 95% interval over the first axis."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    idx = rng.integers(len(x), size=(n, len(x)))
    s = np.array([stat(x[i]) for i in idx])
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def wilson(x, n, z=1.96):
    """Wilson 95% interval for a binomial proportion x / n (does not collapse at 0 or n)."""
    p, d = x / n, 1 + z * z / n
    c, w = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(c - w, 0)), float(min(c + w, 1))]


assert np.allclose(wilson(2, 20), [0.0279, 0.3010], atol=5e-4) and np.allclose(wilson(20, 20), [0.8389, 1.0], atol=5e-4)


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


LO, HI, NFINE = -0.6, 1.6, 44001  # fine 1-D grid; covers 6 sigma for sigma up to 0.1
CACHE = os.path.join(RESULTS, "cache")


def make(task, k, H=None, h=None):
    kw = {key: v for key, v in (("H", H), ("h", h)) if v is not None}
    return MAKERS[task](k, **kw)


def fine_landscape(task, k, H=None, h=None):
    """Deterministic cost on the fine grid along the task's slice (cached on disk)."""
    from contact_grad import estimators as E

    p = os.path.join(CACHE, f"{task}_{'lcp' if k is None else int(k)}_{H or 'default'}_{h or 'default'}.npz")
    fn = make(task, k, H, h).unit_slice(*SLICES[task])
    u = np.linspace(LO, HI, NFINE)
    probe = np.arange(0, NFINE, NFINE // 16)
    if os.path.exists(p):
        f = np.load(p)["f"]
        # a cache from an older definition of the task must not be reused silently
        if len(f) == NFINE and np.allclose(f[probe], E.evaluate(fn, u[probe, None], False)[0], rtol=1e-9, atol=1e-12):
            return u, f
    os.makedirs(CACHE, exist_ok=True)
    f = E.evaluate(fn, u[:, None], False)[0]
    np.savez(p, f=f)
    return u, f
