"""Experiment 1: objective landscapes, their pathwise gradients, and the
randomised-smoothed objective. Also caches the fine 1-D landscapes that the
other scripts use for reference gradients, and fixes gamma per (task, model).

Run: python scripts/fig_landscapes.py   (about 3 minutes on 4 cores)
"""
import os
from multiprocessing import Pool

import numpy as np

from common import FIGS, MAKERS, MODELS, RESULTS, SIGMA, SLICES, mname, save
from contact_grad import estimators as E

LO, HI, NFINE = -0.6, 1.6, 44001  # covers 6 sigma for sigma up to 0.1
CACHE = os.path.join(RESULTS, "cache")


def cache_path(task, k, H=None):
    return os.path.join(CACHE, f"{task}_{'lcp' if k is None else int(k)}_{H or 'default'}.npz")


def fine_landscape(task, k, H=None):
    """Deterministic cost on a fine grid along the task's slice (cached)."""
    p = cache_path(task, k, H)
    if not os.path.exists(p):
        os.makedirs(CACHE, exist_ok=True)
        t = MAKERS[task](k) if H is None else MAKERS[task](k, H=H)
        fn = t.unit_slice(*SLICES[task])
        u = np.linspace(LO, HI, NFINE)
        np.savez(p, u=u, f=E.evaluate(fn, u[:, None], False)[0])
    d = np.load(p)
    return d["u"], d["f"]


def one(args):
    task, k = args
    u, f = fine_landscape(task, k)
    grid = np.linspace(0, 1, 41)
    ref = E.smoothed_reference_1d(None, 0, 1, SIGMA, grid, landscape=(u, f))
    fn = MAKERS[task](k).unit_slice(*SLICES[task])
    up = np.linspace(0, 1, 1201)
    fp, gp, sig = E.evaluate(fn, up[:, None])
    out = {"task": task, "k": k, "grid": grid, "F": ref["F"], "dF": ref["dF"], "dF_err": ref["dF_err"],
           "gamma": 0.5 * float(np.median(np.abs(ref["dF"]))), "u": up, "f": fp, "g": gp[:, 0],
           "f_min": float(f[(u >= 0) & (u <= 1)].min()), "f_max": float(f[(u >= 0) & (u <= 1)].max())}
    if k is None:  # 2-D map with the complementarity model
        n = 61
        a, b = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
        out["map"] = E.evaluate(MAKERS[task](k).unit(), np.column_stack([a.ravel(), b.ravel()]), False)[0].reshape(n, n)
    return out


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    jobs = [(t, k) for t in MODELS for k in MODELS[t]]
    with Pool(4) as pool:
        res = pool.map(one, jobs)
    R = {(r["task"], r["k"]): r for r in res}
    save("landscapes.json", [{kk: vv for kk, vv in r.items() if kk not in ("u", "f", "g", "map")} for r in res])

    fig, ax = plt.subplots(3, 3, figsize=(13, 10.5))
    for i, task in enumerate(MODELS):
        t = MAKERS[task](None)
        axis, other = SLICES[task]
        r0 = R[(task, None)]
        a = ax[i, 0]
        ext = [t.lo[0], t.hi[0], t.lo[1], t.hi[1]]
        im = a.imshow(r0["map"].T, origin="lower", extent=ext, aspect="auto", cmap="viridis")
        fig.colorbar(im, ax=a, label="cost f")
        fixed = t.lo[1 - axis] + other * (t.hi[1 - axis] - t.lo[1 - axis])
        (a.axhline if axis == 0 else a.axvline)(fixed, color="w", ls="--", lw=1)
        a.set_xlabel(t.labels[0]); a.set_ylabel(t.labels[1])
        a.set_title(f"{task}: cost over both parameters (complementarity)", fontsize=10)

        x = t.lo[axis] + r0["u"] * (t.hi[axis] - t.lo[axis])
        a = ax[i, 1]
        for k, c, lw in ((1e5, "#e0a030", 0.8), (1e3, "#2c6fbb", 1.2), (None, "k", 1.6)):
            a.plot(x, R[(task, k)]["f"], color=c, lw=lw, label=mname(k))
        xg = t.lo[axis] + r0["grid"] * (t.hi[axis] - t.lo[axis])
        a.plot(xg, r0["F"], "k--", lw=1, label=f"smoothed F (complementarity, sigma={SIGMA})")
        a.set_xlabel(t.labels[axis]); a.set_ylabel("cost")
        a.set_title("slice along the dashed line", fontsize=10); a.legend(fontsize=7)

        a = ax[i, 2]
        w = t.hi[axis] - t.lo[axis]
        a.plot(x, R[(task, 1e4)]["g"] / w, ".", ms=2, color="#e0a030", label="pathwise df/dtheta, penalty k=1e4")
        a.plot(x, r0["g"] / w, ".", ms=2, color="k", label="pathwise df/dtheta, complementarity")
        a.plot(xg, r0["dF"] / w, "-", color="#c0392b", lw=1.5, label="reference dF/dtheta (complementarity)")
        a.set_yscale("symlog", linthresh=max(1e-3, float(np.abs(r0["dF"] / w).max())))
        a.set_xlabel(t.labels[axis]); a.set_ylabel("gradient (symlog)")
        a.set_title("gradient of one rollout vs gradient of the smoothed cost", fontsize=10); a.legend(fontsize=7)
    fig.suptitle("Simulation only. Rows: throw, push, hop.", fontsize=10)
    fig.tight_layout()
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, "landscapes.png"), dpi=130)
    for r in res:
        print(f"{r['task']:6s} {mname(r['k']):18s} gamma={r['gamma']:.4g} max ref quadrature err={r['dF_err'].max():.2e} "
              f"(median |dF|={np.median(np.abs(r['dF'])):.3g})")


if __name__ == "__main__":
    main()
