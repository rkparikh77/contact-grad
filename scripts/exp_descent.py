"""Experiment 3: projected gradient descent on each task with each estimator at
an equal number of rollouts per step. Step size chosen on tuning seeds, results
reported on 20 fresh seeds paired by initial point (see PREDICTIONS.md).

Run: python scripts/exp_descent.py   (about 25 minutes on 4 cores)
"""
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np

from common import SIGMA, load, make, save
from contact_grad import estimators as E

MODELS = {"throw": [None, 1e3, 1e5], "push": [None, 1e2, 1e5], "hop": [None, 1e3, 1e5]}
ESTIMATORS = ["FoBG", "ZoBG", "ZoBG-anti", "AoBG", "AoBG-inf"]
N, ITERS = 16, 40
ETA_MULT = np.array([0.1, 0.3, 1.0, 3.0])
TUNE, EVAL = list(range(1000, 1005)), list(range(20))


def estimate(fn, th, est, gamma, rng):
    """One gradient estimate per row of th (P,2), N rollouts each.
    Returns g (P,2), f(th), and the weight on the FoBG per row (P,)."""
    P = len(th)
    f0 = E.evaluate(fn, th, False)[0]
    if est == "ZoBG-anti":
        w = SIGMA * rng.standard_normal((P, N // 2, 2))
        fp = E.evaluate(fn, (th[:, None] + w).reshape(-1, 2), False)[0].reshape(P, -1)
        fm = E.evaluate(fn, (th[:, None] - w).reshape(-1, 2), False)[0].reshape(P, -1)
        return ((fp - fm)[:, :, None] * w / (2 * SIGMA**2)).mean(1), f0, np.zeros(P)
    w = SIGMA * rng.standard_normal((P, N, 2))
    pts = th[:, None] + w
    n1 = {"FoBG": N, "ZoBG": 0}.get(est, N // 2)  # rollouts that need Jacobians
    fo = zo = None
    if n1:
        fo = E.evaluate(fn, pts[:, :n1].reshape(-1, 2), True)[1].reshape(P, n1, 2)
    if n1 < N:
        f = E.evaluate(fn, pts[:, n1:].reshape(-1, 2), False)[0].reshape(P, -1)
        zo = (f - f0[:, None])[:, :, None] * w[:, n1:] / SIGMA**2
    if est == "FoBG":
        return fo.mean(1), f0, np.ones(P)
    if est == "ZoBG":
        return zo.mean(1), f0, np.zeros(P)
    g_ = gamma if est == "AoBG" else np.inf
    res = [E.aobg(a, b, g_) for a, b in zip(fo, zo)]
    return np.array([r[0] for r in res]), f0, np.array([r[1] for r in res])


def job(args):
    task, k, est, gamma = args
    t0 = time.time()
    t = make(task, k)
    fn = t.unit()
    seeds = TUNE + EVAL
    th0 = np.array([np.random.default_rng([11, s]).uniform(0, 1, 2) for s in seeds])
    etas = (0.025 / gamma) * ETA_MULT
    th = np.tile(th0, (len(etas), 1))  # (E*S, 2), eta-major
    eta = np.repeat(etas, len(seeds))[:, None]
    # zlib.crc32, not hash(): Python salts str hashes per process, which would change the noise every run
    rng = np.random.default_rng([12, zlib.crc32(f"{task}|{k}|{est}".encode())])
    curve, alphas = [], []
    out = {"task": task, "k": k, "est": est, "etas": etas}
    try:
        for _ in range(ITERS):
            g, f0, a = estimate(fn, th, est, gamma, rng)
            curve.append(f0)
            alphas.append(a)
            th = np.clip(th - eta * g, 0, 1)
        f_final = E.evaluate(fn, th, False)[0]
        wF = SIGMA * np.random.default_rng(13).standard_normal((256, 2))  # common random numbers for F
        F_final = E.evaluate(fn, (th[:, None] + wF).reshape(-1, 2), False)[0].reshape(len(th), -1).mean(1)
    except FloatingPointError as e:
        out["error"] = str(e)
        return out
    S, nt = len(seeds), len(TUNE)
    Fm, fm, thm = F_final.reshape(-1, S), f_final.reshape(-1, S), th.reshape(-1, S, 2)
    best = int(np.argmin(Fm[:, :nt].mean(1)))
    out.update(best_eta_index=best, tune_F=Fm[:, :nt].mean(1), F=Fm[best, nt:], f=fm[best, nt:], theta=thm[best, nt:],
               theta0=th0[nt:], alpha_mean=float(np.array(alphas).reshape(ITERS, -1, S)[:, best, nt:].mean()),
               alpha_zero_frac=float((np.array(alphas).reshape(ITERS, -1, S)[:, best, nt:] == 0).mean()), curve=np.array(curve).reshape(ITERS, -1, S)[:, best, nt:].mean(1), seconds=time.time() - t0)
    return out


def main():
    gam = {(g["task"], g["k"]): g for g in load("landscapes.json")}
    jobs = [(t, k, e, gam[(t, k)]["gamma"]) for t in MODELS for k in MODELS[t] for e in ESTIMATORS]
    if len(sys.argv) > 1:
        jobs = jobs[:: len(jobs) // int(sys.argv[1])]
    t0 = time.time()
    with Pool(4) as pool:
        res = pool.map(job, jobs, chunksize=1)
    # success threshold and start classification need the 2-D landscape of each (task, model)
    n = 41
    a, b = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    grid = np.column_stack([a.ravel(), b.ravel()])
    info = {}
    for task in MODELS:
        for k in MODELS[task]:
            t = make(task, k)
            f = E.evaluate(t.unit(), grid, False)[0]
            th0 = np.array([np.random.default_rng([11, s]).uniform(0, 1, 2) for s in EVAL])
            x0 = t(t.lo + th0 * (t.hi - t.lo), grad=False)[2]["x"][:, 0]
            info[f"{task}|{k}"] = {"f_min": f.min(), "f_max": f.max(), "threshold": f.min() + 0.05 * (f.max() - f.min()),
                                   "start_hits_face": (x0 <= 1.5 + 1e-2) if task == "throw" else None}
    save("descent.json" if len(sys.argv) == 1 else "descent_smoke.json", {"runs": res, "info": info, "N": N, "iters": ITERS})
    print(f"done in {time.time() - t0:.0f}s; errors: {sum('error' in r for r in res)}")


if __name__ == "__main__":
    main()
