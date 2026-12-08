"""Experiment 2: bias and variance of the gradient estimators against a
quadrature reference, as functions of contact stiffness, horizon, noise scale,
sample count and (post hoc) time step. Also records the cheap diagnostics used
by exp_diagnostic.py.

Run: python scripts/exp_bias_variance.py   (about 25 minutes on 4 cores)
"""
import sys
import time
from multiprocessing import Pool

import numpy as np

from common import MODELS, SIGMA, SLICES, boot_ci, fine_landscape, make, save
from contact_grad import estimators as E

M = 10000  # pooled FoBG rollouts per setting
NS = (10, 100, 1000)
GRID = [round(x, 2) for x in np.linspace(0.1, 0.9, 9)]


def jump_location(u, f):
    """Largest jump of the deterministic landscape inside the unit interval."""
    m = (u > 0.02) & (u < 0.98)
    d = np.abs(np.diff(f))
    i = np.argmax(np.where(m[:-1], d, 0))
    return float(0.5 * (u[i] + u[i + 1])), float(f[i + 1] - f[i])


def settings():
    S = []
    for task in MODELS:
        for k in MODELS[task]:
            for th in GRID:
                S.append(dict(sweep="grid", task=task, k=k, theta=th, sigma=SIGMA))
        for k in (None, 1e4):
            ths = [0.3, 0.5, 0.7] + (["jump"] if task == "throw" else [])
            for th in ths:
                for mult in (0.25, 0.5, 1.0, 2.0):
                    S.append(dict(sweep="sigma", task=task, k=k, theta=th, sigma=SIGMA * mult))
    for k in (None, 1e3, 1e4):
        for H in (250, 500, 1000, 2000):
            for th in (0.3, 0.5, 0.7):
                S.append(dict(sweep="horizon", task="hop", k=k, theta=th, sigma=SIGMA, H=H))
    for th in GRID:  # post-hoc check that the step size matters at fixed k: four times smaller step
        S.append(dict(sweep="dt", task="push", k=1e4, theta=th, sigma=SIGMA, H=2000, h=5e-4))
    for th in GRID:  # post-hoc check of DERIVATIONS 4.6: complementarity FoBG variance should grow as h shrinks
        S.append(dict(sweep="dt_compl", task="push", k=None, theta=th, sigma=SIGMA, H=2000, h=5e-4))
    for i, s in enumerate(S):
        s["id"] = i
    return S


def summarise(terms, ref, n_per_term=1):
    """Statistics of one estimator from its pooled per-sample terms (scalar)."""
    out = {"mean_err": float(terms.mean() - ref), "mean_se": float(terms.std(ddof=1) / np.sqrt(len(terms))),
           "var1": float(terms.var(ddof=1))}
    for n in NS:
        b = terms[: (len(terms) // (n // n_per_term)) * (n // n_per_term)].reshape(-1, n // n_per_term)
        m, sd = b.mean(1), b.std(1, ddof=1)
        err = m - ref
        cov = (np.abs(err) <= 1.96 * sd / np.sqrt(b.shape[1])).astype(float)
        out[f"N{n}"] = {"rmse": float(np.sqrt((err**2).mean())), "median_abs_err": float(np.median(np.abs(err))),
                        "var": float(m.var(ddof=1)), "coverage": float(cov.mean()), "coverage_ci": boot_ci(cov),
                        "reps": len(b)}
    return out


def run(s):
    t0 = time.time()
    task, k, H, h = s["task"], s["k"], s.get("H"), s.get("h")
    out = dict(s)
    try:
        u, f = fine_landscape(task, k, H, h)
        theta = s["theta"]
        if theta == "jump":
            theta, out["jump"] = jump_location(u, f)
            out["theta_value"] = theta
        ref = E.smoothed_reference_1d(None, 0, 1, s["sigma"], np.array([theta]), landscape=(u, f))
        r, out["ref"], out["ref_err"] = ref["dF"][0], float(ref["dF"][0]), float(ref["dF_err"][0])
        fn = make(task, k, H, h).unit_slice(*SLICES[task])
        rng = np.random.default_rng([2026, s["id"]])
        d = E.draw(fn, [theta], s["sigma"], M, rng)
        fo, zo = E.fo_terms(d)[:, 0], E.zo_terms(d)[:, 0]
        anti = E.zo_anti_terms(fn, [theta], s["sigma"], M // 2, rng)[:, 0]
        out["FoBG"], out["ZoBG"] = summarise(fo, r), summarise(zo, r)
        out["ZoBG-anti"] = summarise(anti, r, n_per_term=2)
        out["frac_zero_grad"] = float((fo == 0).mean())
        out["max_abs_grad"] = float(np.abs(fo).max())
        out["mode_mismatch"] = float((d["sig"] != d["sig0"]).mean())
        # AoBG at equal budget: half the batch for each estimator, independent samples
        gam = s.get("gamma")
        for name, g_ in (("AoBG", gam), ("AoBG-inf", np.inf)):
            out[name] = {}
            for n in NS:
                fb, zb = fo[: (M // n) * n].reshape(-1, n)[:, : n // 2], zo[: (M // n) * n].reshape(-1, n)[:, n // 2 :]
                res = [E.aobg(a[:, None], b[:, None], g_) for a, b in zip(fb, zb)]
                err = np.array([x[0][0] for x in res]) - r
                out[name][f"N{n}"] = {"rmse": float(np.sqrt((err**2).mean())), "median_abs_err": float(np.median(np.abs(err))),
                                      "mean_err": float(err.mean()), "alpha_mean": float(np.mean([x[1] for x in res]))}
        # diagnostics from each FoBG batch of 100
        diag = [E.diagnostics_1d({key: (v[i : i + 100] if isinstance(v, np.ndarray) else v) for key, v in d.items()})
                for i in range(0, M, 100)]
        out["diag"] = {key: [float(x[key]) for x in diag] for key in diag[0]}
        fb = fo.reshape(-1, 100).mean(1)
        zb = zo.reshape(-1, 100).mean(1)
        out["fo_batch_abs_err_N100"] = np.abs(fb - r).tolist()
        out["zo_rmse_N100"] = float(np.sqrt(((zb - r) ** 2).mean()))
    except FloatingPointError as e:
        out["error"] = str(e)
    out["seconds"] = time.time() - t0
    return out


def main():
    from common import load

    gammas = {(g["task"], g["k"]): g["gamma"] for g in load("landscapes.json")}
    S = settings()
    for s in S:
        s["gamma"] = gammas[(s["task"], s["k"])]
    only = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[1] == "--only" else None
    if only:  # rerun some settings and merge: --only throw (a task's grid and sigma sweeps) or --only dt_compl (a sweep)
        S = [s for s in S if (s["task"] in only and s["sweep"] in ("grid", "sigma")) or s["sweep"] in only]
    elif len(sys.argv) > 1:  # smoke test: python exp_bias_variance.py 5
        S = S[:: len(S) // int(sys.argv[1])]
    # build the landscape caches first, one per distinct simulator, in parallel
    keys = sorted({(s["task"], s["k"], s.get("H"), s.get("h")) for s in S}, key=str)
    t0 = time.time()
    with Pool(4) as pool:
        pool.starmap(fine_landscape, keys)
        print(f"landscapes ready in {time.time() - t0:.0f}s; running {len(S)} settings", flush=True)
        res = pool.map(run, S, chunksize=1)
    if only:  # merge into the full result file
        new = {r["id"]: r for r in res}
        save("bias_variance_only_" + "_".join(only) + ".json", res)
        import os
        from common import RESULTS
        if os.path.exists(os.path.join(RESULTS, "bias_variance.json")):
            old = {r["id"]: r for r in load("bias_variance.json")}
            old.update(new)
            save("bias_variance.json", [old[i] for i in sorted(old)])
    else:
        save("bias_variance.json" if len(sys.argv) == 1 else "bias_variance_smoke.json", res)
    print(f"done in {time.time() - t0:.0f}s; errors: {sum('error' in r for r in res)}")


if __name__ == "__main__":
    main()
