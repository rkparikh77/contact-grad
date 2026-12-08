"""Reviewer checks added after the first write-up (post hoc, 2026-12-07).

1. Coverage of the complementarity FoBG's own 95% interval on push, from fresh
   noise (seed [2027, i]) and 2070 batches, to check the 58% in the note.
2. The same coverage for the two-point law of DERIVATIONS eq. (22).
3. Descent on the two cells where the FoBG's tuned step sat on the bottom edge
   of the grid, repeated with steps 100 times smaller.
4. Wall-clock per job, FoBG against ZoBG, from the committed descent.json, and
   a direct timing of rollouts with and without sensitivities.

Run: python scripts/review_checks.py   (about 8 minutes on one core)
"""
import numpy as np

import exp_descent as D
from common import SIGMA, SLICES, fine_landscape, load, make, save
from contact_grad import estimators as E
from exp_bias_variance import GRID

N, BATCHES = 100, 230
out = {}

# 1. coverage: batch mean +- 1.96 s / sqrt(N) contains the quadrature reference
fn = make("push", None).unit_slice(*SLICES["push"])
u, f = fine_landscape("push", None)
cov = {}
for i, th in enumerate(GRID):
    ref = E.smoothed_reference_1d(None, 0, 1, SIGMA, np.array([th]), landscape=(u, f))["dF"][0]
    g = E.draw(fn, [th], SIGMA, N * BATCHES, np.random.default_rng([2027, i]))["g"][:, 0].reshape(BATCHES, N)
    cov[str(th)] = float((np.abs(g.mean(1) - ref) <= 1.96 * g.std(1, ddof=1) / np.sqrt(N)).mean())
c = np.array(list(cov.values()))
p = float(c.mean())
out["coverage_push_complementarity"] = {
    "per_theta": cov, "median_over_theta": float(np.median(c)), "pooled": p, "batches": BATCHES * len(GRID),
    "pooled_95ci_binomial": [p - 1.96 * np.sqrt(p * (1 - p) / c.size / BATCHES), p + 1.96 * np.sqrt(p * (1 - p) / c.size / BATCHES)]}
print("1. coverage, push, complementarity, N=100:", out["coverage_push_complementarity"])

# 2. the two-point law (22): -a w.p. 1 - beta, +a (1 - beta) / beta w.p. beta; true mean 0
rng = np.random.default_rng(2028)
out["coverage_two_point_law"] = {}
for h in (0.002, 0.0005):
    beta = 0.5 * 9.81 * h / 1.5
    z = np.where(rng.random((100000, N)) < beta, 0.5 * (1 - beta) / beta, -0.5)
    cv = float((np.abs(z.mean(1)) <= 1.96 * z.std(1, ddof=1) / np.sqrt(N)).mean())
    out["coverage_two_point_law"][str(h)] = {"beta": beta, "simulated": cv, "one_minus_miss_probability": 1 - (1 - beta) ** N}
print("2. two-point law:", out["coverage_two_point_law"])

# 3. smaller steps for the FoBG cells tuned to the bottom edge of the step grid
gam = {(g["task"], g["k"]): g["gamma"] for g in load("landscapes.json")}
info = load("descent.json")["info"]
D.ETA_MULT = np.array([0.001, 0.003, 0.01, 0.03])
out["descent_smaller_steps"] = {}
for task, k in (("push", 1e5), ("throw", 1e5)):
    r = D.job((task, k, "FoBG", gam[(task, k)]))
    th0 = np.array([np.random.default_rng([11, s]).uniform(0, 1, 2) for s in D.EVAL])  # the 20 starting points
    f_start = E.evaluate(make(task, k).unit(), th0, False)[0]
    out["descent_smaller_steps"][f"{task}|{k}"] = {
        "eta_mult": D.ETA_MULT, "tune_F": r["tune_F"], "best_eta_mult": float(D.ETA_MULT[r["best_eta_index"]]),
        "successes_of_20": int((np.array(r["f"]) <= info[f"{task}|{k}"]["threshold"]).sum()),
        "starts_already_successful_of_20": int((f_start <= info[f"{task}|{k}"]["threshold"]).sum())}
    print("3.", task, k, out["descent_smaller_steps"][f"{task}|{k}"])

# 4. cost: seconds per descent job (same number of rollouts), FoBG / ZoBG
sec = {(r["task"], r["k"], r["est"]): r["seconds"] for r in load("descent.json")["runs"]}
out["fobg_over_zobg_seconds"] = {f"{t}|{k}": sec[(t, k, "FoBG")] / sec[(t, k, "ZoBG")] for (t, k, e) in sec if e == "FoBG"}
print("4. FoBG / ZoBG wall-clock:", {a: round(b, 1) for a, b in out["fobg_over_zobg_seconds"].items()})
import time

out["rollout_seconds_with_over_without_gradient"] = {}
for task, k in (("push", 1e5), ("push", None), ("hop", 1e3), ("throw", 1e3)):  # 2000 rollouts, best of 2
    f_, th, t = make(task, k).unit(), np.random.default_rng(0).uniform(0, 1, (2000, 2)), {True: [], False: []}
    for g in (False, True, False, True):
        t0 = time.perf_counter(); f_(th, g); t[g].append(time.perf_counter() - t0)
    out["rollout_seconds_with_over_without_gradient"][f"{task}|{k}"] = min(t[True]) / min(t[False])
print("   one rollout, with / without sensitivities:", {a: round(b, 1) for a, b in out["rollout_seconds_with_over_without_gradient"].items()})
save("review_checks.json", out)
