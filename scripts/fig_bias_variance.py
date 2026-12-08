"""Figures and summary numbers for experiment 2. Reads results/bias_variance.json,
writes docs/figures/{stiffness,bias_jump,horizon,samples}.png and
results/bias_variance_summary.json.

Run: python scripts/fig_bias_variance.py   (seconds)
"""
import os

import numpy as np

from common import COLORS, FIGS, MODELS, SIGMA, boot_ci, fine_landscape, load, mname, save

EST = ["FoBG", "ZoBG", "ZoBG-anti"]


def pick(R, **kw):
    return [r for r in R if all(r.get(a) == b for a, b in kw.items())]


def gmed(x):
    return float(np.median(x))


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    allR = load("bias_variance.json")
    R = [r for r in allR if "error" not in r]
    summ = {"n_settings": len(allR), "n_errors": len(allR) - len(R), "max_ref_err_rel": {}}
    os.makedirs(FIGS, exist_ok=True)

    # reference quality: quadrature error relative to the largest reference in the same (task, model)
    for task in MODELS:
        for k in MODELS[task]:
            g = pick(R, sweep="grid", task=task, k=k)
            summ["max_ref_err_rel"][f"{task}|{mname(k)}"] = max(r["ref_err"] for r in g) / max(abs(r["ref"]) for r in g)

    # ---------- stiffness: variance and coverage ----------
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    summ["stiffness"] = {}
    for j, task in enumerate(MODELS):
        ks = [k for k in MODELS[task] if k is not None] + [None]
        xs = np.arange(len(ks))
        for e in EST:
            v = np.array([[r[e]["var1"] for r in pick(R, sweep="grid", task=task, k=k)] for k in ks])
            med, lo, hi = np.median(v, 1), np.percentile(v, 25, 1), np.percentile(v, 75, 1)
            ax[0, j].errorbar(xs, med, yerr=[med - lo, hi - med], marker="o", color=COLORS[e], label=e, capsize=3)
            cov = np.array([[r[e]["N100"]["coverage"] for r in pick(R, sweep="grid", task=task, k=k)] for k in ks])
            ax[1, j].errorbar(xs, np.median(cov, 1), yerr=[np.median(cov, 1) - cov.min(1), cov.max(1) - np.median(cov, 1)],
                              marker="o", color=COLORS[e], label=e, capsize=3)
            for k, vv, cc in zip(ks, v, cov):
                summ["stiffness"].setdefault(f"{task}|{mname(k)}", {})[e] = {
                    "var1_median": gmed(vv), "var1_iqr": [float(np.percentile(vv, 25)), float(np.percentile(vv, 75))],
                    "coverage_N100_median": gmed(cc), "coverage_N100_min": float(cc.min())}
        for r in (0, 1):
            ax[r, j].set_xticks(xs)
            ax[r, j].set_xticklabels([f"k={k:.0e}" if k else "compl." for k in ks])
        ax[0, j].set_yscale("log"); ax[0, j].set_title(f"{task}: variance of one sample", fontsize=10)
        ax[1, j].axhline(0.95, color="gray", lw=0.8); ax[1, j].set_ylim(-0.03, 1.03)
        ax[1, j].set_title(f"{task}: coverage of a batch's own 95% interval, N=100", fontsize=10)
    ax[0, 0].legend(fontsize=8); ax[0, 0].set_ylabel("variance"); ax[1, 0].set_ylabel("coverage")
    fig.suptitle(f"Penalty stiffness k at fixed h = 0.002 s, and the complementarity model; sigma = {SIGMA}. Points: median over 9 parameter values; "
                 "bars: IQR (top row), min to max (bottom row). Simulation only.", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "stiffness.png"), dpi=130); plt.close(fig)

    # true bias: |mean error| in units of its standard error, per (task, model)
    summ["true_bias"] = {}
    for task in MODELS:
        for k in MODELS[task]:
            g = pick(R, sweep="grid", task=task, k=k)
            for e in EST:
                z = np.array([r[e]["mean_err"] / r[e]["mean_se"] if r[e]["mean_se"] > 0 else np.inf * np.sign(r[e]["mean_err"]) for r in g])
                rel = np.array([abs(r[e]["mean_err"]) / (abs(r["ref"]) + 1e-12) for r in g])
                summ["true_bias"].setdefault(f"{task}|{mname(k)}", {})[e] = {
                    "n_theta_with_abs_z_over_3": int((np.abs(z) > 3).sum()), "of": len(g),
                    "max_abs_z": float(np.abs(z).max()), "max_rel_bias": float(rel.max())}

    # ---------- bias across the jumps (throw) ----------
    def jumps(k, thresh=0.02):
        """All jumps of the deterministic landscape inside the unit interval: (location, size)."""
        u, f = fine_landscape("throw", k)
        d = np.diff(f)
        i = np.flatnonzero((np.abs(d) > thresh) & (u[:-1] > 0) & (u[1:] < 1))
        return 0.5 * (u[i] + u[i + 1]), d[i]

    def predicted_bias(k, theta, sigma):
        uj, J = jumps(k)
        z = uj[None, :] - np.atleast_1d(theta)[:, None]
        return -(J * np.exp(-0.5 * (z / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))).sum(1)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    summ["jump"] = {}
    for a, k in zip(ax[:2], (None, 1e3)):
        uj, J = jumps(k)
        g = sorted(pick(R, sweep="grid", task="throw", k=k), key=lambda r: r["theta"])
        th = np.array([r["theta"] for r in g])
        tt = np.linspace(0.05, 0.95, 400)
        a.plot(tt, predicted_bias(k, tt, SIGMA), "k-", lw=1, label="predicted: -sum_j J_j p_sigma(theta_j - theta)")
        for e in ("FoBG", "ZoBG"):
            m = np.array([r[e]["mean_err"] for r in g]); se = np.array([r[e]["mean_se"] for r in g])
            a.errorbar(th, m, yerr=1.96 * se, fmt="o", color=COLORS[e], capsize=3, label=f"{e}: mean minus reference")
        a.set_xlabel("parameter (unit box)")
        a.set_title(f"throw, {mname(k)}: {len(J)} jumps, net {J.sum():+.2f}", fontsize=10)
        fo = np.array([r["FoBG"]["mean_err"] for r in g]); se = np.array([r["FoBG"]["mean_se"] for r in g])
        pr = predicted_bias(k, th, SIGMA)
        summ["jump"][mname(k)] = {"n_jumps": len(J), "jump_sizes": J.tolist(), "jump_locations": uj.tolist(), "theta": th.tolist(),
                                  "measured": fo.tolist(), "measured_se": se.tolist(), "predicted": pr.tolist(),
                                  "max_abs_diff_in_se": float(np.abs((fo - pr) / se).max()),
                                  "max_rel_diff_where_bias_large": float(np.abs(fo / pr - 1)[np.abs(pr) > 0.5].max())}
    ax[0].set_ylabel("error of the mean of 10000 samples"); ax[0].legend(fontsize=7)
    for k, mk in ((None, "o"), (1e4, "s")):
        g = sorted([r for r in R if r["sweep"] == "sigma" and r["task"] == "throw" and r["k"] == k and r["theta"] == "jump"], key=lambda r: r["sigma"])
        sg = np.array([r["sigma"] for r in g]); b = np.array([r["FoBG"]["mean_err"] for r in g])
        pr = np.array([predicted_bias(k, r["theta_value"], r["sigma"])[0] for r in g])
        ax[2].loglog(sg, np.abs(b), mk, color=COLORS["FoBG"], label=f"FoBG |bias| at the jump, {mname(k)}")
        ax[2].loglog(sg, np.abs(pr), "-", color="k", lw=0.8)
        slope = float(np.polyfit(np.log(sg), np.log(np.abs(b)), 1)[0])
        summ["jump"][f"sigma_slope|{mname(k)}"] = {"slope": slope, "bias": b.tolist(), "predicted": pr.tolist(), "sigma": sg.tolist()}
    ax[2].set_xlabel("smoothing scale sigma"); ax[2].set_title("at the jump: lines are the prediction (slope -1)", fontsize=10); ax[2].legend(fontsize=7)
    fig.suptitle("First-order bias across a discontinuity is the jump times the noise density (DERIVATIONS eq. 21). Simulation only.", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "bias_jump.png"), dpi=130); plt.close(fig)

    # ---------- noise scale ----------
    summ["sigma"] = {}
    for r in pick(R, sweep="sigma"):
        summ["sigma"].setdefault(f"{r['task']}|{mname(r['k'])}|theta={r['theta']}", {})[str(r["sigma"])] = {
            e: {"var1": r[e]["var1"], "mean_err": r[e]["mean_err"], "coverage_N100": r[e]["N100"]["coverage"]} for e in EST}

    # ---------- horizon (hop) ----------
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    summ["horizon"] = {}
    for a, k in zip(ax, (None, 1e3, 1e4)):
        Hs = [250, 500, 1000, 2000]
        for e in EST:
            v = np.array([[r[e]["var1"] for r in pick(R, sweep="horizon", k=k, H=H)] for H in Hs])
            a.errorbar(Hs, np.median(v, 1), yerr=[np.median(v, 1) - v.min(1), v.max(1) - np.median(v, 1)], marker="o", color=COLORS[e], label=e, capsize=3)
            summ["horizon"].setdefault(mname(k), {})[e] = {str(H): gmed(x) for H, x in zip(Hs, v)}
        a.set_xscale("log"); a.set_yscale("log"); a.set_xticks(Hs); a.set_xticklabels(Hs); a.minorticks_off()
        a.set_xlabel("horizon (steps of 0.002 s)"); a.set_title(f"hop, {mname(k)}", fontsize=10)
    ax[0].set_ylabel("variance of one sample"); ax[0].legend(fontsize=8)
    fig.suptitle("Variance against horizon on the hopper: median, with min to max over 3 parameter values. Simulation only.", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "horizon.png"), dpi=130); plt.close(fig)

    # ---------- error against sample count ----------
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    summ["samples"] = {}
    for j, task in enumerate(MODELS):
        for i, k in enumerate((None, 1e4)):
            g = pick(R, sweep="grid", task=task, k=k)
            for e in EST + ["AoBG", "AoBG-inf"]:
                rel = np.array([[r[e][f"N{n}"]["rmse"] / (np.median([abs(q["ref"]) for q in g])) for n in (10, 100, 1000)] for r in g])
                ax[i, j].loglog([10, 100, 1000], np.median(rel, 0), marker="o", color=COLORS[e], label=e)
                summ["samples"].setdefault(f"{task}|{mname(k)}", {})[e] = np.median(rel, 0).tolist()
            ax[i, j].set_title(f"{task}, {mname(k)}", fontsize=10); ax[i, j].set_xlabel("rollouts per gradient N")
    ax[0, 0].set_ylabel("RMSE / typical |gradient| (median over 9 parameters)"); ax[1, 0].set_ylabel("same"); ax[0, 0].legend(fontsize=7)
    fig.suptitle("Error against sample count at equal rollouts. Simulation only.", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "samples.png"), dpi=130); plt.close(fig)

    # ---------- post-hoc: time step ----------
    a_ = {r["theta"]: r for r in pick(R, sweep="grid", task="push", k=1e4)}
    b_ = {r["theta"]: r for r in pick(R, sweep="dt")}
    k3 = {r["theta"]: r for r in pick(R, sweep="grid", task="push", k=1e3)}
    ratio = np.array([a_[t]["FoBG"]["var1"] / b_[t]["FoBG"]["var1"] for t in b_])
    summ["dt"] = {"hk_over_m": {"k=1e4,h=2e-3": 20, "k=1e4,h=5e-4": 5, "k=1e3,h=2e-3": 2},
                  "fo_var1_median": {"k=1e4,h=2e-3": gmed([a_[t]["FoBG"]["var1"] for t in b_]),
                                     "k=1e4,h=5e-4": gmed([b_[t]["FoBG"]["var1"] for t in b_]),
                                     "k=1e3,h=2e-3": gmed([k3[t]["FoBG"]["var1"] for t in b_])},
                  "var_ratio_h_over_quarter_h_median": gmed(ratio), "var_ratio_ci": boot_ci(ratio, np.median),
                  "zo_var1_median": {"k=1e4,h=2e-3": gmed([a_[t]["ZoBG"]["var1"] for t in b_]), "k=1e4,h=5e-4": gmed([b_[t]["ZoBG"]["var1"] for t in b_])}}
    c_ = {r["theta"]: r for r in pick(R, sweep="grid", task="push", k=None)}
    d_ = {r["theta"]: r for r in pick(R, sweep="dt_compl")}
    if d_:
        rc = np.array([d_[t]["FoBG"]["var1"] / c_[t]["FoBG"]["var1"] for t in d_])
        summ["dt_compl"] = {"fo_var1_median": {"h=2e-3": gmed([c_[t]["FoBG"]["var1"] for t in d_]), "h=5e-4": gmed([d_[t]["FoBG"]["var1"] for t in d_])},
                            "var_ratio_quarter_h_over_h_median": gmed(rc), "var_ratio_ci": boot_ci(rc, np.median),
                            "coverage_N100_median": {"h=2e-3": gmed([c_[t]["FoBG"]["N100"]["coverage"] for t in d_]),
                                                     "h=5e-4": gmed([d_[t]["FoBG"]["N100"]["coverage"] for t in d_])},
                            "zo_var1_median": {"h=2e-3": gmed([c_[t]["ZoBG"]["var1"] for t in d_]), "h=5e-4": gmed([d_[t]["ZoBG"]["var1"] for t in d_])},
                            "fo_max_abs_z_bias": float(max(abs(d_[t]["FoBG"]["mean_err"]) / d_[t]["FoBG"]["mean_se"] for t in d_))}
    summ["samples_worst_N1000"] = {}
    for task in MODELS:
        for k in MODELS[task]:
            g = pick(R, sweep="grid", task=task, k=k)
            scale = np.median([abs(q["ref"]) for q in g])
            summ["samples_worst_N1000"][f"{task}|{mname(k)}"] = {e: float(max(r[e]["N1000"]["rmse"] for r in g) / scale) for e in EST + ["AoBG", "AoBG-inf"]}
    save("bias_variance_summary.json", summ)
    print("errors:", summ["n_errors"], "of", summ["n_settings"])
    for key, v in summ["stiffness"].items():
        print(f"{key:28s} var1 FoBG {v['FoBG']['var1_median']:.3g}  ZoBG {v['ZoBG']['var1_median']:.3g}  anti {v['ZoBG-anti']['var1_median']:.3g} | "
              f"cover N=100 FoBG {v['FoBG']['coverage_N100_median']:.2f} (min {v['FoBG']['coverage_N100_min']:.2f})  ZoBG {v['ZoBG']['coverage_N100_median']:.2f} | "
              f"FoBG biased at {summ['true_bias'][key]['FoBG']['n_theta_with_abs_z_over_3']}/9 thetas (max |z| {summ['true_bias'][key]['FoBG']['max_abs_z']:.1f}), "
              f"ZoBG {summ['true_bias'][key]['ZoBG']['n_theta_with_abs_z_over_3']}/9 | ref err {summ['max_ref_err_rel'][key]:.1e}")
    for k, v in summ["jump"].items():
        print("jump", k, {a: (np.round(b, 3).tolist() if isinstance(b, list) else round(b, 3)) for a, b in v.items() if a not in ("theta", "measured_se")})
    print("horizon:", summ["horizon"])
    print("dt:", summ["dt"])
    print("dt_compl:", summ.get("dt_compl"))
    for key, v in summ["samples"].items():
        print("rel. RMSE at N=10,100,1000 (median over theta)", key, {e: np.round(x, 3).tolist() for e, x in v.items()})
    for key, v in summ["samples_worst_N1000"].items():
        print("rel. RMSE at N=1000 (worst theta)", key, {e: round(x, 3) for e, x in v.items()})


if __name__ == "__main__":
    main()
