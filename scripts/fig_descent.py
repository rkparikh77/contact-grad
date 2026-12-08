"""Figure and table for experiment 3. Reads results/descent.json, writes
docs/figures/descent.png and results/descent_summary.json.

Run: python scripts/fig_descent.py   (seconds)
"""
import os
from math import comb

import numpy as np

from common import COLORS, FIGS, boot_ci, load, mname, save, wilson
from exp_descent import ESTIMATORS, MODELS


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    D = load("descent.json")
    runs = {(r["task"], r["k"], r["est"]): r for r in D["runs"]}
    summ, rows = {}, []
    fig, ax = plt.subplots(3, 3, figsize=(13, 10))
    for i, task in enumerate(MODELS):
        for j, k in enumerate(MODELS[task]):
            info = D["info"][f"{task}|{k}"]
            thr = info["threshold"]
            key = f"{task}|{mname(k)}"
            summ[key] = {"success_threshold": thr, "f_min": info["f_min"], "f_max": info["f_max"]}
            base = runs[(task, k, "ZoBG")]
            for e in ESTIMATORS:
                r = runs[(task, k, e)]
                if "error" in r:
                    summ[key][e] = {"error": r["error"]}
                    continue
                f, F = np.array(r["f"]), np.array(r["F"])
                ok = (f <= thr).astype(float)
                s = {"final_F_mean": float(F.mean()), "final_F_ci": boot_ci(F), "final_f_mean": float(f.mean()), "final_f_ci": boot_ci(f),
                     "success_rate": float(ok.mean()), "success_ci": boot_ci(ok), "success_wilson": wilson(ok.sum(), len(ok)), "eta": r["etas"][r["best_eta_index"]],
                     "eta_index": r["best_eta_index"], "seconds": r["seconds"],
                     "alpha_mean": r["alpha_mean"], "alpha_zero_frac": r["alpha_zero_frac"]}
                if e != "ZoBG" and "error" not in base:
                    d = F - np.array(base["F"])  # paired by seed (same start)
                    s["F_minus_ZoBG_mean"], s["F_minus_ZoBG_ci"] = float(d.mean()), boot_ci(d)
                    ds = ok - (np.array(base["f"]) <= thr)
                    s["success_minus_ZoBG"], s["success_minus_ZoBG_ci"] = float(ds.mean()), boot_ci(ds)
                    # exact two-sided sign test on the seeds where exactly one of the two succeeded
                    nd, nw = int((ds != 0).sum()), int((ds > 0).sum())
                    s["success_vs_ZoBG_sign_test_p"] = min(1.0, 2 * sum(comb(nd, i) for i in range(min(nw, nd - nw) + 1)) / 2**nd)
                if task == "throw":
                    m = np.array(info["start_hits_face"], bool)
                    s["n_start_hits_face"] = int(m.sum())
                    s["success_rate_start_hits_face"] = float(ok[m].mean())
                    s["success_ci_start_hits_face"] = boot_ci(ok[m])
                summ[key][e] = s
                ax[i, j].plot(np.maximum(np.array(r["curve"]) - info["f_min"], 1e-6), color=COLORS[e], label=f"{e} ({100 * s['success_rate']:.0f}%)")
                rows.append(f"{key:26s} {e:10s} final F {s['final_F_mean']:8.4f} [{s['final_F_ci'][0]:.4f}, {s['final_F_ci'][1]:.4f}]  "
                            f"success {100 * s['success_rate']:3.0f}% [{100 * s['success_ci'][0]:.0f}, {100 * s['success_ci'][1]:.0f}]  eta#{s['eta_index']} alpha {s['alpha_mean']:.2f} (zero {100 * s['alpha_zero_frac']:.0f}%)  "
                            + (f"F-ZoBG {s['F_minus_ZoBG_mean']:+.4f} [{s['F_minus_ZoBG_ci'][0]:+.4f}, {s['F_minus_ZoBG_ci'][1]:+.4f}]" if "F_minus_ZoBG_mean" in s else "")
                            + (f"  far-side success {100 * s['success_rate_start_hits_face']:.0f}% (n={s['n_start_hits_face']})" if task == "throw" else ""))
            ax[i, j].set_yscale("log"); ax[i, j].set_title(f"{task}, {mname(k)}", fontsize=10)
            ax[i, j].set_xlabel("gradient step"); ax[i, j].legend(fontsize=7, title="estimator (success rate)", title_fontsize=7)
    fig.supylabel("mean cost of the current parameters, minus the best cost on the grid", fontsize=10)
    fig.suptitle(f"Projected gradient descent, {D['N']} rollouts per step, mean over 20 seeds. Simulation only.", fontsize=10)
    fig.tight_layout(); os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, "descent.png"), dpi=130)
    save("descent_summary.json", summ)
    print("\n".join(rows))


if __name__ == "__main__":
    main()
