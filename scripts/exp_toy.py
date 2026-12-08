"""Scalar anchor (Suh et al. Examples 3.3 and 3.6): the Heaviside step and its
piecewise-linear relaxation of width nu, against closed forms.

Run: python scripts/exp_toy.py   (a few seconds)
"""
import os

import numpy as np

from common import COLORS, FIGS, boot_ci, save
from contact_grad import estimators as E

THETA, SIGMA, M = 0.1, 0.3, 200000
NUS = [0.5, 0.1, 0.02, 0.004, 0.0008, 0.0]
NS = [10, 100, 1000]


def main():
    rows = []
    for i, nu in enumerate(NUS):
        rng = np.random.default_rng([7, i])
        true, beta, var1 = E.ramp_closed_form(THETA, SIGMA, nu)
        s = E.draw(E.ramp(nu), [THETA], SIGMA, M, rng)
        row = {"nu": nu, "true": true, "beta": beta, "fo_var_closed_form": var1}
        for name, terms in (("FoBG", E.fo_terms(s)[:, 0]), ("ZoBG", E.zo_terms(s)[:, 0])):
            se = terms.std(ddof=1) / np.sqrt(M)
            row[name] = {"mean": terms.mean(), "mean_ci": [terms.mean() - 1.96 * se, terms.mean() + 1.96 * se],
                         "var": terms.var(ddof=1), "var_ci": boot_ci(terms.reshape(200, -1).var(1, ddof=1))}
            for n in NS:
                b = terms[: (M // n) * n].reshape(-1, n)
                m, sd = b.mean(1), b.std(1, ddof=1)
                cov = np.abs(m - true) <= 1.96 * sd / np.sqrt(n)
                row[name][f"N{n}"] = {"median_abs_err": np.median(np.abs(m - true)), "coverage": cov.mean(),
                                      "coverage_ci": boot_ci(cov.astype(float)),
                                      "all_zero": float((b == 0).all(1).mean()), "all_zero_closed_form": (1 - beta) ** n}
        rows.append(row)
        print(f"nu={nu:<7g} true={true:.4f} beta={beta:.4f} FoBG mean={row['FoBG']['mean']:.4f} var={row['FoBG']['var']:.3f} "
              f"(closed form {var1:.3f}) cover@N=100: {row['FoBG']['N100']['coverage']:.3f} | ZoBG mean={row['ZoBG']['mean']:.4f} "
              f"var={row['ZoBG']['var']:.2f} cover@N=100: {row['ZoBG']['N100']['coverage']:.3f}")
    save("toy.json", {"theta": THETA, "sigma": SIGMA, "M": M, "rows": rows})

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    soft = [r for r in rows if r["nu"] > 0]
    nu = [r["nu"] for r in soft]
    ax[0].loglog(nu, [r["fo_var_closed_form"] for r in soft], "k-", lw=1, label="FoBG closed form: beta (1 - beta) / nu^2")
    for name in ("FoBG", "ZoBG"):
        v = np.array([r[name]["var"] for r in soft])
        ci = np.array([r[name]["var_ci"] for r in soft]).T
        ax[0].errorbar(nu, v, yerr=[v - ci[0], ci[1] - v], fmt="o", color=COLORS[name], label=name + " measured", capsize=3)
    ax[0].set_xlabel("ramp width nu (stiffer to the left)"); ax[0].set_ylabel("variance of one sample"); ax[0].legend(fontsize=7)
    ax[0].set_title("FoBG variance grows like 1 / nu", fontsize=10)
    for n, ls in zip(NS, (":", "--", "-")):
        ax[1].semilogx(nu, [r["FoBG"][f"N{n}"]["coverage"] for r in soft], ls, marker="o", color=COLORS["FoBG"], label=f"FoBG, N={n}")
        ax[1].semilogx(nu, [r["ZoBG"][f"N{n}"]["coverage"] for r in soft], ls, marker="s", color=COLORS["ZoBG"], label=f"ZoBG, N={n}")
    ax[1].axhline(0.95, color="gray", lw=0.8)
    ax[1].set_xlabel("ramp width nu"); ax[1].set_ylabel("coverage of the batch's own 95% interval"); ax[1].legend(fontsize=7, ncol=2)
    ax[1].set_title("Empirical bias: the FoBG interval misses", fontsize=10)
    for n, ls in zip(NS, (":", "--", "-")):
        ax[2].semilogx(nu, [r["FoBG"][f"N{n}"]["all_zero"] for r in soft], "o", color=COLORS["FoBG"])
        ax[2].semilogx(nu, [r["FoBG"][f"N{n}"]["all_zero_closed_form"] for r in soft], ls, color="k", label=f"(1 - beta)^N, N={n}")
    ax[2].set_xlabel("ramp width nu"); ax[2].set_ylabel("P(every sample has zero gradient)"); ax[2].legend(fontsize=7)
    ax[2].set_title("Batches that report gradient 0 with variance 0", fontsize=10)
    fig.suptitle(f"Scalar toy, theta={THETA}, sigma={SIGMA}: f = clip(t/nu + 1/2, 0, 1)", fontsize=10)
    fig.tight_layout()
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, "toy.png"), dpi=130)


if __name__ == "__main__":
    main()
