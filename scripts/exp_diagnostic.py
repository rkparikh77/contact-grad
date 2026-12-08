"""Experiment 4 (own analysis): can cheap statistics of one FoBG batch tell when
the FoBG should not be trusted? Reads results/bias_variance.json.

Label of a setting: FoBG RMSE > ZoBG RMSE at N = 100 (against the quadrature
reference). Scores, each from one batch of 100 FoBG rollouts:
  S1 rel_se         relative empirical standard error of the FoBG
  S2 mode_mismatch  fraction of samples whose contact-mode sequence differs from nominal
  S3 paired_z       z-statistic of FoBG minus same-sample ZoBG
Held-out evaluation: leave one task out, and hold out stiffness values.

Run: python scripts/exp_diagnostic.py   (seconds)
"""
import os

import numpy as np

from common import FIGS, load, save

SCORES = ["rel_se", "mode_mismatch", "paired_z"]
NICE = {"rel_se": "S1 relative std. error", "mode_mismatch": "S2 mode-mismatch fraction", "paired_z": "S3 paired FoBG-ZoBG z"}


def auroc(score, y):
    """P(score of a positive > score of a negative), ties count half."""
    pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - 0.5 * (cnt - 1))[inv]  # mid-ranks (Mann-Whitney), O(n log n)
    return float((rank[y].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bal_acc(pred, y):
    if y.all() or not y.any():
        return np.nan
    return float(0.5 * (pred[y].mean() + (~pred[~y]).mean()))


def fit_threshold(score, y):
    """Threshold (predict 'do not trust' when score > t) maximising balanced accuracy."""
    c = np.unique(score)
    cand = np.concatenate([[c[0] - 1], 0.5 * (c[1:] + c[:-1]), [c[-1] + 1]])
    return float(cand[np.nanargmax([bal_acc(score > t, y) for t in cand])])


def cluster_ci(fn, groups, n=2000, seed=0):
    """Percentile interval, resampling whole (task, model) groups: settings that
    share a simulator are not independent."""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    vals = []
    for _ in range(n):
        idx = np.concatenate([members[j] for j in rng.integers(len(ids), size=len(ids))])
        vals.append(fn(idx))
    vals = np.array(vals, float)
    return np.nanpercentile(vals, [2.5, 97.5], axis=0).tolist()


def main():
    R = [r for r in load("bias_variance.json") if "error" not in r]
    task = np.array([r["task"] for r in R])
    kk = np.array([-1.0 if r["k"] is None else r["k"] for r in R])
    # hop at H = 1000 in the horizon sweep is the default hop simulator: same group
    group = np.array([f"{r['task']}|{r['k']}|{None if r.get('H') == 1000 and r['task'] == 'hop' else r.get('H')}|{r.get('h')}" for r in R])
    n_unique = len({(g, str(r["theta"]), r["sigma"]) for g, r in zip(group, R)})
    y = np.array([r["FoBG"]["N100"]["rmse"] > r["ZoBG"]["N100"]["rmse"] for r in R])
    y2 = np.array([r["FoBG"]["N100"]["rmse"] > 0.5 * abs(r["ref"]) for r in R])
    X = {s: np.array([np.median(r["diag"][s]) for r in R]) for s in SCORES}
    Xb = {s: np.array([r["diag"][s] for r in R]) for s in SCORES}  # per batch (settings, 100)
    out = {"n_settings": len(R), "n_unique_settings": n_unique, "n_groups": len(np.unique(group)), "positive_rate": float(y.mean()),
           "positive_rate_by_task": {t: float(y[task == t].mean()) for t in np.unique(task)},
           "positive_rate_secondary_label": float(y2.mean()), "scores": {}}
    splits = {f"hold out task {t}": (task != t, task == t) for t in np.unique(task)}
    splits["hold out stiffness (fit on k=1e3,1e5; test on compl., 1e2, 1e4)"] = (np.isin(kk, [1e3, 1e5]), ~np.isin(kk, [1e3, 1e5]))
    for s in SCORES:
        o = {"auroc_all": auroc(X[s], y), "auroc_all_ci": cluster_ci(lambda i: auroc(X[s][i], y[i]), group),
             "auroc_secondary_label": auroc(X[s], y2), "splits": {}}
        # reviewer additions. (a) the score of ONE batch of 100, not the median of 100 batches:
        nb = Xb[s].shape[1]
        pb = lambda i: auroc(Xb[s][i].ravel(), np.repeat(y[i], nb))
        o["auroc_per_batch"], o["auroc_per_batch_ci"] = pb(np.arange(len(R))), cluster_ci(pb, group, n=500)
        # (b) score from batches 0-49, FoBG error for the label from batches 50-99, so the
        # score does not share FoBG rollouts with the label (the ZoBG RMSE still uses all).
        fo2 = np.array([np.sqrt(np.mean(np.square(r["fo_batch_abs_err_N100"][nb // 2:]))) for r in R])
        ys = fo2 > np.array([r["ZoBG"]["N100"]["rmse"] for r in R])
        o["auroc_split_half"] = auroc(np.median(Xb[s][:, : nb // 2], 1), ys)
        for name, (tr, te) in splits.items():
            thr = fit_threshold(X[s][tr], y[tr])
            o["splits"][name] = {
                "threshold": thr, "n_test": int(te.sum()), "test_positive_rate": float(y[te].mean()),
                "auroc_test": auroc(X[s][te], y[te]),
                "auroc_test_ci": cluster_ci(lambda i: auroc(X[s][te][i], y[te][i]), group[te]),
                "balanced_acc_test": bal_acc(X[s][te] > thr, y[te]),
                "balanced_acc_test_ci": cluster_ci(lambda i: bal_acc(X[s][te][i] > thr, y[te][i]), group[te]),
                # the same rule applied to single batches rather than the setting's median
                "per_batch_balanced_acc_test": bal_acc((Xb[s][te] > thr).ravel(), np.repeat(y[te], Xb[s].shape[1])),
            }
        out["scores"][s] = o
    for s in ("mode_mismatch", "paired_z"):  # paired difference against S1
        out[f"auroc_{s}_minus_rel_se"] = {
            "all": auroc(X[s], y) - auroc(X["rel_se"], y),
            "ci": cluster_ci(lambda i: auroc(X[s][i], y[i]) - auroc(X["rel_se"][i], y[i]), group)}
    # ---- post hoc (not in PREDICTIONS.md): where does each score fail, and does OR-ing two of them help?
    zbias = np.array([abs(r["FoBG"]["mean_err"]) / max(r["FoBG"]["mean_se"], 1e-300) for r in R])
    biased = (zbias > 5) & y  # FoBG demonstrably biased (strict discontinuity nearby) and worse than ZoBG
    out["post_hoc"] = {"n_biased_settings": int(biased.sum()), "flagged_among_biased": {}, "combined_S1_or_S3": {}}
    for s in SCORES:
        thr = fit_threshold(X[s][~biased], y[~biased])  # fitted without the biased settings
        out["post_hoc"]["flagged_among_biased"][s] = float((X[s][biased] > thr).mean())
    for name, (tr, te) in splits.items():
        t1, t3 = fit_threshold(X["rel_se"][tr], y[tr]), fit_threshold(X["paired_z"][tr], y[tr])
        comb = np.maximum(np.log(X["rel_se"] + 1e-300) - np.log(t1), np.log(X["paired_z"] + 1e-300) - np.log(t3))
        out["post_hoc"]["combined_S1_or_S3"][name] = {
            "auroc_test": auroc(comb[te], y[te]), "auroc_test_ci": cluster_ci(lambda i: auroc(comb[te][i], y[te][i]), group[te]),
            "balanced_acc_test": bal_acc(comb[te] > 0, y[te]),
            "balanced_acc_test_ci": cluster_ci(lambda i: bal_acc(comb[te][i] > 0, y[te][i]), group[te]),
            "flagged_among_biased_test": float((comb[te & biased] > 0).mean()) if (te & biased).any() else None}
    save("diagnostic.json", out)

    print(f"{len(R)} settings ({n_unique} distinct) in {out['n_groups']} simulator groups; FoBG worse than ZoBG at N=100 in {100 * y.mean():.0f}%")
    for s in SCORES:
        o = out["scores"][s]
        print(f"\n{NICE[s]}: AUROC all {o['auroc_all']:.2f} {np.round(o['auroc_all_ci'], 2)}; from one batch {o['auroc_per_batch']:.2f} "
              f"{np.round(o['auroc_per_batch_ci'], 2)}; split half {o['auroc_split_half']:.2f}")
        for name, v in o["splits"].items():
            print(f"   {name}: AUROC {v['auroc_test']:.2f} {np.round(v['auroc_test_ci'], 2)}  bal.acc {v['balanced_acc_test']:.2f} "
                  f"{np.round(v['balanced_acc_test_ci'], 2)}  per-batch bal.acc {v['per_batch_balanced_acc_test']:.2f} (n={v['n_test']}, thr={v['threshold']:.3g})")

    ph = out["post_hoc"]
    print(f"\npost hoc: {ph['n_biased_settings']} settings where the FoBG is demonstrably biased; flagged by "
          + ", ".join(f"{NICE[s][:2]} {100 * v:.0f}%" for s, v in ph["flagged_among_biased"].items()))
    for name, v in ph["combined_S1_or_S3"].items():
        print(f"   S1 or S3, {name}: AUROC {v['auroc_test']:.2f} {np.round(v['auroc_test_ci'], 2)}  bal.acc {v['balanced_acc_test']:.2f} "
              f"{np.round(v['balanced_acc_test_ci'], 2)}  flags biased: {v['flagged_among_biased_test']}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ratio = np.array([r["FoBG"]["N100"]["rmse"] / r["ZoBG"]["N100"]["rmse"] for r in R])
    cols = {"throw": "#c0392b", "push": "#2c6fbb", "hop": "#2e8b57"}
    for a, s in zip(ax, SCORES):
        for t in cols:
            m = task == t
            a.loglog(np.maximum(X[s][m], 1e-4), ratio[m], "o", ms=4, alpha=0.6, color=cols[t], label=t)
        a.axhline(1, color="gray", lw=0.8)
        a.set_xlabel(NICE[s] + " (median over batches of 100)")
        a.set_ylabel("FoBG RMSE / ZoBG RMSE at N=100")
        a.set_title(f"AUROC {out['scores'][s]['auroc_all']:.2f}", fontsize=10)
    ax[0].legend(fontsize=8)
    fig.suptitle("Above the line the first-order gradient is the worse estimator. One point per setting. Simulation only.", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "diagnostic.png"), dpi=130)


if __name__ == "__main__":
    main()
