"""verify/section8_results.py - every Section VIII number, from the exported predictions.

This script trains nothing. It reads work/metrics_predictions_<run_id>.csv, the
file step23 wrote for the CURRENT configuration (the run id is recomputed and
must match), and derives every result-section quantity from it:

  canonical_metrics_summary.csv  top-1/2/3/5, MRR, mean rank, Brier, ECE,
                                 pair-level ROC-AUC and AP, per model, per test
                                 match and pooled. The canonical model appears
                                 per seed and as mean_over_seeds (the headline);
                                 the seed ensemble and each baseline are separate
                                 labelled rows.
  per_position_metrics.csv       support, precision, recall, F1 per RECEIVING
                                 POSITION CATEGORY, plus macro and weighted means
  paired_tests.csv               McNemar, canonical model vs gradient boosting
                                 (the strongest baseline) and vs nearest teammate,
                                 on exactly the same passes, with the 2x2 table
  strata_metrics.csv             accuracy by passing-lane crowding and distance

Definitions are in metrics_lib.py. ROC-AUC and AP are descriptive: each pass has
exactly one positive candidate and candidates of one pass are not independent.
Per-position metrics evaluate position categories, not receiver identity.

Run:  python verify/section8_results.py [--allow-stale]
"""

import vutil
import numpy as np
import pandas as pd

import config as C
import metrics_lib as M
from common import load_npz

K = C.N_TEAMMATES
GBM = "baseline:gradient boosting"
NEAREST = "baseline:nearest teammate"


def arrays(df):
    prob = df[[f"prob_{j}" for j in range(K)]].to_numpy(float)
    score = df[[f"score_{j}" for j in range(K)]].to_numpy(float)
    present = df[[f"present_{j}" for j in range(K)]].to_numpy(int).astype(bool)
    y = df["true_receiver"].to_numpy(int)
    return prob, score, present, y


def metrics_for(df):
    prob, score, present, y = arrays(df)
    probabilistic = np.isfinite(prob).all()
    base = np.where(np.isfinite(score), score, -np.inf)
    out = {"n": len(y)}
    out.update(M.ranking_metrics(base, y))
    out["top1_ci95"] = M.binomial_ci95(out["top1"], len(y))
    if probabilistic:
        out["brier"] = M.brier(prob, y)
        out["ece"] = M.ece(prob, y)
        out["roc_auc_pairs"], out["ap_pairs"] = M.pair_auc_ap(prob, y, present)
    else:
        out["brier"] = out["ece"] = np.nan
        s = np.where(present, score, np.nan)
        s = np.where(np.isfinite(s), s, np.nanmin(s) - 1)
        out["roc_auc_pairs"], out["ap_pairs"] = M.pair_auc_ap(s, y, present)
    return out


def check_alignment(pred):
    """Predictions must line up with the arrays they claim to come from."""
    for m in C.TEST_MATCHES:
        d = load_npz(f"dataset_{m}")
        sub = pred[(pred.test_match == m) & (pred.model_variant == "canonical")]
        idx = sub["sample_idx"].to_numpy(int)
        if (d["pass_row"][idx] != sub["pass_row"].to_numpy(int)).any() or \
                (d["y"][idx] != sub["true_receiver"].to_numpy(int)).any():
            raise SystemExit(f"{m}: prediction rows do not match work/dataset_{m}.npz")
    print("alignment: every prediction row matches its sample (pass_row and label)\n")


def summary(pred):
    rows = []
    matches = list(C.TEST_MATCHES) + ["pooled"]
    for variant, g in pred.groupby("model_variant", sort=False):
        for m in matches:
            gm = g if m == "pooled" else g[g.test_match == m]
            if variant == "canonical":
                per_seed = []
                for seed, gs in gm.groupby("seed"):
                    r = {"model": variant, "aggregation": "seed", "seed": int(seed),
                         "match": m, **metrics_for(gs)}
                    rows.append(r)
                    per_seed.append(r)
                agg = {"model": variant, "aggregation": "mean_over_seeds",
                       "seed": -1, "match": m, "n": per_seed[0]["n"],
                       "n_seeds": len(per_seed)}
                for key in ("top1", "top2", "top3", "top5", "mrr", "mean_rank",
                            "brier", "ece", "roc_auc_pairs", "ap_pairs"):
                    mean, sd, lo, hi = M.mean_sd_ci([r[key] for r in per_seed])
                    agg[key], agg[f"{key}_sd"] = mean, sd
                    if key == "top1":
                        agg["top1_seed_ci_lo"], agg["top1_seed_ci_hi"] = lo, hi
                agg["top1_ci95"] = M.binomial_ci95(agg["top1"], agg["n"])
                rows.append(agg)
            else:
                rows.append({"model": variant, "aggregation": "single", "seed": -1,
                             "match": m, **metrics_for(gm)})
    df = pd.DataFrame(rows)
    front = ["model", "aggregation", "seed", "match", "n", "n_seeds", "top1",
             "top1_sd", "top1_ci95", "top2", "top3", "top5", "mrr", "mean_rank",
             "brier", "ece", "roc_auc_pairs", "ap_pairs"]
    return df[[c for c in front if c in df.columns] +
              [c for c in df.columns if c not in front]]


def positions(pred):
    out = []
    matches = list(C.TEST_MATCHES) + ["pooled"]
    for variant in ("canonical", "canonical_seed_ensemble", GBM):
        g = pred[pred.model_variant == variant]
        for m in matches:
            gm = g if m == "pooled" else g[g.test_match == m]
            seeds = sorted(gm["seed"].unique())
            per = []
            for seed in seeds:
                gs = gm[gm.seed == seed]
                tab, dropped = M.per_position(gs["true_position"].astype(str),
                                              gs["pred_position"].astype(str))
                if tab.empty:
                    continue
                tab.insert(0, "dropped_unknown_position", dropped)
                tab.insert(0, "aggregation", "seed" if variant == "canonical" else "single")
                tab.insert(0, "seed", int(seed))
                tab.insert(0, "match", m)
                tab.insert(0, "model", variant)
                out.append(tab)
                per.append(tab)
            if variant == "canonical" and len(per) > 1:
                cat = pd.concat(per)
                mean = cat.groupby("position", as_index=False).agg(
                    support=("support", "first"), predicted=("predicted", "mean"),
                    precision=("precision", "mean"), recall=("recall", "mean"),
                    f1=("f1", "mean"), f1_sd=("f1", "std"))
                mean.insert(0, "dropped_unknown_position", cat["dropped_unknown_position"].iloc[0])
                mean.insert(0, "aggregation", "mean_over_seeds")
                mean.insert(0, "seed", -1)
                mean.insert(0, "match", m)
                mean.insert(0, "model", variant)
                out.append(mean)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def paired(pred):
    rows = []
    matches = list(C.TEST_MATCHES) + ["pooled"]
    for baseline in (GBM, NEAREST):
        base = pred[pred.model_variant == baseline].set_index(["test_match", "pass_row"])
        for variant in ("canonical", "canonical_seed_ensemble"):
            g = pred[pred.model_variant == variant]
            for seed, gs in g.groupby("seed"):
                for m in matches:
                    gm = gs if m == "pooled" else gs[gs.test_match == m]
                    key = list(zip(gm.test_match, gm.pass_row))
                    b = base.loc[key]
                    r = M.mcnemar(gm["hit_top1"].to_numpy(bool),
                                  b["hit_top1"].to_numpy(bool))
                    rows.append({"model": variant, "seed": int(seed),
                                 "baseline": baseline, "match": m,
                                 "model_top1": float(gm["hit_top1"].mean()),
                                 "baseline_top1": float(b["hit_top1"].mean()), **r})
    return pd.DataFrame(rows)


def strata(pred):
    """Accuracy by lane crowding and true pass distance, canonical model."""
    out = []
    for m in C.TEST_MATCHES:
        d = load_npz(f"dataset_{m}")
        X, y = d["X"], d["y"]
        last = X[:, -1]
        passer = last[:, 0, :2]
        mates = last[:, 1:1 + K]
        opp = last[:, 1 + K:C.N_OBJECTS - 1]
        truedist = np.linalg.norm(mates[np.arange(len(y)), y, :2] - passer, axis=1)
        lane = np.zeros(len(y), dtype=int)
        for i in range(len(y)):
            v = mates[i, y[i], :2] - passer[i]
            L = np.linalg.norm(v) + 1e-9
            u = v / L
            o = opp[i][opp[i][:, C.IDX_PRESENT] > .5][:, :2] - passer[i]
            along = o @ u
            across = np.abs(o[:, 0] * u[1] - o[:, 1] * u[0])
            lane[i] = int(((along > 0) & (along < L) & (across < 3)).sum())
        groups = [("0 in lane", lane == 0), ("1 in lane", lane == 1),
                  ("2+ in lane", lane >= 2), ("<10 m", truedist < 10),
                  ("10-20 m", (truedist >= 10) & (truedist < 20)),
                  ("20-30 m", (truedist >= 20) & (truedist < 30)),
                  (">30 m", truedist >= 30)]
        for variant in ("canonical", "canonical_seed_ensemble", NEAREST):
            g = pred[(pred.model_variant == variant) & (pred.test_match == m)]
            for seed, gs in g.groupby("seed"):
                hit = np.zeros(len(y), bool)
                hit[gs["sample_idx"].to_numpy(int)] = gs["hit_top1"].to_numpy(bool)
                for lab, mask in groups:
                    if mask.sum() == 0:
                        continue
                    a = float(hit[mask].mean())
                    out.append({"model": variant, "seed": int(seed), "match": m,
                                "stratum": lab, "n": int(mask.sum()),
                                "accuracy": a,
                                "ci95": M.binomial_ci95(a, int(mask.sum()))})
    return pd.DataFrame(out)


if __name__ == "__main__":
    vutil.banner("Section VIII - every number from the canonical predictions")
    run_id, pred = vutil.canonical_predictions()
    print(f"run id {run_id}   variants: {sorted(pred.model_variant.unique())}\n")
    check_alignment(pred)

    summ = summary(pred)
    vutil.save(summ, "canonical_metrics_summary.csv", run_id, lead_s=C.PREDICT_LEAD_S)
    pos = positions(pred)
    vutil.save(pos, "per_position_metrics.csv", run_id, lead_s=C.PREDICT_LEAD_S)
    tests = paired(pred)
    vutil.save(tests, "paired_tests.csv", run_id, lead_s=C.PREDICT_LEAD_S)
    st = strata(pred)
    vutil.save(st, "strata_metrics.csv", run_id, lead_s=C.PREDICT_LEAD_S)

    show = ["model", "aggregation", "match", "n", "top1", "top1_sd", "top3",
            "top5", "mrr", "mean_rank", "brier", "ece", "roc_auc_pairs", "ap_pairs"]
    head = summ[summ.aggregation.isin(["mean_over_seeds", "single"])]
    print("\n" + head[show].round(3).to_string(index=False))

    print("\nMcNemar, canonical model vs gradient boosting (same passes):")
    t = tests[(tests.baseline == GBM)]
    print(t[["model", "seed", "match", "model_top1", "baseline_top1", "model_only",
             "baseline_only", "chi2_cc", "p_chi2_cc", "p_exact_binomial"]]
          .round(4).to_string(index=False))
    worst = t[t.model == "canonical"].groupby("match")["p_exact_binomial"].max()
    print("\nlargest exact p across seeds: "
          + ", ".join(f"{m} {p:.2e}" for m, p in worst.items()))

    try:
        from step31_paper_figures import figure_a_topk
        figure_a_topk()
    except Exception as exc:
        print(f"(figure A not drawn: {exc})")
    print("\nPer-position metrics evaluate receiving-position CATEGORIES (teamsheet")
    print("position of the true and predicted receiver), not receiver identity.")
