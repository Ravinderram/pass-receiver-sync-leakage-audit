"""verify/table4_ablation.py - the ablation table, with correct bookkeeping.

Reads work/ablation_results.csv (and ablation_results_robust.csv if present) and
computes everything from the raw per-seed rows. Nothing is typed in.

Per setting
  gain_pp         mean over test matches of (setting mean - plain mean), in points
  paired_sd_pp    sd over seeds of the paired difference (same seed, averaged over
                  test matches), the relevant noise for a gain
  ci95            t-interval of the gain over seeds
  clears_2sd      |gain| > 2 x paired sd (the manuscript's own standard)
  sign_consistent the paired difference has the same sign for every seed

Bookkeeping
  * only settings of kind "individual" are counted as interventions
  * composites ("+ both mirror", "everything") are never added to a sum
  * for every composite: observed gain vs the SUM OF ITS OWN INDIVIDUAL
    COMPONENTS, difference reported as the interaction
  * the decomposition that treats "+ both mirror" as one unit is reported as a
    second, clearly labelled, non-overlapping decomposition of "everything"

Run:  python verify/table4_ablation.py [--robust] [--allow-stale]
Out:  work/ablation_summary.csv, work/ablation_additivity.csv
"""

import os
import sys

import vutil
import numpy as np
import pandas as pd

import config as C
import metrics_lib as M
import provenance as P
from step12_ablation import COMPONENTS, KIND, SETTINGS


def _sign_consistent(paired):
    """True unless the paired differences include both a positive and a negative.

    Exact zeros are not a sign change: with few seeds a factor can leave the
    predictions untouched, and calling that "the sign changes" would overstate
    the instability.
    """
    v = np.asarray(paired, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return True
    return not ((v > 0).any() and (v < 0).any())


def gains(a):
    base = a[a.setting == "plain"]
    if base.empty:
        raise SystemExit("no 'plain' reference rows")
    rows = []
    for name, _, _ in SETTINGS:
        sub = a[a.setting == name]
        if sub.empty or name == "plain":
            continue
        common = sorted(set(sub.seed) & set(base.seed))
        paired = []
        for s in common:
            d = (sub[sub.seed == s].groupby("test_match").top1.mean()
                 - base[base.seed == s].groupby("test_match").top1.mean()).mean()
            paired.append(d * 100)
        unpaired = (sub.groupby("test_match").top1.mean()
                    - base.groupby("test_match").top1.mean()).mean() * 100
        mean, sd, lo, hi = M.mean_sd_ci(paired)
        setting_sd = (sub.groupby("test_match").top1.std(ddof=1).mean() * 100
                      if sub.seed.nunique() > 1 else np.nan)
        rows.append({
            "setting": name, "kind": KIND[name],
            "components": "+".join(COMPONENTS[name]),
            "n_seeds": len(common), "gain_pp": mean,
            "gain_unpaired_pp": unpaired, "paired_sd_pp": sd,
            "setting_seed_sd_pp": setting_sd, "ci95_lo_pp": lo, "ci95_hi_pp": hi,
            "clears_2sd": bool(np.isfinite(sd) and abs(mean) > 2 * sd),
            "ci_excludes_zero": bool(np.isfinite(lo) and (lo > 0 or hi < 0)),
            "sign_consistent": _sign_consistent(paired),
        })
    return pd.DataFrame(rows)


def additivity(g):
    ind = g[g.kind == "individual"].set_index("components")
    rows = []
    for name, kind, comps in SETTINGS:
        if kind != "composite" or name not in set(g.setting):
            continue
        obs = float(g.loc[g.setting == name, "gain_pp"].iloc[0])
        missing = [c for c in comps if c not in ind.index]
        add = float(sum(ind.loc[c, "gain_pp"] for c in comps if c in ind.index))
        rows.append({"composite": name, "decomposition": "individual factors",
                     "parts": " + ".join(comps), "observed_gain_pp": obs,
                     "additive_prediction_pp": add, "interaction_pp": obs - add,
                     "missing_parts": ",".join(missing)})
    if "everything" in set(g.setting) and "+ both mirror" in set(g.setting):
        both = float(g.loc[g.setting == "+ both mirror", "gain_pp"].iloc[0])
        rest = [c for c in COMPONENTS["everything"] if c not in ("mirror_train", "tta")]
        add = both + float(sum(ind.loc[c, "gain_pp"] for c in rest if c in ind.index))
        obs = float(g.loc[g.setting == "everything", "gain_pp"].iloc[0])
        rows.append({"composite": "everything",
                     "decomposition": "'+ both mirror' as one unit",
                     "parts": " + ".join(["both_mirror"] + rest),
                     "observed_gain_pp": obs, "additive_prediction_pp": add,
                     "interaction_pp": obs - add,
                     "missing_parts": ",".join(c for c in rest if c not in ind.index)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    robust = "--robust" in sys.argv
    name = f"ablation_results{'_robust' if robust else ''}.csv"
    path = f"{C.WORK}/{name}"
    if not os.path.isfile(path):
        sys.exit(f"{path} not found: run step12_ablation.py{' --robust' if robust else ''}")
    vutil.banner(f"Ablation bookkeeping ({name})")
    run_id = P.canonical_run_id()
    a = pd.read_csv(path)
    P.check_run_id(a, run_id, name, vutil.allow_stale())

    g = gains(a)
    add = additivity(g)
    suffix = "_robust" if robust else ""
    vutil.save(g, f"ablation_summary{suffix}.csv", run_id, lead_s=C.PREDICT_LEAD_S,
               model_variant="ablation_summary")
    vutil.save(add, f"ablation_additivity{suffix}.csv", run_id,
               lead_s=C.PREDICT_LEAD_S, model_variant="ablation_additivity")

    print(f"\n{'setting':18s}{'kind':12s}{'seeds':>6}{'gain':>8}{'paired sd':>11}"
          f"{'95% CI':>18}  verdict")
    for _, r in g.iterrows():
        verdict = ("clears 2 sd" if r.clears_2sd else "within noise")
        if r.n_seeds > 1 and not r.sign_consistent:
            verdict += ", sign changes across seeds"
        print(f"{r.setting:18s}{r.kind:12s}{r.n_seeds:6d}{r.gain_pp:+8.1f}"
              f"{r.paired_sd_pp:11.1f}   [{r.ci95_lo_pp:+5.1f}, {r.ci95_hi_pp:+5.1f}]  {verdict}")

    ind = g[g.kind == "individual"]
    k = int(ind.clears_2sd.sum())
    print(f"\nindividual interventions: {len(ind)}; clearing 2 x paired sd: {k} "
          f"({', '.join(ind[ind.clears_2sd].setting) or 'none'})")
    print("composites are not counted as interventions.\n")
    for _, r in add.iterrows():
        print(f"{r.composite} [{r.decomposition}]: observed {r.observed_gain_pp:+.1f} pp, "
              f"sum of parts {r.additive_prediction_pp:+.1f} pp "
              f"({r.parts}), interaction {r.interaction_pp:+.1f} pp")
    print("\nAn interaction is a finding about how factors combine, not an")
    print("arithmetic error. With few seeds its sign may not be stable either.")
