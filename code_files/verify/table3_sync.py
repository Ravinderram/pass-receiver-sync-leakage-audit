"""verify/table3_sync.py — Table III and the heterogeneity test.

Every number in Section V of the paper is produced here, from
work/databallpy_comparison.csv, so a reader can check it rather than trust it.

The heterogeneity test is the one the reviewer caught us on. The original
caption compared a standard deviation (0.036) against a 95% confidence
half-width (0.037) and concluded the spread was sampling noise. Those are
different quantities and differ by a factor of 1.96. The correct test is a
chi-square against a single common rate, and it rejects.

Run:  python verify/table3_sync.py
"""

import os
import sys

import vutil
import pandas as pd
from scipy import stats

import config as C
import provenance as P

CSV = f"{C.WORK}/databallpy_comparison.csv"


def load():
    if not os.path.isfile(CSV):
        sys.exit(f"{CSV} not found — run step20_databallpy.py first")
    df = pd.read_csv(CSV)
    if "match" not in df.columns:
        sys.exit("this CSV predates the multi-match version of step20; rerun it")
    if "run_id" in df.columns:
        P.check_run_id(df, P.canonical_run_id(), os.path.basename(CSV),
                       vutil.allow_stale())
    return df


def heterogeneity(p, n):
    """Chi-square against one common rate, plus I-squared.

    p : per-match probe accuracy
    n : per-match number of passes
    """
    pooled = float((p * n).sum() / n.sum())
    chi2 = float((((p - pooled) ** 2) / (pooled * (1 - pooled) / n)).sum())
    df = len(p) - 1
    pval = float(1 - stats.chi2.cdf(chi2, df))
    i2 = max(0.0, (chi2 - df) / chi2) * 100 if chi2 > 0 else 0.0
    return pooled, chi2, df, pval, i2


if __name__ == "__main__":
    vutil.banner("Table III - probe accuracy by frame choice")
    run_id = P.canonical_run_id()
    df = load()
    piv = df.pivot_table(index="match", columns="pipeline",
                         values="ball_direction_probe")
    npiv = df.pivot_table(index="match", columns="pipeline", values="n")
    order = [c for c in ("ours, 0.4s lead", "ours, at our sync frame",
                         "DataBallPy") if c in piv.columns]

    print("TABLE III  — ball-direction probe by frame choice\n")
    print(piv[order].round(3).to_string())

    if "DataBallPy" in piv.columns:
        p = piv["DataBallPy"].to_numpy()
        n = npiv["DataBallPy"].to_numpy()
        pooled, chi2, dfree, pval, i2 = heterogeneity(p, n)
        print(f"\npooled rate      {pooled:.3f}")
        print(f"observed sd      {p.std(ddof=1):.3f}")
        print(f"chi-square       {chi2:.1f} on {dfree} d.f.")
        print(f"p                {pval:.5f}")
        print(f"I-squared        {i2:.0f}%")
        verdict = ("heterogeneity present: the magnitude varies by match"
                   if pval < 0.05 else
                   "consistent with a single common rate")
        print(f"\n-> {verdict}")
        print("   Direction is consistent in every match either way; it is the")
        print("   magnitude that the test speaks to.")

    for col in order:
        if col in piv.columns:
            v = piv[col]
            print(f"\n{col}:  mean {v.mean():.3f}   range {v.min():.3f}-{v.max():.3f}")

    out = piv[order].reset_index()
    if "DataBallPy" in piv.columns:
        p = piv["DataBallPy"].to_numpy()
        n = npiv["DataBallPy"].to_numpy()
        pooled, chi2, dfree, pval, i2 = heterogeneity(p, n)
        out.attrs = {}
        het = pd.DataFrame([{"statistic": "pooled_rate", "value": pooled},
                            {"statistic": "observed_sd", "value": float(p.std(ddof=1))},
                            {"statistic": "chi2", "value": chi2},
                            {"statistic": "df", "value": dfree},
                            {"statistic": "p_value", "value": pval},
                            {"statistic": "i_squared_pct", "value": i2}])
        vutil.save(het, "table3_heterogeneity.csv", run_id,
                   model_variant="sync_comparison")
    vutil.save(out, "table3_sync.csv", run_id, model_variant="sync_comparison")
    print("\nThese probe accuracies show a shortcut is AVAILABLE at each pipeline's")
    print("emitted frames. They are not a measurement of the synchronisation offset")
    print("against ground truth, which this dataset does not provide.")
