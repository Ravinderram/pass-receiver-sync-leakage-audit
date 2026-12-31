"""Shared helpers for the verification scripts.

Every verify script starts with `import vutil` so the project root is importable
and it can find the canonical outputs for the CURRENT configuration.
"""

import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)          # every path in config is relative to the project root

import pandas as pd  # noqa: E402

import config as C  # noqa: E402
import provenance as P  # noqa: E402


def allow_stale():
    return "--allow-stale" in sys.argv


def canonical_predictions(required=True):
    """(run_id, DataFrame) of the per-pass predictions for the current config.

    The run id is recomputed from config.py, the canonical arrays and the
    pretrained encoder. If no prediction file carries that id, the canonical run
    has not been produced for this configuration and nothing may be reported.
    """
    run_id = P.canonical_run_id()
    path = f"{C.WORK}/metrics_predictions_{run_id}.csv"
    if not os.path.isfile(path):
        others = sorted(glob.glob(f"{C.WORK}/metrics_predictions_*.csv"))
        if allow_stale() and others:
            path = others[-1]
            print(f"  WARNING --allow-stale: using {path}, which does NOT match "
                  f"the current run id {run_id}")
        elif required:
            hint = (f" Found files for other runs: {[os.path.basename(o) for o in others]}."
                    if others else "")
            raise SystemExit(f"no predictions for run id {run_id}. Run "
                             f"step23_canonical.py first.{hint}")
        else:
            return run_id, None
    df = pd.read_csv(path)
    P.check_run_id(df, run_id, os.path.basename(path), allow_stale())
    meta = P.read_json(f"{C.WORK}/run_metadata_{run_id}.json")
    if meta and meta.get("predictions_sha") and not allow_stale():
        sha = P.hash_file(path, n=16)
        if sha != meta["predictions_sha"]:
            raise SystemExit(f"{path} was modified after step23 wrote it "
                             f"(sha {sha} != {meta['predictions_sha']}).")
    return run_id, df


def save(df, name, run_id, **stamp_kw):
    out = f"{C.WORK}/{name}"
    P.stamp(df, run_id, **stamp_kw).to_csv(out, index=False)
    print(f"Saved -> {out}")
    return out


def banner(text):
    print("=" * 70)
    print(text)
    print("=" * 70)
