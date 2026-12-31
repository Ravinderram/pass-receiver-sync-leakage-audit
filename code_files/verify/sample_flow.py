"""verify/sample_flow.py - the sample-flow table, counted from the data.

Nothing here is typed in. Event-stage counts come from work/event_counts.csv
(written by step2), per-match sample counts from the canonical dataset arrays,
and the split from config.py. The script checks that

    training + validation + test == usable samples

for the canonical split and fails if it does not.

Run:  python verify/sample_flow.py
Out:  work/sample_flow.csv, work/sample_flow_by_match.csv
"""

import sys

import vutil
import pandas as pd

import config as C
import provenance as P
from common import load_npz


def per_match_samples():
    rows = []
    for m in C.MATCHES:
        try:
            d = load_npz(f"dataset_{m}")
        except FileNotFoundError:
            raise SystemExit(f"work/dataset_{m}.npz missing: run step5_dataset.py")
        role = ("test" if m in C.TEST_MATCHES else
                "validation" if m == C.VAL_MATCH else
                "fit" if m in C.FIT_MATCHES else "unused")
        rows.append({"match": m, "division": C.MATCHES[m][2], "role": role,
                     "samples": int(len(d["X"]))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    vutil.banner("Sample flow, counted from the arrays")
    run_id = P.canonical_run_id()
    print(f"run id {run_id}\n")

    by_match = per_match_samples()
    ev_path = f"{C.WORK}/event_counts.csv"
    try:
        ev = pd.read_csv(ev_path)
        by_match = by_match.merge(ev, left_on="match", right_on="match_id",
                                  how="left").drop(columns=["match_id"])
    except FileNotFoundError:
        print(f"  {ev_path} missing: rerun step2_passes.py to count event stages")
        ev = None
    try:
        dc = pd.read_csv(f"{C.WORK}/dataset_counts.csv")
        skip_cols = [c for c in dc.columns if c.startswith("skipped_")]
        by_match = by_match.merge(dc[["match_id", "passes_in"] + skip_cols],
                                  left_on="match", right_on="match_id",
                                  how="left").drop(columns=["match_id"])
    except FileNotFoundError:
        pass

    usable = int(by_match["samples"].sum())
    fit = int(by_match.loc[by_match.role == "fit", "samples"].sum())
    val = int(by_match.loc[by_match.role == "validation", "samples"].sum())
    test = int(by_match.loc[by_match.role == "test", "samples"].sum())
    unused = int(by_match.loc[by_match.role == "unused", "samples"].sum())

    stages = []
    if ev is not None:
        for col, label in (("events_all", "all events (incl. Delete)"),
                           ("events_excluding_delete", "events excluding Delete"),
                           ("open_play_passes", "open-play passes"),
                           ("successful_passes", "successfully completed"),
                           ("mapped_teammate_passes", "mapped to passer and teammate")):
            if col in ev.columns:
                stages.append({"stage": label, "count": int(ev[col].sum())})
    stages += [
        {"stage": f"usable samples (lead {C.PREDICT_LEAD_S} s)", "count": usable},
        {"stage": f"training / fit ({', '.join(C.FIT_MATCHES)})", "count": fit},
        {"stage": f"validation ({C.VAL_MATCH})", "count": val},
        {"stage": f"test ({', '.join(C.TEST_MATCHES)})", "count": test},
    ]
    for m in C.TEST_MATCHES:
        stages.append({"stage": f"test {m}",
                       "count": int(by_match.loc[by_match.match == m, "samples"].iloc[0])})
    flow = pd.DataFrame(stages)

    print(by_match.to_string(index=False))
    print()
    print(flow.to_string(index=False))
    ok = fit + val + test + unused == usable and unused == 0
    print(f"\ntraining {fit} + validation {val} + test {test} = {fit + val + test}"
          f"   usable {usable}   -> {'CONSISTENT' if ok else 'MISMATCH'}")

    vutil.save(flow, "sample_flow.csv", run_id, lead_s=C.PREDICT_LEAD_S,
               model_variant="sample_flow")
    vutil.save(by_match, "sample_flow_by_match.csv", run_id,
               lead_s=C.PREDICT_LEAD_S, model_variant="sample_flow")
    if not ok:
        sys.exit(1)
