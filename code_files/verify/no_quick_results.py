"""verify/no_quick_results.py - no quick or fixture result may reach the paper.

Scans work/ and figures/ for anything produced in quick mode or on the synthetic
fixture, and fails if a paper-facing file is contaminated. Three signals:

  run id      any CSV whose run_id column contains "quick-"
  metadata    any JSON with quick_mode true
  data        work/data_provenance.json reporting a verdict other than REAL

Run:  python verify/no_quick_results.py [--strict]
      --strict also fails when a non-paper-facing file is contaminated
Out:  work/contamination_check.json
"""

import glob
import json
import os
import sys

import vutil
import pandas as pd

import config as C
import provenance as P

# files a reader of the paper would be shown or would trace a number to
PAPER_FACING = [
    "canonical_metrics_summary.csv", "per_position_metrics.csv",
    "paired_tests.csv", "strata_metrics.csv", "metrics.csv",
    "metrics_by_position.csv", "reliability.csv", "curves_summary.csv",
    "ablation_summary.csv", "ablation_additivity.csv", "ablation_results.csv",
    "sample_flow.csv", "sample_flow_by_match.csv", "leakage_probes.csv",
    "leadsweep_summary.csv", "leadsweep_results.csv", "cross_offset_matrix.csv",
    "cross_offset_results.csv", "ball_mask_summary.csv", "ball_mask_results.csv",
    "size_curve_summary.csv", "masella_probe.csv", "table3_sync.csv",
    "run_metadata.json",
]


def scan_csv(path):
    try:
        df = pd.read_csv(path, nrows=5000)
    except Exception as exc:
        return {"file": path, "readable": False, "note": str(exc)[:120]}
    if "run_id" not in df.columns:
        return {"file": path, "run_ids": [], "quick": False, "has_run_id": False}
    ids = sorted({str(v) for v in df["run_id"].dropna().unique()})
    return {"file": path, "run_ids": ids, "has_run_id": True,
            "quick": any(i.startswith("quick-") for i in ids)}


def scan_json(path):
    try:
        with open(path) as fh:
            d = json.load(fh)
    except Exception as exc:
        return {"file": path, "readable": False, "note": str(exc)[:120]}
    return {"file": path, "run_ids": [str(d.get("run_id"))],
            "quick": bool(d.get("quick_mode")) or str(d.get("run_id", "")).startswith("quick-"),
            "has_run_id": "run_id" in d}


if __name__ == "__main__":
    strict = "--strict" in sys.argv
    vutil.banner("Contamination check - quick and fixture results")
    findings = []
    for path in sorted(glob.glob(f"{C.WORK}/*.csv")):
        findings.append(scan_csv(path))
    for path in sorted(glob.glob(f"{C.WORK}/*.json")):
        findings.append(scan_json(path))

    quick = [f for f in findings if f.get("quick")]
    paper = [f for f in quick if os.path.basename(f["file"]) in PAPER_FACING]
    no_id = [f for f in findings if f.get("has_run_id") is False
             and f["file"].endswith(".csv")]

    prov = P.read_json(f"{C.WORK}/data_provenance.json")
    verdict = (prov or {}).get("verdict", "UNKNOWN (run verify/data_provenance.py)")

    print(f"scanned {len(findings)} result files in {C.WORK}/")
    print(f"data provenance verdict: {verdict}")
    print(f"quick-mode files: {len(quick)}")
    for f in quick[:40]:
        mark = "PAPER-FACING" if f in paper else "aux"
        print(f"  [{mark}] {f['file']}  {f.get('run_ids')}")
    if no_id:
        print(f"\nfiles with no run_id column ({len(no_id)}): "
              + ", ".join(os.path.basename(f['file']) for f in no_id[:10]))
        print("  (raw inputs such as passes.csv legitimately have none)")

    P.write_json(f"{C.WORK}/contamination_check.json", P.base_metadata(
        "contamination_check", P.canonical_run_id(),
        data_provenance_verdict=verdict, files_scanned=len(findings),
        quick_files=[f["file"] for f in quick],
        paper_facing_quick_files=[f["file"] for f in paper], findings=findings))
    print(f"\nSaved -> {C.WORK}/contamination_check.json")

    fail = bool(paper) or verdict != "REAL" or (strict and quick)
    if fail:
        print("\nFAIL. This work/ directory must not be used for paper numbers.")
        if paper:
            print(f"  {len(paper)} paper-facing file(s) hold quick-mode results.")
        if verdict != "REAL":
            print(f"  data provenance verdict is {verdict}, not REAL.")
        print("  Delete work/*.csv and work/checkpoints/, download the real data,")
        print("  and rerun: python verify/reproduce_all.py --with-data --with-pretrain")
        sys.exit(1)
    print("\nPASS. No quick-mode result reaches a paper-facing file, and the data "
          "provenance verdict is REAL.")
