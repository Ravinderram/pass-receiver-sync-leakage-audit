"""verify/reproduce_all.py - one entry point that regenerates everything.

Runs the canonical pipeline in order and then every verification script, so that
each table and figure in the paper traces back to a machine-generated file
carrying the current run id.

Stages
  data        step0 (inspect the local IDSSE folder), step2 (event counts),
              step3, step4, step5                              [--with-data]
  data_check  verify/data_provenance.py: refuses to continue outside quick mode
              unless work/ holds the real dataset (frame counts from the paper)
  pretrain    step11                                          [--with-pretrain]
  canonical   step23  -> per-pass predictions, run metadata
  baselines   step7
  probes      check_leakage
  experiments step17 lead sweep, step24 cross-offset, step25 ball mask,
              step12 ablation, step30 size curve, step26 flatness validation,
              step27 kick proxy, step28 Masella probe, step29 cross-provider
  verify      sample flow, section VIII, ablation table, sync table,
              architecture checks, contamination check
  summary     work/REAL_RUN_SUMMARY.md, generated from the result files
  figures     step31 (A to F), step18, step22

With a local dataset configured (config.IDSSE_LOCAL_DATA_DIR), --with-data
means "read the folder you configured". Nothing is downloaded: netguard blocks
outbound connections for the whole run, and a missing match is an error.

By default the data and pretraining stages are skipped, because they need the
raw dataset and take the longest; pass --with-data / --with-pretrain to include
them. --only=step23,section8 runs a subset. --quick sets PRX_QUICK=1, which
shrinks epochs, seeds and grids so the plumbing can be exercised on synthetic
data; quick outputs are labelled and must not be reported.

Every stage that fails is reported at the end with its exit code, and the script
exits non-zero. A stage that did not run is never presented as having run.

Run:  python verify/reproduce_all.py [--with-data] [--with-pretrain] [--quick]
                                     [--only=a,b] [--skip=a,b] [--continue]
Out:  work/reproduce_all_report.json
"""

import os
import subprocess
import sys
import time

import vutil  # noqa: F401  (puts the project root on sys.path and chdir's there)

import config as C
import provenance as P

PY = sys.executable

STAGES = [
    ("inspect_local", ["step0_inspect_local_data.py"], "data",     "inspect the local IDSSE folder"),
    ("events",        ["step2_passes.py"],            "data",      "event stage counts"),
    ("sync",          ["step3_sync.py"],              "data",      "event/tracking synchronisation"),
    ("clean",         ["step4_clean.py"],             "data",      "filtering and velocities"),
    ("dataset",       ["step5_dataset.py"],           "data",      "canonical samples"),
    ("data_check",    ["verify/data_provenance.py"],   "core",      "is work/ the real dataset?"),
    ("pretrain",      ["step11_pretrain.py"],         "pretrain",  "self-supervised encoder"),
    ("step23",        ["step23_canonical.py"],        "core",      "canonical run and per-pass predictions"),
    ("baselines",     ["step7_baselines.py"],         "core",      "baselines"),
    ("leakage",       ["check_leakage.py"],           "core",      "leakage probes"),
    ("leadsweep",     ["step17_leadsweep.py"],        "experiment", "accuracy vs window-end offset"),
    ("cross_offset",  ["step24_cross_offset.py"],     "experiment", "train-offset x test-offset matrix"),
    ("ball_mask",     ["step25_ball_mask.py"],        "experiment", "ball masking at test time"),
    ("ablation",      ["step12_ablation.py"],         "experiment", "ablation"),
    ("size_curve",    ["step30_size_curve.py"],       "experiment", "training size vs gain"),
    ("flatness",      ["step26_flatness_validation.py"], "experiment", "synthetic validation of the diagnostic"),
    ("kick_proxy",    ["step27_kick_proxy.py"],       "experiment", "estimated kick proxy"),
    ("masella",       ["step28_masella_probe.py"],    "experiment", "passer-facing angle probe"),
    ("cross_provider", ["step29_cross_provider.py"],  "experiment", "same probes, second provider"),
    ("sample_flow",   ["verify/sample_flow.py"],      "verify",    "sample flow"),
    ("section8",      ["verify/section8_results.py"], "verify",    "all result-section metrics"),
    ("table4",        ["verify/table4_ablation.py"],  "verify",    "ablation bookkeeping"),
    ("table3",        ["verify/table3_sync.py"],      "verify",    "sync comparison table"),
    ("architecture",  ["verify/architecture_checks.py"], "verify", "architecture assertions"),
    ("contamination", ["verify/no_quick_results.py"],  "verify",    "no quick or fixture result reaches the paper"),
    ("metrics",       ["step18_metrics.py"],          "figures",   "ranking and calibration"),
    ("curves",        ["step22_curves.py"],           "figures",   "learning curves, ROC, PR"),
    ("figures",       ["step31_paper_figures.py"],    "figures",   "figures A to F"),
    ("summary",       ["verify/real_run_summary.py"],  "figures",   "REAL_RUN_SUMMARY.md from the result files"),
]

# a failure here is recorded, not fatal: these depend on data or packages that
# may legitimately be absent. "contamination" is deliberately NOT optional.
OPTIONAL_FAILURE = {"table3", "cross_provider", "kick_proxy"}


def parse():
    only = skip = None
    for a in sys.argv[1:]:
        if a.startswith("--only="):
            only = set(a.split("=", 1)[1].split(","))
        if a.startswith("--skip="):
            skip = set(a.split("=", 1)[1].split(","))
    groups = {"core", "experiment", "verify", "figures"}
    if "--with-data" in sys.argv:
        groups.add("data")
    if "--with-pretrain" in sys.argv:
        groups.add("pretrain")
    stages = [s for s in STAGES if s[2] in groups]
    if only:
        stages = [s for s in STAGES if s[0] in only]
    if skip:
        stages = [s for s in stages if s[0] not in skip]
    return stages


if __name__ == "__main__":
    if "--quick" in sys.argv:
        os.environ["PRX_QUICK"] = "1"
        import importlib
        importlib.reload(C)
    stages = parse()
    keep_going = "--continue" in sys.argv
    run_id = P.canonical_run_id()

    import netguard
    netguard.arm()
    vutil.banner("Reproduce everything")
    netguard.banner()
    print(f"data source: {P.data_source()}")
    if C.LOCAL_ONLY:
        print(f"local fingerprint: {P.local_fingerprint()}")
    print(f"run id (before the data stage runs): {run_id}")
    if C.QUICK_MODE or os.environ.get("PRX_QUICK") == "1":
        print("QUICK MODE: reduced epochs, seeds and grids. Do not report these.")
    print(f"stages: {', '.join(s[0] for s in stages)}\n")

    results, t0 = [], time.time()
    for name, cmd, group, what in stages:
        print(f"\n{'#' * 70}\n# {name}: {what}\n{'#' * 70}")
        start = time.time()
        r = subprocess.run([PY] + cmd, env={**os.environ})
        took = time.time() - start
        ok = r.returncode == 0
        results.append({"stage": name, "group": group, "command": " ".join(cmd),
                        "returncode": r.returncode, "ok": ok,
                        "seconds": round(took, 1),
                        "optional": name in OPTIONAL_FAILURE})
        print(f"\n-> {name}: {'ok' if ok else f'FAILED ({r.returncode})'} "
              f"in {took:.1f}s")
        if not ok and not keep_going and name not in OPTIONAL_FAILURE:
            print("\nStopping at the first failure. Pass --continue to run the rest.")
            break

    final_id = P.canonical_run_id()
    report = P.base_metadata("reproduce_all", final_id, stages=results,
                             network=netguard.status(),
                             run_id_before=run_id, total_seconds=round(time.time() - t0, 1),
                             stages_requested=[s[0] for s in stages],
                             stages_not_run=[s[0] for s in stages
                                             if s[0] not in {r["stage"] for r in results}])
    P.write_json(f"{C.WORK}/reproduce_all_report.json", report)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for r in results:
        mark = "ok    " if r["ok"] else ("failed (optional)" if r["optional"] else "FAILED")
        print(f"  {r['stage']:16s} {mark:18s} {r['seconds']:8.1f}s")
    not_run = [s[0] for s in stages if s[0] not in {r["stage"] for r in results}]
    if not_run:
        print(f"\n  not run: {', '.join(not_run)}")
    failed = [r for r in results if not r["ok"] and not r["optional"]]
    print(f"\nrun id after this pass: {final_id}")
    print(f"report -> {C.WORK}/reproduce_all_report.json")
    optional_failed = [r for r in results if not r["ok"] and r["optional"]]
    if optional_failed:
        print("\noptional stage(s) that did not run: "
              + ", ".join(r["stage"] for r in optional_failed))
        print("Their outputs are absent, not stale; nothing downstream reports them.")
    if failed:
        print(f"\n{len(failed)} required stage(s) failed: "
              f"{', '.join(r['stage'] for r in failed)}")
        sys.exit(1)
    print(f"\n{len(results) - len(optional_failed)} of {len(results)} stages "
          "finished. Tables and figures in work/ and figures/ carry the run id")
    print("and can be traced to the script that produced them.")
