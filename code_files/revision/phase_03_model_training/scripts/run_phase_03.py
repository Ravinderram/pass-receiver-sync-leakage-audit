"""The training queue. Waits for free memory and a free GPU, trains, resumes, then evaluates.

  python run_phase_03.py                 start or continue everything
  --status  --resume  --retry-failed  --dry-run  --smoke-test  --evaluate-only  --report-only
  --share-gpu    start although another Python program is using the GPU
"""
import argparse, collections, subprocess, traceback
from p3core import *
PY = sys.executable; HERE = os.path.dirname(os.path.abspath(__file__)); PROG = f"{ROOT}/phase_03_progress.json"; NEED = dict(ram_free_mb=1500, commit_free_mb=3000); MAX_TRIES = 3
EVAL = ["08_evaluate_models.py", "09_cross_offset_evaluation.py", "10_statistical_validation.py", "11_compare_original_results.py", "12_generate_visualisations.py"]


def log(t, f="training.log"):
    with open(f"{ROOT}/{f}", "a", encoding="utf-8") as h: h.write(f"{now()} {t}\n")
    print(now(), t, flush=True)


def other_gpu_programs():
    """Python programs of other projects on the GPU."""
    try: o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True, timeout=30, creationflags=0x08000000).stdout
    except Exception: return []
    return [l.strip() for l in o.splitlines() if "python" in l.lower() and int(l.split(",")[0]) != os.getpid()]


def progress(state, **live):
    """Progress file, rebuilt from the registry; safe to read at any time."""
    r = load(REG, {}); n = collections.Counter(v["status"] for v in r.values()); old = load(PROG, {}); A = jobs(); k = lambda j: j["kind"]
    dur = {t: [r[j["id"]]["seconds"] for j in A if k(j) == t and r[j["id"]].get("seconds") and r[j["id"]]["status"] == "COMPLETED"] for t in ("pretrain", "main", "boosting")}; mean = {t: sum(v[-60:]) / len(v[-60:]) if v else None for t, v in dur.items()}; left = {t: sum(k(j) == t and r[j["id"]]["status"] not in ("COMPLETED", "SKIPPED") for j in A) for t in mean}; eta = None if any(left[t] and mean[t] is None for t in mean) else sum(left[t] * (mean[t] or 0) for t in mean)
    main = [j for j in A if k(j) == "main" and j["fold"] != "original"]; start = live.pop("started", None) or old.get("started")
    dump(PROG, dict(state=state, updated=now(), started=start, total_jobs=len(A), completed=n["COMPLETED"], running=n["RUNNING"], failed=n["FAILED"], remaining=len(A) - n["COMPLETED"] - n["SKIPPED"], percent=round(100 * n["COMPLETED"] / len(A), 1), main_runs=f"{sum(r[j['id']]['status'] == 'COMPLETED' for j in main)} of {len(main)}", mean_seconds=mean, estimated_remaining_minutes=None if eta is None else round(eta / 60, 1), training_seconds_so_far=round(sum(map(sum, dur.values()))), current=live, note="Incomplete results are not research findings." if n["COMPLETED"] < len(A) else ""))


def wait(share):
    """Return when the computer has room. Uses almost no memory itself."""
    said = None; good = 0
    while good < 2:
        m = memory(); o = [] if share else other_gpu_programs(); why = ([f"another program uses the GPU ({'; '.join(o)})"] if o else []) + [f"{k} is {m[k]}, needs {v}" for k, v in NEED.items() if m[k] < v]; good = 0 if why else good + 1; w = "; ".join(why)
        if why and (said is None or time.time() - said > 1800): log("waiting: " + w); said = time.time()
        if why: progress("WAITING", reason=w)
        if good < 2: time.sleep(60 if why else 5)


def worker(only=None):
    """Runs jobs one after another in one GPU process. Exit code 0: nothing left; 75: memory is low, start again later."""
    import p3train as T; reg = Registry().reconcile(); L = f"{ROOT}/training_progress.csv"
    if not os.path.exists(L): open(L, "w").write("finished,experiment_id,seconds,epochs_run,best_epoch,best_val_top1,gpu_mb\n")
    for j in jobs():
        r = reg.d[j["id"]]
        if r["status"] in ("COMPLETED", "SKIPPED", "FAILED") or (only and j["kind"] != only): continue
        if memory()["ram_free_mb"] < int(os.environ.get("P3_MIN_RAM", 350)): log("memory is low, the worker stops for now"); return 75
        reg.set(j["id"], "RUNNING"); last = [0]
        def rep(**e):
            if time.time() - last[0] > 2: last[0] = time.time(); progress("TRAINING", experiment=j["id"], fold=j["fold"], offset_s=j["offset"], seed=j.get("seed"), **e)
        rep()
        try:
            d = dict(pretrain=lambda: T.run_pretrain(j, report=rep), main=lambda: T.run_main(j, report=rep), boosting=lambda: T.run_boosting(j))[j["kind"]](); s = {k: d.get(k, "") for k in ("seconds", "epochs_run", "best_epoch", "best_val_top1", "gpu_mb")}; reg.set(j["id"], "COMPLETED", error="", **s); open(L, "a").write(f"{now()},{j['id']}," + ",".join(str(round(v, 4)) if v != "" else "" for v in s.values()) + "\n"); log(f"done {j['id']} " + " ".join(f"{k}={round(v, 3)}" for k, v in s.items() if v != ""))
        except Exception as e:
            t = r["attempts"] + 1; reg.set(j["id"], "INTERRUPTED" if t < MAX_TRIES else "FAILED", attempts=t, error=repr(e)[:300]); log(f"attempt {t} failed: {j['id']} {traceback.format_exc()}", "failed_experiments.log"); log(f"attempt {t} of {MAX_TRIES} failed: {j['id']} {e!r}"); return 1
    reg.export(); progress("TRAINED"); return 0


def script(n, py=PY):
    log(f"start {n}"); f = f"{LOGS}/{n[:-3]}.log"
    with open(f, "w", encoding="utf-8") as h: c = subprocess.run([py, "-B", f"{HERE}/{n}"], stdout=h, stderr=subprocess.STDOUT, cwd=HERE, env=os.environ | {"PYTHONIOENCODING": "utf-8"}).returncode
    log(f"{'finished' if c == 0 else 'FAILED'} {n}, see {f}"); return c


def smoke_ok(): r = load(f"{LOGS}/smoke_test_cuda.json"); return bool(r and r["passed"])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); [a.add_argument("--" + x, action="store_true") for x in ("status", "resume", "retry-failed", "dry-run", "smoke-test", "evaluate-only", "report-only", "share-gpu", "worker")]; a.add_argument("--only", choices=("pretrain", "main", "boosting"), help="run one kind of job only"); a = a.parse_args(); lock = Lock()
    if a.status: import check_phase_03_status as S; return S.show()
    if a.worker: return worker(a.only)
    if a.dry_run: r = Registry(); n = collections.Counter((j["kind"], "to do" if r.d[j["id"]]["status"] != "COMPLETED" else "done") for j in jobs()); [print(f"{k:10s} {s:6s} {c}") for (k, s), c in sorted(n.items())]; print("total", len(jobs())); return 0
    if not lock.acquire(): print("Another Phase 3 queue is running. Nothing was started."); return 2
    if a.smoke_test: return subprocess.run([PY, "-B", f"{HERE}/smoke_test.py"]).returncode
    if a.report_only: return script("12_generate_visualisations.py")
    reg = Registry().reconcile()
    if a.retry_failed: [reg.set(i, "PENDING", attempts=0) for i, v in reg.d.items() if v["status"] == "FAILED"]
    if a.only: wait(a.share_gpu); return subprocess.run([PY, "-B", os.path.abspath(__file__), "--worker", "--only", a.only], cwd=HERE).returncode
    if not a.evaluate_only:
        log(f"queue started, process {os.getpid()}"); progress("STARTING", started=now()); crashes = 0
        while any(v["status"] not in ("COMPLETED", "SKIPPED", "FAILED") for v in reg.d.values()):
            wait(a.share_gpu)
            if not smoke_ok():
                if script("smoke_test.py"): log("the smoke test failed; the queue stops"); progress("STOPPED", reason="smoke test failed"); return 1
                continue
            done = sum(v["status"] == "COMPLETED" for v in reg.d.values())
            with open(f"{LOGS}/worker.log", "a", encoding="utf-8") as h: c = subprocess.run([PY, "-B", os.path.abspath(__file__), "--worker"], stdout=h, stderr=subprocess.STDOUT, cwd=HERE, creationflags=0x08000000).returncode
            reg = Registry().reconcile(); reg.export(); crashes = 0 if sum(v["status"] == "COMPLETED" for v in reg.d.values()) > done or c in (0, 75) else crashes + 1; log(f"worker ended with code {c}")
            if crashes >= 5: log("five worker crashes without progress; the queue stops"); progress("STOPPED"); return 1
    reg = Registry().reconcile(); reg.export(); bad = [i for i, v in reg.d.items() if v["status"] != "COMPLETED"]
    if bad: log(f"{len(bad)} jobs are not completed; no evaluation of held-out matches"); progress("STOPPED"); return 1
    progress("EVALUATING")
    for n in EVAL:
        if script(n): progress("EVALUATION FAILED", script=n); return 1
    progress("EVALUATED"); log("training and evaluation are complete"); return 0


if __name__ == "__main__": sys.exit(main())
