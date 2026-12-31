"""The Phase 4 queue: 4A, 4B, 4C, 4D one after another, each followed by its evaluation and report.

  python run_phase_04.py --resume        start or continue everything
  --status  --dry-run  --retry-failed  --smoke-test  --phase 4A|4B|4C|4D  --evaluate-only  --report-only
  --share-gpu    start although another Python program uses the GPU

Finished work is recognised by done.json (configuration hash). One GPU process trains; boosting runs beside it on the processor.
"""
import argparse, collections, shutil, subprocess, traceback
from p4core import *
PY = sys.executable; WORD_PY = load(f"{CONF}/python_for_reports.json", {}).get("python", "python"); PROG = f"{ROOT}/phase_04_progress.json"; NEED = dict(ram_free_mb=1500, commit_free_mb=3000); MAX_TRIES = 3; HIDE = 0x08000000
SMOKE = [e for e in EXPS if not e.startswith("S2")] + ["S2_causal7", "S2_cutoff_aware"]
AFTER = {s: [("evaluate.py", PY, [s]), ("analyse.py", PY, []), ("figures.py", PY, [])] for s in SUBS}


def log(t, f="training.log"):
    with open(f"{ROOT}/{f}", "a", encoding="utf-8") as h: h.write(f"{now()} {t}\n")
    print(now(), t, flush=True)
def gpu():
    try: o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20, creationflags=HIDE).stdout.split(","); return dict(gpu_memory_used_mb=int(o[0]), gpu_memory_total_mb=int(o[1]), gpu_temperature_c=int(o[2]))
    except Exception: return {}
def other_gpu_programs():
    try: o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True, timeout=30, creationflags=HIDE).stdout
    except Exception: return []
    return [l.strip() for l in o.splitlines() if "python" in l.lower() and int(l.split(",")[0]) != os.getpid()]


def keep_awake():
    """Asks Windows not to sleep while this process runs. No setting is changed; the request ends with the process. Not on battery at 20% or less."""
    import ctypes
    b = (ctypes.c_ubyte * 12)(); k = ctypes.windll.kernel32; k.GetSystemPowerStatus(ctypes.byref(b)); k.SetThreadExecutionState(0x80000000 | (0 if b[0] == 0 and b[2] <= 20 else 1)); return dict(on_battery=b[0] == 0, battery_percent=b[2])


# -------------------------------------------------------------- worker
def tries(j): return load(f"{folder(j)}/attempts.json", dict(n=0, error=""))
def worker(kind, sub):
    """Runs all open jobs of one sub-phase. 0: nothing left; 75: memory is low; 1: a job failed, start again."""
    lock = Lock(f"worker_{kind}.lock")
    if not lock.acquire(): print("this worker is already running"); return 3
    import p4train as Q
    live = f"{LOGS}/live_{kind}.json"; last = [0.0]
    for u in units(sub):
        for j in u:
            if (j["kind"] == "boosting") != (kind == "cpu") or is_done(j) or tries(j)["n"] >= MAX_TRIES: continue
            if j["kind"] == "main" and spec(j)["pretraining"] and not is_done(u[0]): continue                  # its encoder failed; reported as blocked
            if not Lock().held(): log("the queue process is gone; the worker stops"); return 4
            if memory()["ram_free_mb"] < int(os.environ.get("P4_MIN_RAM", 350)): log("memory is low, the worker stops for now"); return 75
            def rep(**e):
                if time.time() - last[0] > 2: last[0] = time.time(); dump(live, dict(updated=now(), sub_phase=sub, experiment=j["exp"], job=j["id"], kind=j["kind"], fold=j["fold"], offset_s=j["offset"], seed=j.get("seed"), pid=os.getpid()) | e)
            rep()
            try: d = Q.run(j, report=rep)
            except Exception as e:
                n = tries(j)["n"] + 1; dump(f"{folder(j)}/attempts.json", dict(n=n, error=repr(e)[:300], time=now())); log(f"attempt {n} failed: {j['id']} {traceback.format_exc()}", "failed_experiments.log"); log(f"attempt {n} of {MAX_TRIES} failed: {j['id']} {e!r}"); return 1
            s = {k: d.get(k, "") for k in ("seconds", "epochs_run", "best_epoch", "best_val_top1", "gpu_mb")}
            with open(f"{ROOT}/training_progress.csv", "a", encoding="utf-8") as h: h.write(f"{now()},{sub},{j['id']}," + ",".join(str(round(v, 4)) if v != "" else "" for v in s.values()) + "\n")
            log(f"done {j['id']} " + " ".join(f"{k}={round(v, 3)}" for k, v in s.items() if v != ""))
    return 0


# ---------------------------------------------------------- supervisor
class State:
    """Status of all jobs, taken from the result files."""
    def __init__(self):
        self.J = {j["id"]: j | dict(sub=spec(j)["sub"], enc=u[0]["id"] if len(u) == 2 and j["kind"] == "main" else None) for u in units() for j in u}; self.r = {}; self.t0 = time.time(); self.scan(first=True)
    def scan(self, first=False):
        for i, j in self.J.items():
            if i in self.r: continue
            if os.path.exists(f"{folder(j)}/done.json") and is_done(j): d = load(f"{folder(j)}/done.json"); self.r[i] = {k: d.get(k, "") for k in ("seconds", "epochs_run", "best_epoch", "best_val_top1", "gpu_mb", "finished", "config_hash")}
        return self
    def status(self, i, live=()):
        j = self.J[i]
        if i in self.r: return "COMPLETED"
        if i in live: return "RUNNING"
        n = tries(j)["n"] if os.path.exists(f"{folder(j)}/attempts.json") else 0
        if n >= MAX_TRIES: return "FAILED"
        if j["enc"] and tries(self.J[j["enc"]])["n"] >= MAX_TRIES and j["enc"] not in self.r: return "BLOCKED"
        return "INTERRUPTED" if n or os.path.exists(f"{folder(j)}/last.pt") else "PENDING"
    def open(self, sub): return [i for i, j in self.J.items() if j["sub"] == sub and self.status(i) in ("PENDING", "INTERRUPTED", "RUNNING")]
    def bad(self, sub=None): return [i for i, j in self.J.items() if (not sub or j["sub"] == sub) and self.status(i) in ("FAILED", "BLOCKED")]
    def export(self):
        s = io.StringIO(); w = None
        for i, j in self.J.items():
            c = self.r.get(i, {}); q = dict(experiment_id=i, sub_phase=j["sub"], experiment=j["exp"], label=spec(j)["label"], role=spec(j)["status"], kind=j["kind"], ablation=spec(j)["ablation"], filter=spec(j)["filter"], fold=j["fold"], offset_s=j["offset"], seed=j.get("seed", "0-9"), encoder=j["enc"] or "", status=self.status(i), attempts=tries(j)["n"], error=tries(j)["error"], **{k: c.get(k, "") for k in ("config_hash", "seconds", "epochs_run", "best_epoch", "best_val_top1", "gpu_mb", "finished")})
            if w is None: w = csv.DictWriter(s, list(q), lineterminator="\n"); w.writeheader()
            w.writerow(q)
        with contextlib.suppress(PermissionError): atomic(f"{ROOT}/experiment_registry.csv", "\ufeff" + s.getvalue())
    def progress(self, state, sub=None, **more):
        live = []
        for k in ("gpu", "cpu"):
            f = f"{LOGS}/live_{k}.json"
            if state == "TRAINING" and os.path.exists(f) and time.time() - os.path.getmtime(f) < 180: d = load(f); live += [d] if d["job"] not in self.r else []
        old = load(PROG, {}); T_ = dict(pretrain=5.0, main=9.0, boosting=30.0); run = {d["job"] for d in live}; n = collections.Counter(self.status(i, run) for i in self.J); B = {}
        for i, j in self.J.items(): B.setdefault((j["exp"], j["kind"]), []).append(i)
        mean = {}
        for t in T_: v = [self.r[i]["seconds"] for i in list(self.r)[-400:] if self.J[i]["kind"] == t and self.r[i]["seconds"]]; mean[t] = sum(v) / len(v) if v else T_[t]
        left = {k: sum(i not in self.r for i in v) for k, v in B.items()}; eta = sum(c * (mean[k[1]] + .6) for k, c in left.items() if k[1] != "boosting") / 60; P = {s: dict(done=sum(i in self.r for i, j in self.J.items() if j["sub"] == s), total=sum(j["sub"] == s for j in self.J.values())) for s in SUBS}; X = {e: dict(done=sum(i in self.r for (x, k), v in B.items() if x == e for i in v), total=sum(len(v) for (x, k), v in B.items() if x == e)) for e in {**EXPS, **GBS}}
        dump(PROG, dict(state=state, sub_phase=sub, updated=now(), started=old.get("started") or now(), total_jobs=len(self.J), completed=n["COMPLETED"], running=n["RUNNING"], failed=n["FAILED"], blocked=n["BLOCKED"], remaining=len(self.J) - n["COMPLETED"], percent=round(100 * n["COMPLETED"] / len(self.J), 1), sub_phases=P, experiments=X, mean_seconds={k: round(v, 1) for k, v in mean.items()}, training_minutes_so_far=round(sum(v["seconds"] or 0 for v in self.r.values()) / 60, 1), estimated_remaining_minutes=round(eta, 1), current=live, disk_free_gb=round(shutil.disk_usage(ROOT).free / 2 ** 30, 1), reports_done=sorted(f for f in os.listdir(ROOT) if f.endswith(".docx")), evaluated=old.get("evaluated", []), **gpu(), **more, note="Incomplete results are not research findings." if n["COMPLETED"] < len(self.J) else ""))


def wait(st, share, sub):
    said = None; good = 0
    while good < 2:
        m = memory(); o = [] if share else other_gpu_programs(); why = ([f"another program uses the GPU ({'; '.join(o)})"] if o else []) + [f"{k} is {m[k]}, needs {v}" for k, v in NEED.items() if m[k] < v]; good = 0 if why else good + 1; w = "; ".join(why)
        if why and (said is None or time.time() - said > 1800): log("waiting: " + w); said = time.time()
        if why: st.progress("WAITING", sub, reason=w)
        if good < 2: time.sleep(30 if why else 2)
def script(n, py, args):
    if not os.path.exists(f"{HERE}/{n}"): log(f"{n} does not exist yet; this step is still open"); return 9
    log(f"start {n} {' '.join(args)}"); f = f"{LOGS}/{n[:-3]}{'_' + args[0] if args else ''}.log"
    with open(f, "w", encoding="utf-8") as h: c = subprocess.run([py, "-B", f"{HERE}/{n}", *args], stdout=h, stderr=subprocess.STDOUT, cwd=HERE, env=os.environ | {"PYTHONIOENCODING": "utf-8"}, creationflags=HIDE).returncode
    log(f"{'finished' if c == 0 else 'FAILED'} {n} {' '.join(args)}, see {f}"); return c
def finish(st, sub):
    """Evaluation and report of one finished sub-phase. A failure here is logged and does not stop later training."""
    st.progress("EVALUATING", sub); ok = all(script(n, py, a) == 0 for n, py, a in AFTER[sub]); p = load(PROG); p["evaluated"] = sorted({*p.get("evaluated", []), sub} if ok else {*p.get("evaluated", [])} - {sub}); dump(PROG, p); return ok
def smoke_ok(): return all((load(f"{LOGS}/smoke_{e}.json") or {}).get("passed") for e in SMOKE)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); [a.add_argument("--" + x, action="store_true") for x in ("status", "resume", "retry-failed", "dry-run", "smoke-test", "evaluate-only", "report-only", "share-gpu")]; a.add_argument("--phase", choices=SUBS); a.add_argument("--worker", choices=("gpu", "cpu"), help=argparse.SUPPRESS); a = a.parse_args(); protocol(); amendment()
    if a.worker: return worker(a.worker, a.phase)
    if a.status: import check_phase_04_status as S; return S.show()
    todo = [a.phase] if a.phase else list(SUBS)
    if a.dry_run:
        st = State(); n = collections.Counter((j["sub"], j["exp"], j["kind"], st.status(i)) for i, j in st.J.items() if j["sub"] in todo); [print(f"{s}  {e:<16} {k:<9} {x:<12} {c}") for (s, e, k, x), c in n.items()]; print("total", sum(n.values())); return 0
    lock = Lock()
    if not lock.acquire(): print("Another Phase 4 queue is running. Nothing was started."); return 2
    if a.smoke_test: return subprocess.run([PY, "-B", f"{HERE}/smoke_test.py", *SMOKE], cwd=HERE).returncode
    if any(Lock(f"worker_{k}.lock").held() for k in ("gpu", "cpu")): print("A worker of an earlier queue is still finishing its job. Try again in a minute."); return 2
    st = State()
    if a.retry_failed: [os.remove(f"{folder(j)}/attempts.json") for j in st.J.values() if os.path.exists(f"{folder(j)}/attempts.json")]
    if a.report_only or a.evaluate_only: return int(not all([all(script(n, py, x) == 0 for n, py, x in (AFTER[s][3:] if a.report_only else AFTER[s])) for s in todo]))
    log(f"queue started, process {os.getpid()}"); st.progress("STARTING"); env = os.environ | {"OMP_NUM_THREADS": "4"}
    if not os.path.exists(f"{ROOT}/training_progress.csv"): atomic(f"{ROOT}/training_progress.csv", "finished,sub_phase,experiment_id,seconds,epochs_run,best_epoch,best_val_top1,gpu_mb\n")
    if not smoke_ok(): log("the smoke tests have not passed; the queue stops"); st.progress("STOPPED", reason="smoke tests"); return 1
    for sub in todo:
        crashes = 0; P = {}; again = {}
        if st.open(sub): log(f"sub-phase {sub} starts, {len(st.open(sub))} jobs"); wait(st, a.share_gpu, sub)
        while True:
            st.scan(); op = st.open(sub); need = {k: any((st.J[i]["kind"] == "boosting") == (k == "cpu") for i in op) for k in ("gpu", "cpu")}
            for k in ("gpu", "cpu"):
                p = P.get(k); c = p.poll() if p else None
                if p and c is not None:
                    if c: log(f"{k} worker ended with code {c}")
                    done = len(st.r); crashes = 0 if c in (0, 75) or done > again.get(k, -1) else crashes + 1; again[k] = done; P[k] = None
                    if c == 75 and need[k]: wait(st, a.share_gpu, sub)
                if need[k] and not P.get(k) and crashes < 5: h = open(f"{LOGS}/worker_{k}.log", "a", encoding="utf-8"); P[k] = subprocess.Popen([PY, "-B", os.path.abspath(__file__), "--worker", k, "--phase", sub], stdout=h, stderr=subprocess.STDOUT, cwd=HERE, creationflags=HIDE | (0x4000 if k == "cpu" else 0), env=env if k == "cpu" else os.environ)
            if crashes >= 5 and not any(P.values()): log("five worker crashes without progress; the queue stops"); st.export(); st.progress("STOPPED", sub); return 1
            if not op and not any(P.values()): break
            st.progress("TRAINING", sub, **keep_awake()); time.sleep(8)
        st.export()
        if st.bad(sub): log(f"{len(st.bad(sub))} jobs of {sub} failed; this sub-phase is not evaluated"); continue
        finish(st, sub)
    st.export(); full = not st.bad() and all(not st.open(s) for s in SUBS); st.progress("FINISHED" if full else "STOPPED"); log("all training jobs are complete" if full else "some jobs are open or failed"); return 0 if full else 1


if __name__ == "__main__": sys.exit(main())
