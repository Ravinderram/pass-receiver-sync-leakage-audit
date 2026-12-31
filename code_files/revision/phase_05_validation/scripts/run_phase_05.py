"""The Phase 5 queue: ablation table (T10), training-size table (T11), boosting with other filters (GB).

  run_phase_05.py --resume     start or continue; finished jobs are recognised by done.json and never repeated
  run_phase_05.py --status     progress; add --watch for a live view
  run_phase_05.py --dry-run    number of jobs by state
  run_phase_05.py --retry-failed --resume

One GPU process trains. Boosting runs beside it on the processor.
"""
import argparse, collections, ctypes, shutil, subprocess, traceback
from p5core import *
PY = sys.executable; HIDE = 0x08000000; MAX_TRIES = 3; PROG = f"{ROOT}/phase_05_progress.json"; WHO = dict(gpu=("T10", "T11"), cpu=("GB",))


def log(t, f="training.log"):
    with open(f"{LOGS}/{f}", "a", encoding="utf-8") as h: h.write(f"{now()} {t}\n")
def tries(j): return load(f"{folder(j)}/attempts.json", dict(n=0, error=""))
def awake():
    """Asks Windows not to sleep while this process runs. No setting is changed. Not on battery at 20% or less."""
    b = (ctypes.c_ubyte * 12)(); k = ctypes.windll.kernel32; k.GetSystemPowerStatus(ctypes.byref(b)); k.SetThreadExecutionState(0x80000000 | (0 if b[0] == 0 and b[2] <= 20 else 1))


def worker(kind):
    """0: nothing left; 75: memory is low; 1: a job failed, start again in a new process."""
    lock = Lock(f"worker_{kind}.lock")
    if not lock.acquire(): return 3
    import p5train as Q
    last = 0
    for st in WHO[kind]:
        for u in units(st):
            for j in u:
                if is_done(j) or tries(j)["n"] >= MAX_TRIES: continue
                if j["kind"] == "main" and len(u) == 2 and not is_done(u[0]): continue
                if not Lock().held(): log("the queue process is gone; the worker stops"); return 4
                if memory()["ram_free_mb"] < 350: return 75
                if time.time() - last > 2: last = time.time(); dump(f"{LOGS}/live_{kind}.json", dict(job=j["id"], stage=st, updated=now()))
                try: d = Q.run(j)
                except Exception as e:
                    n = tries(j)["n"] + 1; dump(f"{folder(j)}/attempts.json", dict(n=n, error=repr(e)[:300], time=now())); log(f"attempt {n} failed: {j['id']}\n{traceback.format_exc()}", "failed_jobs.log"); return 1
                log(f"done {j['stage']} {j['id']} {d['seconds']:.1f} s")
    return 0


class State:
    def __init__(self): self.J = {(j["stage"], j["id"]): j for j in jobs()}; self.r = {}
    def scan(self):
        for k, j in self.J.items():
            if k not in self.r and os.path.exists(f"{folder(j)}/done.json") and is_done(j): self.r[k] = load(f"{folder(j)}/done.json")["seconds"]
        return self
    def status(self, k):
        j = self.J[k]
        if k in self.r: return "COMPLETED"
        n = tries(j)["n"]; e = {**j, "kind": "pretrain"}; e["id"] = job_id(**e)
        if n >= MAX_TRIES: return "FAILED"
        if j["kind"] == "main" and SETTINGS[j["run"]]["pretrain"] and (j["stage"], e["id"]) not in self.r and tries(e)["n"] >= MAX_TRIES: return "BLOCKED"
        return "PENDING"
    def open(self, st): return sum(self.status(k) == "PENDING" for k in self.J if k[0] == st)
    def export(self):
        s = io.StringIO(); w = csv.writer(s, lineterminator="\n"); w.writerow("stage experiment_id run kind matches fold offset_s seed status attempts error config_hash seconds finished sha256 training_matches validation_match test_match".split())
        for k, j in self.J.items(): d = load(f"{folder(j)}/done.json", {}) if k in self.r else {}; tr, va, te = split(j["fold"]); a = tries(j); w.writerow([j["stage"], j["id"], j["run"], j["kind"], j["n"], j["fold"], j["offset"], j.get("seed", "0-9"), self.status(k), a["n"], a["error"], d.get("config_hash", ""), d.get("seconds", ""), d.get("finished", ""), d.get("sha256", ""), " ".join(tr[:j["n"]]), va, te[0]])
        with contextlib.suppress(PermissionError): atomic(f"{ROOT}/experiment_registry.csv", "\ufeff" + s.getvalue())
    def progress(self, state, **more):
        P = {}; left = 0.0
        for st in STAGES:
            K = [k for k in self.J if k[0] == st]; d = [k for k in K if k in self.r]; P[st] = dict(done=len(d), total=len(K), failed=sum(self.status(k) in ("FAILED", "BLOCKED") for k in K) if any(tries(self.J[k])["n"] for k in K[:0]) or os.path.exists(f"{LOGS}/failed_jobs.log") else 0)
            if st == "GB": continue
            g = collections.defaultdict(list); [g[self.J[k]["run"], self.J[k]["kind"], self.J[k]["n"]].append(self.r[k]) for k in d]; m = lambda j: float(np.mean(g[q])) if g[q := (j["run"], j["kind"], j["n"])] else 1.2 + 1.3 * j["n"]
            left += sum(m(self.J[k]) + .25 for k in K if k not in self.r)
        live = [load(f"{LOGS}/live_{w}.json")["job"] for w in WHO if state == "TRAINING" and os.path.exists(f"{LOGS}/live_{w}.json") and time.time() - os.path.getmtime(f"{LOGS}/live_{w}.json") < 120]
        dump(PROG, dict(state=state, updated=now(), total=len(self.J), completed=len(self.r), stages=P, training_hours=round(sum(self.r.values()) / 3600, 2), remaining_minutes=round(left / 60), current=live, disk_free_gb=round(shutil.disk_usage(ROOT).free / 2 ** 30, 1)) | more)


def show(watch=False):
    sys.stdout.reconfigure(encoding="utf-8"); os.system("") if watch else None; bar = lambda n, t: "[" + "#" * int(30 * n / t) + "-" * (30 - int(30 * n / t)) + f"] {100 * n / t:5.1f}%  {n}/{t}"
    while True:
        p = load(PROG, {}); alive = Lock().held(); N = dict(T10="Ablation table ", T11="Training sizes ", GB="Boosting       ")
        L = [f"PHASE 5   {time.strftime('%H:%M:%S')}   {p.get('state', 'not started')}   queue {'running' if alive else 'NOT running'}   (updated {p.get('updated', '-')[11:]})", ""] + ([f"All jobs         {bar(p['completed'], p['total'])}"] + [f"  {N[s]}{bar(v['done'], v['total'])}" + (f"   failed {v['failed']}" if v["failed"] else "") for s, v in p["stages"].items()] + ["", f"Trained {p['training_hours']} h; about {p['remaining_minutes'] // 60} h {p['remaining_minutes'] % 60:02d} min left", "Now " + ", ".join(p["current"])] if p else [])
        print(("\x1b[H\x1b[J" if watch else "") + "\n".join(L), flush=True)
        if not watch or (not alive and p.get("state") == "FINISHED"): return 0
        time.sleep(5)


def script(n, *a):
    log(f"start {n} {' '.join(a)}")
    with open(f"{LOGS}/{n[:-3]}{'_' + a[0] if a else ''}.log", "w", encoding="utf-8") as h: c = subprocess.run([PY, "-B", f"{HERE}/{n}", *a], stdout=h, stderr=subprocess.STDOUT, cwd=HERE, env=os.environ | {"PYTHONIOENCODING": "utf-8"}, creationflags=HIDE).returncode
    log(f"{'finished' if c == 0 else 'FAILED'} {n} {' '.join(a)}"); return c


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); [a.add_argument("--" + x, action="store_true") for x in ("resume", "status", "watch", "dry-run", "retry-failed")]; a.add_argument("--worker", choices=WHO, help=argparse.SUPPRESS); a = a.parse_args(); protocol()
    if a.worker: return worker(a.worker)
    if a.status: return show(a.watch)
    if a.dry_run: s = State().scan(); [print(*k, v) for k, v in collections.Counter((k[0], j["run"], j["kind"], j["n"], s.status(k)) for k, j in s.J.items()).items()]; return 0
    if not a.resume and not a.retry_failed: print(__doc__); return 0
    lock = Lock()
    if not lock.acquire(): print("Another Phase 5 queue is running. Nothing was started."); return 2
    if any(Lock(f"worker_{k}.lock").held() for k in WHO): print("An earlier worker is still finishing its job. Try again in a minute."); return 2
    S = State().scan()
    if a.retry_failed: [os.remove(f"{folder(j)}/attempts.json") for j in S.J.values() if os.path.exists(f"{folder(j)}/attempts.json")]
    log(f"queue started, process {os.getpid()}, {len(S.r)} of {len(S.J)} done"); P = {}; bad = {k: 0 for k in WHO}; n0 = {k: -1 for k in WHO}; ev = {s for s in STAGES if os.path.exists(f"{RES}/evaluated_{s}.json")}; run = {}
    while True:
        awake(); S.scan(); need = {k: sum(S.open(s) for s in WHO[k]) for k in WHO}
        for k in WHO:
            p = P.get(k); c = p.poll() if p else None
            if c is not None:
                if c: log(f"{k} worker ended with code {c}")
                d = sum(q[0] in WHO[k] for q in S.r); bad[k] = 0 if c in (0, 75) or d > n0[k] else bad[k] + 1; n0[k] = d; P[k] = None
                if c == 75: time.sleep(30)
            if need[k] and not P.get(k) and bad[k] < 5: h = open(f"{LOGS}/worker_{k}.log", "a", encoding="utf-8"); P[k] = subprocess.Popen([PY, "-B", os.path.abspath(__file__), "--worker", k], stdout=h, stderr=subprocess.STDOUT, cwd=HERE, creationflags=HIDE | (0x4000 if k == "cpu" else 0), env=os.environ | ({"OMP_NUM_THREADS": "4", "P3_DEVICE": "cpu"} if k == "cpu" else {}))
        S.progress("TRAINING")
        if not S.open("GB") and not P.get("cpu") and "GB" not in ev: ev.add("GB"); script("evaluate.py", "GB")
        if not any(P.values()) and (not any(need.values()) or all(bad[k] >= 5 or not need[k] for k in WHO)): break
        time.sleep(10)
    S.export(); full = len(S.r) == len(S.J)
    for s in STAGES:
        if s not in ev and all(k in S.r for k in S.J if k[0] == s): S.progress("EVALUATING"); script("evaluate.py", s)
    S.progress("FINISHED" if full else "STOPPED"); log(f"queue ends, {len(S.r)} of {len(S.J)} jobs complete"); return 0 if full else 1
if __name__ == "__main__": sys.exit(main())
