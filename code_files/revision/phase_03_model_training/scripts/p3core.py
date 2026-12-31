"""Phase 3 core without torch: protocol, folds, data access, jobs, registry, memory check.

Data access is split on purpose. `development()` returns training and validation matches and
refuses the held-out match. `held_out()` needs the frozen checkpoint of the run.
"""
import contextlib, csv, ctypes, hashlib, io, json, msvcrt, os, sys, time
sys.dont_write_bytecode = True
_R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT = os.environ.get("P3_ROOT") or _R; REV = os.path.dirname(_R); PROJECT = os.path.dirname(REV)
P1, P2 = f"{REV}/phase_01_audit", f"{REV}/phase_02_offset_validation"
CONF, CKPT, ENC, PRED, RES, FIGS, LOGS, CACHE = (f"{ROOT}/{d}" for d in ("configurations", "checkpoints", "pretrained_encoders", "predictions", "results", "figures", "logs", "cache"))
OFFSETS, SEEDS, TAG = [0.0, 0.2, 0.4, 0.8, 1.2], list(range(10)), "p3-causal9-v1"
now = lambda: time.strftime("%Y-%m-%dT%H:%M:%S")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def atomic(path, data):
    """Write to a temporary file in the same folder, then replace. A crash never leaves half a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True); t = f"{path}.{os.getpid()}.tmp"
    with open(t, "wb") as f: f.write(data if isinstance(data, bytes) else data.encode("utf-8")); f.flush(); os.fsync(f.fileno())
    for i in range(20):
        try: os.replace(t, path); return
        except PermissionError: time.sleep(.1 * (i + 1))          # a reader may hold the file for a moment on Windows
    raise PermissionError(path)


def dump(path, o): atomic(path, json.dumps(o, indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
def load(path, default=None):
    if not os.path.exists(path): return default
    with open(path, encoding="utf-8") as f: return json.load(f)


def protocol():
    f = f"{ROOT}/phase_03_experimental_protocol.json"
    if sha(f) != open(f"{CONF}/protocol.sha256").read().strip(): raise RuntimeError("the protocol does not match its checksum")
    return load(f)


def manifest():
    f = f"{P2}/phase_03_training_manifest.json"
    if sha(f) != protocol()["manifest"]["sha256"]: raise RuntimeError("the Phase 3 manifest was changed")
    return load(f)


# ------------------------------------------------------------------ folds
PR, MAN = protocol(), manifest(); FOLDS = {f["fold"]: f for f in PR["folds"]}; ORIG = PR["original_split"]; MATCHES = [f["test_match"] for f in PR["folds"]]


def split(fold):
    """(training matches, validation match, held-out matches). fold is 1-7 or 'original'."""
    if fold == "original": return list(ORIG["training"]), ORIG["validation"], list(ORIG["test"])
    f = FOLDS[fold]; return list(f["training_matches"]), f["early_stopping_match"], [f["test_match"]]


# ------------------------------------------------------------------ data
_seen = {}
def match_arrays(match, offset, population="common"):
    """Corrected tensors of one match. The file checksum must equal the one in the manifest."""
    import numpy as np, pandas as pd
    t = MAN["preprocessing"]["tensors"][f"{offset:.1f}"]; f = f"{PROJECT}/{t['folder']}/{match}.npz"
    if not t["config_id"].startswith("causal_") or t["config"]["preprocessing_mode"] != "causal": raise RuntimeError("not a corrected tensor")
    if f not in _seen:
        if sha(f) != t["files_sha256"][f"{match}.npz"]: raise RuntimeError(f"checksum of {f} is wrong")
        _seen[f] = True
    with np.load(f) as z:
        if str(z["config_id"]) != t["config_id"]: raise RuntimeError("tensor belongs to another configuration")
        d = {k: z[k] for k in ("X", "y", "pass_row", "mate_slots")}
    if "table" not in _seen: _seen["table"] = pd.read_csv(f"{P2}/results/pass_table.csv", dtype={"event_id": str}).set_index(["match_id", "pass_row"]); _seen["ok"] = pd.read_csv(f"{P2}/configurations/phase_03_eligible_passes.csv").set_index("pass_id")
    r = _seen["table"].loc[match].loc[d["pass_row"]]; col = "eligible_all_primary" if population == "common" else f"eligible_{offset:.1f}s"; k = _seen["ok"].loc[r.pass_id][col].to_numpy()
    d = {a: b[k] for a, b in d.items()}; r = r[k]; d.update(pass_id=r.pass_id.to_numpy(str), sync_frame=r.sync_frame.to_numpy(), passer_slot=r.passer_slot.to_numpy(), passer_id=r.pID.to_numpy(str), team=r.team_slot.to_numpy(str), receiver_slot=r.recipient_slot.to_numpy(), match=np.repeat(match, k.sum())); return d


def join(parts):
    import numpy as np
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def development(fold, offset, population="common"):
    """(training, validation) arrays. Never touches the held-out match."""
    tr, va, te = split(fold); assert not set(te) & {va, *tr} and va not in tr
    return join([match_arrays(m, offset, population) for m in tr]), match_arrays(va, offset, population)


def held_out(fold, offset, checkpoint, population="common"):
    """Held-out arrays; only with a finished, checksummed checkpoint."""
    if not os.path.exists(f"{checkpoint}/done.json") or load(f"{checkpoint}/done.json")["sha256"] != sha(f"{checkpoint}/best.pt"): raise RuntimeError("held-out data are only read for a frozen checkpoint")
    return join([match_arrays(m, offset, population) for m in split(fold)[2]])


# ------------------------------------------------------------------ jobs
def jobs():
    """Every planned job in execution order. A main job needs the encoder with the same fold, offset and seed."""
    J = []
    for s in SEEDS:                                               # whole seeds first: a partial queue is still balanced
        for f in FOLDS:
            for o in OFFSETS: J += [dict(kind="pretrain", fold=f, offset=o, seed=s), dict(kind="main", fold=f, offset=o, seed=s, encoder_seed=s)]
    for o in ORIG["offsets_s"]: J += [dict(kind="pretrain", fold="original", offset=o, seed=0)] + [dict(kind="main", fold="original", offset=o, seed=s, encoder_seed=0) for s in ORIG["seeds"]]
    J += [dict(kind="boosting", fold=f, offset=o) for f in FOLDS for o in OFFSETS] + [dict(kind="boosting", fold="original", offset=o) for o in ORIG["offsets_s"]]
    for j in J: j["id"] = job_id(**j)
    assert len({j["id"] for j in J}) == len(J); return J


def job_id(kind, fold, offset, seed=None, **_):
    return f"{kind}_{'orig' if fold == 'original' else f'fold{fold}'}_off{offset:.1f}" + (f"_seed{seed}" if seed is not None else "")


def job_config(j):
    """Everything that defines a job; its hash is stored in every checkpoint."""
    tr, va, te = split(j["fold"]); t = MAN["preprocessing"]["tensors"][f"{j['offset']:.1f}"]
    c = dict({k: v for k, v in j.items() if k != "id"}, tag=TAG, preprocessing=t["config_id"], training_matches=tr, validation_match=va, test_matches=te, population="all eligible" if j["fold"] == "original" else "common", tensors={m: t["files_sha256"][f"{m}.npz"][:16] for m in tr + [va]}, training=PR["training"], pretraining={k: v for k, v in PR["pretraining"].items() if isinstance(v, (int, float))}, protocol=open(f"{CONF}/protocol.sha256").read()[:16])
    if j["kind"] == "main": c["encoder"] = job_id("pretrain", j["fold"], j["offset"], j["encoder_seed"])
    return c


def config_hash(c): return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:16]
def folder(j): return f"{dict(pretrain=ENC, main=CKPT, boosting=f'{RES}/boosting')[j['kind']]}/{j['id']}"


def is_done(j, deep=False):
    """Completed means: done.json exists, its configuration matches and (deep) the result file has its checksum."""
    d = load(f"{folder(j)}/done.json")
    if not d or d["config_hash"] != config_hash(job_config(j)): return False
    return not deep or (os.path.exists(f"{folder(j)}/{d['file']}") and sha(f"{folder(j)}/{d['file']}") == d["sha256"])


# --------------------------------------------------------------- registry
STATUS = ("PENDING", "RUNNING", "COMPLETED", "FAILED", "INTERRUPTED", "SKIPPED"); REG = f"{RES}/registry.json"
class Registry:
    def __init__(self): self.d = load(REG, {}); [self.d.setdefault(j["id"], dict(status="PENDING", attempts=0)) for j in jobs()]
    def set(self, i, status, **k):
        assert status in STATUS; self.d[i].update(status=status, time=now(), **k); dump(REG, self.d)
    def reconcile(self, running=False):
        """Trust the files: finished work is COMPLETED; RUNNING without a live queue is INTERRUPTED."""
        for j in jobs():
            r = self.d[j["id"]]
            if is_done(j): r["status"] = "COMPLETED"; r.update({k: v for k, v in load(f"{folder(j)}/done.json").items() if k in ("seconds", "best_epoch", "epochs_run", "best_val_top1", "gpu_mb")})
            elif r["status"] == "COMPLETED": r["status"] = "PENDING"
            elif r["status"] == "RUNNING" and not running: r["status"] = "INTERRUPTED"
        dump(REG, self.d); return self
    def export(self):
        rows = [dict(experiment_id=j["id"], kind=j["kind"], fold=j["fold"], offset_s=j["offset"], seed=j.get("seed", "0-9" if j["fold"] != "original" else 0), config_hash=config_hash(job_config(j)), training_matches=" ".join(split(j["fold"])[0]), validation_match=split(j["fold"])[1], test_matches=" ".join(split(j["fold"])[2]), encoder=job_config(j).get("encoder", ""), **{k: self.d[j["id"]].get(k, "") for k in ("status", "attempts", "time", "seconds", "epochs_run", "best_epoch", "best_val_top1", "gpu_mb", "error")}) for j in jobs()]
        s = io.StringIO(); w = csv.DictWriter(s, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
        with contextlib.suppress(PermissionError): atomic(f"{ROOT}/experiment_registry.csv", "\ufeff" + s.getvalue())     # open in Excel: try again next time


class Lock:
    """One queue at a time. Windows releases the lock when the process ends, also after a crash."""
    def __init__(self, name="queue.lock"): self.p = f"{ROOT}/{name}"
    def acquire(self):
        self.f = open(self.p, "a+b")
        try: self.f.seek(0); msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError: self.f.close(); return False
        return True
    def release(self): self.f.seek(0); msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1); self.f.close()
    def held(self):
        if not os.path.exists(self.p): return False
        if self.acquire(): self.release(); return False
        return True


# ----------------------------------------------------------------- memory
def memory():
    class M(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("tp", "ap", "tc", "ac", "tv", "av", "x")]
    m = M(); m.n = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return dict(ram_total_mb=m.tp >> 20, ram_free_mb=m.ap >> 20, commit_free_mb=m.ac >> 20)
