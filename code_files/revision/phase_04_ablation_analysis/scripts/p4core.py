"""Phase 4 core without torch: experiments, jobs, ablation rules, data access, protocol.

Phase 3 code is imported and used as it is. Phase 3 files are only read.
"""
import os, sys
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); REV4 = os.path.dirname(_H); P3 = f"{REV4}/phase_03_model_training"
os.environ.pop("P3_ROOT", None); sys.path[:0] = [f"{P3}/scripts"]
import p3core as K3
from p3core import sha, atomic, dump, load, now, memory, config_hash, split, join, FOLDS, MATCHES, OFFSETS, SEEDS, PROJECT, P1, P2, MAN, hashlib, json, io, csv, time, contextlib, msvcrt
import numpy as np
ROOT = os.environ.get("P4_ROOT") or _H; HERE = f"{_H}/scripts"
CONF, CKPT, ENC, PRED, RES, FIGS, LOGS, CACHE, REP = (f"{ROOT}/{d}" for d in ("configurations", "checkpoints", "pretrained_encoders", "predictions", "results", "figures", "logs", "cache", "reports"))
TAG = "p4-v1"; BALL, PRESENT, PRESSURE, BALLDIST = 22, 8, 9, 10

# ------------------------------------------------------------ experiments
E_ = lambda sub, abl, filt="causal9", pre=True, off=tuple(OFFSETS), seeds=tuple(SEEDS), status="manifest", label="": dict(sub=sub, ablation=abl, filter=filt, pretraining=pre, offsets=list(off), seeds=list(seeds), status=status, label=label)
FILTERS = ("causal7", "causal13", "cutoff_aware", "raw_backward")
EXPS = {
 "R1": E_("4A", "R1", label="no ball information"),
 "R2": E_("4B", "R2", label="no explicit ball velocity"), "R3": E_("4B", "R3", label="no explicit player velocity"), "R4": E_("4B", "R4", label="no explicit velocity"), "R5": E_("4B", "R5", label="static ball position, no ball movement"),
 "R6": E_("4C", "none", pre=False, label="full input, no pretraining"),
 "R1R": E_("4C", "R1", pre=False, seeds=(0, 1, 2), status="supplementary", label="no ball information, no pretraining"),
 **{f"S1_{f}": E_("4D", "none", f, seeds=(0, 1, 2), label=f"full input, filter {f}") for f in FILTERS},
 **{f"S2_{f}": E_("4D", "R1", f, off=(0.0, 0.4), seeds=(0, 1, 2), status="supplementary", label=f"no ball information, filter {f}") for f in FILTERS}}
GBS = {"GB2": E_("4A", "none", status="amendment", label="ball-aware gradient boosting"), "GB1V": E_("4A", "R1", status="supplementary", label="gradient boosting, player velocities, no ball")}
SUBS = ("4A", "4B", "4C", "4D")
# masks for the frozen Phase 3 models: id -> (rule, matching retrained experiment)
MASKS = {"I1": ("R1", "R1"), "I2": ("R2", "R2"), "I3": ("R4", "R4"), "I4": ("token", None), "I5": ("token_mean", None), "I6": ("R3", "R3"), "I7": ("R5", "R5")}


# --------------------------------------------------------- ablation rules
def neutral_ball(stats): return stats | dict(mu_b=[0.0] * 4, sd_b=[1.0] * 4)
def before(X, rule, mean=None):
    """Changes on raw values, before standardisation. Never changes the array it gets."""
    X = X.copy()
    if rule == "R1": X[:, :, BALL, :] = 0.0; X[..., BALLDIST] = 0.0
    if rule in ("token", "token_mean"): X[:, :, BALL, :] = 0.0
    if rule == "token_mean": X[..., BALLDIST] = np.where(X[..., PRESENT] > .5, np.float32(mean), 0.0)
    if rule == "R5":
        X[:, :, BALL, :2] = X[:, -1:, BALL, :2]; d = np.linalg.norm(X[..., :2] - X[:, :, BALL:, :2], axis=3); X[..., BALLDIST] = np.where(X[..., PRESENT] > .5, d, 0.0)
    return X
def after(Z, rule):
    """Changes after standardisation: 0 is the training mean."""
    if rule in ("R2", "R4", "R5"): Z[:, :, BALL, 2:4] = 0.0
    if rule in ("R3", "R4"): Z[:, :, :BALL, 2:4] = 0.0
    if rule == "R1": Z[:, :, BALL, :] = 0.0; Z[..., BALLDIST] = 0.0
    return Z


# ------------------------------------------------------------------ data
def tensor_table(): return load(f"{CONF}/filter_tensors.json", {})
_ok = {}
_mem = {}
def match_arrays(match, offset, filt="causal9"):
    """match_data with a small memory: the 35 tensors of one filter (about 280 MB). The arrays are never changed in place; `before` copies first."""
    k = (filt, match, offset)
    if k not in _mem:
        if any(q[0] != filt for q in _mem): _mem.clear()
        d = match_data(match, offset, filt); [v.setflags(write=False) for v in d.values() if isinstance(v, np.ndarray)]; _mem[k] = d
    return dict(_mem[k])
def match_data(match, offset, filt="causal9"):
    """Common passes of one match. causal9 comes from Phase 3; other filters from the checksummed Phase 4 tensors, with labels and pass ids from Phase 3."""
    d = K3.match_arrays(match, offset, "common")
    if filt == "causal9": return d
    if (filt, match, offset) not in _ok:
        t = tensor_table()[filt][f"{offset:.1f}"][match]; f = f"{ROOT}/{t['file']}"
        if sha(f) != t["sha256"]: raise RuntimeError(f"checksum of {f} is wrong")
        _ok[filt, match, offset] = f
    with np.load(_ok[filt, match, offset]) as z:
        if str(z["filter"]) != filt or not (z["pass_id"] == d["pass_id"]).all() or not (z["y"] == d["y"]).all() or not (z["mate_slots"] == d["mate_slots"]).all(): raise RuntimeError("tensor does not belong to these passes")
        return d | dict(X=z["X"])
def development(fold, offset, filt="causal9"):
    tr, va, te = split(fold); assert not set(te) & {va, *tr} and va not in tr
    return join([match_arrays(m, offset, filt) for m in tr]), match_arrays(va, offset, filt)
def held_out(fold, offset, checkpoint, filt="causal9"):
    """Held-out arrays; only with a finished, checksummed checkpoint."""
    d = load(f"{checkpoint}/done.json")
    if not d or d["sha256"] != sha(f"{checkpoint}/{d['file']}"): raise RuntimeError("held-out data are only read for a frozen checkpoint")
    return join([match_arrays(m, offset, filt) for m in split(fold)[2]])


# -------------------------------------------------------------- protocol
def protocol():
    f = f"{_H}/phase_04_experimental_protocol.json"
    if sha(f) != open(f"{_H}/configurations/protocol.sha256").read().split()[0]: raise RuntimeError("the protocol does not match its checksum")
    return load(f)
def amendment(n=1):
    f = f"{_H}/configurations/phase_04_protocol_amendment_{n:02d}.json"
    if sha(f) != open(f"{f[:-5]}.sha256").read().split()[0]: raise RuntimeError("the amendment does not match its checksum")
    return load(f)


# ------------------------------------------------------------------ jobs
def job_id(exp, kind, fold, offset, seed=None, **_): return f"{exp}_{kind}_fold{fold}_off{offset:.1f}" + ("" if seed is None else f"_seed{seed}")
def units(sub=None):
    """Work packages in execution order: [pretraining, training] or [training] or [boosting]. Whole seeds first; the filters of 4D are interleaved."""
    U = []
    for s in SUBS:
        if sub and s != sub: continue
        ex = [e for e, v in EXPS.items() if v["sub"] == s]; groups = [ex] if s == "4D" else [[e] for e in ex]
        for g in groups:
            for seed in SEEDS:
                for e in g:
                    v = EXPS[e]
                    if seed not in v["seeds"]: continue
                    for f in FOLDS:
                        for o in v["offsets"]:
                            b = dict(exp=e, fold=f, offset=o, seed=seed); U.append(([b | dict(kind="pretrain")] if v["pretraining"] else []) + [b | dict(kind="main", encoder_seed=seed)])
        U += [[dict(exp=g, kind="boosting", fold=f, offset=o)] for g, v in GBS.items() if v["sub"] == s for f in FOLDS for o in v["offsets"]]
    for u in U:
        for j in u: j["id"] = job_id(**j)
    return U
def jobs(sub=None): return [j for u in units(sub) for j in u]
def spec(j): return EXPS.get(j["exp"]) or GBS[j["exp"]]
_t = {}
def job_config(j):
    """Everything that defines a job; its hash is stored in the result."""
    v = spec(j); tr, va, te = split(j["fold"]); o = f"{j['offset']:.1f}"
    if "p" not in _t: _t.update(p=open(f"{_H}/configurations/protocol.sha256").read()[:16], t=tensor_table())
    T = {m: (MAN["preprocessing"]["tensors"][o]["files_sha256"][f"{m}.npz"] if v["filter"] == "causal9" else _t["t"][v["filter"]][o][m]["sha256"])[:16] for m in tr + [va]}
    c = {k: x for k, x in j.items() if k in ("exp", "kind", "fold", "offset", "seed", "encoder_seed")} | dict(tag=TAG, ablation=v["ablation"], filter=v["filter"], pretraining_used=v["pretraining"], training_matches=tr, validation_match=va, test_matches=te, population="common", tensors=T, training=K3.PR["training"], pretraining={k: x for k, x in K3.PR["pretraining"].items() if isinstance(x, (int, float))}, protocol=_t["p"])
    if j["kind"] == "main": c["encoder"] = job_id(j["exp"], "pretrain", j["fold"], j["offset"], j["encoder_seed"]) if v["pretraining"] else "none"
    return c
def folder(j): return f"{dict(pretrain=ENC, main=CKPT, boosting=f'{RES}/boosting')[j['kind']]}/{j['exp']}/{j['id']}"
def is_done(j, deep=False):
    d = load(f"{folder(j)}/done.json")
    if not d or d["config_hash"] != config_hash(job_config(j)): return False
    return not deep or (os.path.exists(f"{folder(j)}/{d['file']}") and sha(f"{folder(j)}/{d['file']}") == d["sha256"])


class Lock(K3.Lock):
    def __init__(self, name="queue.lock"): self.p = f"{ROOT}/{name}"
    def held(self):
        """True while another process has the lock. Tests from inside the owner also say True."""
        return super().held()
