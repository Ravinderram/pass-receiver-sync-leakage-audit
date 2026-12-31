"""Phase 5 core without torch: settings, jobs, data access, protocol, registry.

Phases 1 to 4 are imported and read, never changed. Everything new is written below phase_05_validation.
"""
import os, sys
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); REV = os.path.dirname(_H); P4 = f"{REV}/phase_04_ablation_analysis"
os.environ.pop("P4_ROOT", None); sys.path[:0] = [f"{P4}/scripts"]
import p4core as K4
K3 = K4.K3
from p3core import sha, atomic, dump, load, now, memory, config_hash, split, join, FOLDS, MATCHES, OFFSETS, SEEDS, PROJECT, P1, P2, MAN, json, io, csv, time, contextlib
import numpy as np
P3 = K4.P3; ROOT = os.environ.get("P5_ROOT") or _H; HERE = f"{_H}/scripts"
CONF, CKPT, ENC, PRED, RES, FIGS, LOGS = (f"{ROOT}/{d}" for d in ("configurations", "checkpoints", "pretrained_encoders", "predictions", "results", "figures", "logs"))
TAG = "p5-v1"; SIZES = [1, 2, 3, 4, 5]; FILTERS = K4.FILTERS

# --------------------------------------------------------------- settings
FACTORS = ("mirror_train", "tta", "space", "edge", "pretrain", "pertype")
F_ = lambda *on: {f: f in on for f in FACTORS}
SETTINGS = {                                                       # the nine settings of step12_ablation.py
 "plain": F_(), "mirror": F_("mirror_train"), "tta": F_("tta"), "both": F_("mirror_train", "tta"), "space": F_("space"),
 "edge": F_("edge"), "pretrain": F_("pretrain"), "pertype": F_("pertype"), "everything": F_(*FACTORS)}
LABEL = {"plain": "Plain reference", "mirror": "Train mirroring", "tta": "Test-time averaging", "both": "Both mirror settings", "space": "Space features", "edge": "Edge attention", "pretrain": "Pretraining", "pertype": "Per-type normalisation", "everything": "Everything (= Phase 3 full model)"}
KIND = {k: "reference" if k == "plain" else "composite" if k in ("both", "everything") else "individual" for k in SETTINGS}
# A training run gives one or two settings. Test-time averaging does not change the weights during training, only the epoch that is
# selected on the validation match. Plain and "tta" therefore share one run, and so do "mirror" and "both".
RUNS = {"plain": ("plain", "tta"), "mirror": ("mirror", "both"), "space": ("space",), "edge": ("edge",), "pretrain": ("pretrain",), "pertype": ("pertype",)}
CURVE = ("plain", "space", "mirror", "pretrain", "everything")     # settings of the training-size table
STAGES = ("T10", "T11", "GB")


# ------------------------------------------------------------------ data
def subset(fold, n):
    """The first n training matches of the fold, in the order that Phase 3 froze."""
    return split(fold)[0][:n]
def without_space(X): X = X.copy(); X[..., 9:11] = 0.0; return X
def inputs(X, setting): return X if SETTINGS[setting]["space"] else without_space(X)
def development(fold, offset, n=5):
    """(training, validation). Never touches the held-out match."""
    tr, va, te = split(fold); s = subset(fold, n); assert not set(te) & {va, *tr} and va not in tr and len(set(s)) == n
    return join([K4.match_arrays(m, offset) for m in s]), K4.match_arrays(va, offset)
def held_out(fold, offset, checkpoint, filt="causal9"):
    d = load(f"{checkpoint}/done.json")
    if not d or d["sha256"] != sha(f"{checkpoint}/{d['file']}"): raise RuntimeError("held-out data are only read for a frozen checkpoint")
    return K4.match_arrays(split(fold)[2][0], offset, filt)


# -------------------------------------------------------------- protocol
def protocol():
    f = f"{_H}/phase_05_protocol.json"
    if sha(f) != open(f"{_H}/configurations/protocol.sha256").read().split()[0]: raise RuntimeError("the protocol does not match its checksum")
    return load(f)


# ------------------------------------------------------------------ jobs
def job_id(run, kind, fold, offset, n=5, seed=None, **_): return f"{run}_{kind}_n{n}_fold{fold}_off{offset:.1f}" + ("" if seed is None else f"_seed{seed}")
def units(stage=None):
    """Work packages in execution order. Whole seeds first, so a partial result is balanced over folds, offsets and settings."""
    U = []
    def net(st, run, n, f, o, s): b = dict(stage=st, run=run, n=n, fold=f, offset=o, seed=s); return ([b | dict(kind="pretrain")] if SETTINGS[run]["pretrain"] else []) + [b | dict(kind="main")]
    if stage in (None, "T10"): U += [net("T10", r, 5, f, o, s) for s in SEEDS for r in RUNS for f in FOLDS for o in OFFSETS]
    if stage in (None, "T11"): U += [net("T11", r, n, f, o, s) for s in SEEDS for n in SIZES[:4] for r in CURVE for f in FOLDS for o in OFFSETS]
    if stage in (None, "GB"): U += [[dict(stage="GB", run=x, kind="boosting", n=5, fold=f, offset=o)] for x in FILTERS for f in FOLDS for o in OFFSETS]
    for u in U:
        for j in u: j["id"] = job_id(**j)
    return U
def jobs(stage=None): return [j for u in units(stage) for j in u]
def outputs(j): return (RUNS.get(j["run"], (j["run"],)) if j["n"] == 5 else (j["run"],)) if j["kind"] == "main" else ()
_c = {}
def job_config(j):
    """Everything that defines a job. Its hash is stored in the result."""
    tr, va, te = split(j["fold"]); s = subset(j["fold"], j["n"]); o = f"{j['offset']:.1f}"; filt = j["run"] if j["kind"] == "boosting" else "causal9"
    if not _c: _c.update(p=open(f"{_H}/configurations/protocol.sha256").read()[:16], t=K4.tensor_table())
    T = {m: (MAN["preprocessing"]["tensors"][o]["files_sha256"][f"{m}.npz"] if filt == "causal9" else _c["t"][filt][o][m]["sha256"])[:16] for m in [*s, va]}
    c = {k: v for k, v in j.items() if k in ("run", "kind", "fold", "offset", "seed", "n")} | dict(tag=TAG, training_matches=s, validation_match=va, test_matches=te, population="common", tensors=T, protocol=_c["p"], filter=filt)
    if j["kind"] == "boosting": return c | dict(model="GB2", seeds=SEEDS, settings=dict(max_iter=300, learning_rate=0.08))
    c |= dict(factors=SETTINGS[j["run"]], training=K3.PR["training"], pretraining={k: x for k, x in K3.PR["pretraining"].items() if isinstance(x, (int, float))})
    if j["kind"] == "main": c |= dict(selections=list(outputs(j)), encoder=job_id(**{**j, "kind": "pretrain"}) if SETTINGS[j["run"]]["pretrain"] else "none")
    return c
def folder(j): return f"{dict(pretrain=ENC, main=CKPT, boosting=f'{RES}/boosting')[j['kind']]}/{j['stage']}_{j['run']}/{j['id']}"
def is_done(j, deep=False):
    d = load(f"{folder(j)}/done.json")
    if not d or d["config_hash"] != config_hash(job_config(j)): return False
    return not deep or (os.path.exists(f"{folder(j)}/{d['file']}") and sha(f"{folder(j)}/{d['file']}") == d["sha256"])
class Lock(K3.Lock):
    def __init__(self, name="queue.lock"): self.p = f"{ROOT}/{name}"
write = lambda n, d: atomic(f"{ROOT}/{n}", "\ufeff" + __import__("pandas").DataFrame(d).to_csv(index=False, lineterminator="\n"))
