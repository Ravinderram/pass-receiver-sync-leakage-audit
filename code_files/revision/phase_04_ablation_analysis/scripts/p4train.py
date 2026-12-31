"""Pretraining and training for Phase 4.

The Phase 3 loops (p3train.run_pretrain, run_main) are used without any change. Only the functions that
they call for data, identity and storage are replaced, so an ablation can differ from Phase 3 in its
inputs and start weights and in nothing else. configurations/reference_retraining.json shows that the
same code with rule "none" gives exactly the Phase 3 weights again.
"""
from p4core import *
import p3train as T
import torch
torch.utils.deterministic.fill_uninitialized_memory = False       # saves about 20% of the GPU time; the weights stay bit-identical to Phase 3 (bench.py)
_norm, _fit = T.E.apply_normaliser, T.E.fit_normaliser; PP = T.PP; C = T.C; DEV = T.DEV
ACT = dict(rule="none", mean=None, filter="causal9", extra={})


def prepare(X, stats, rule, mean=None): return after(_norm(before(X, rule, mean), stats), rule)
def fit(X, rule="none"):
    """Statistics of the training matches. The ball numbers are not even computed for ball-free models."""
    s = _fit(before(X, rule) if rule == "R1" else X); return neutral_ball(s) if rule == "R1" else s
def _apply(X, stats): return prepare(X, stats, ACT["rule"], ACT["mean"])


@contextlib.contextmanager
def using(rule="none", filt="causal9", mean=None, **extra):
    old = dict(ACT); ACT.update(rule=rule, filter=filt, mean=mean, extra=extra)
    try: yield
    finally: ACT.update(old)


# ------------------------------------------------------- pretraining windows
def windows(match, filt="causal9"):
    """Phase 3 windows; for another filter the same frames, the same roles and the same targets rule, with inputs from that filter."""
    w = T_windows(match)
    if filt == "causal9": return w
    f = f"{CACHE}/pretrain_windows_{filt}_{match}.npz"; cfg = config_hash(dict(tag=TAG, match=match, filter=filt, base=str(w["config"]), version=1))
    if os.path.exists(f):
        with np.load(f) as z:
            if str(z["config"]) == cfg: return {k: z[k] for k in z.files}
    raise RuntimeError(f"pretraining windows for {filt}, {match} are missing; run prepare_filters.py")
T_windows = T.windows
def pretrain_data(fold):
    """Windows of the training matches only, selection as in Phase 3."""
    key = (fold, ACT["filter"])
    if key not in _pw:
        _pw.clear(); tr = split(fold)[0]; k = max(1, T.PT["windows_requested"] // len(tr)) // 2; P = [(lambda w: (w["X"][w["draw"][:, 1] < k], w["Y"][w["draw"][:, 1] < k]))(windows(m, ACT["filter"])) for m in tr]; _pw[key] = np.concatenate([p[0] for p in P]), np.concatenate([p[1] for p in P]), tr
    return _pw[key]
_pw = {}


# ------------------------------------------------- connect to the Phase 3 loops
def _dump(path, o): dump(path, o | ACT["extra"])
T.E.apply_normaliser = _apply; T.E.fit_normaliser = lambda X, per_type=None: fit(X, ACT["rule"])
T.development = lambda fold, offset, population="common": development(fold, offset, ACT["filter"]); T.pretrain_data = pretrain_data; T.job_config = lambda j: job_config(j); T.folder = lambda j: folder(j); T.dump = _dump


def run_pretrain(j, **k):
    v = spec(j); note = {} if v["ablation"] == "none" else dict(constant_velocity_note="the constant-velocity check uses ablated inputs and is not used")
    with using(v["ablation"], v["filter"], exp=j["exp"], ablation=v["ablation"], filter=v["filter"], **note): return T.run_pretrain(j, **k)
def run_main(j, encoder="job", **k):
    v = spec(j); state = es = None
    if v["pretraining"] and encoder == "job":
        q = dict(exp=j["exp"], kind="pretrain", fold=j["fold"], offset=j["offset"], seed=j["encoder_seed"]); q["id"] = job_id(**q)
        if not is_done(q, deep=True): raise RuntimeError("the encoder of this run is missing or damaged")
        e = load(f"{folder(q)}/done.json"); state, es = T.load_pt(f"{folder(q)}/encoder.pt"), e["sha256"]; assert set(e["matches_read"]) == set(split(j["fold"])[0]) and e["ablation"] == v["ablation"] and e["filter"] == v["filter"]
    elif encoder != "job": state = encoder
    if not v["pretraining"] and state is not None: raise RuntimeError("this experiment must start from random weights")
    with using(v["ablation"], v["filter"], exp=j["exp"], ablation=v["ablation"], filter=v["filter"], encoder_file_sha256=es):
        if es: assert e["standardisation"] == T.statistics_for(j["fold"], j["offset"])
        return T.run_main(j, encoder=state, **k)


def predict(model, stats, X, rule="none", mean=None):
    """Logits with test-time averaging, exactly as in Phase 3, for inputs changed by `rule`."""
    with using(rule, mean=mean): return T.logits(model, stats, X)


# ------------------------------------------------------- gradient boosting
GB1_NAMES = ["distance to passer", "angle from passer", "distance to nearest opponent", "opponents in lane", "speed", "distance moved in the window", "ahead of passer", "distance to goal line"]
PV_NAMES = ["vx", "vy", "vx relative to passer", "vy relative to passer", "passer vx", "passer vy", "moved x in the window", "moved y in the window"]
BALL_NAMES = ["candidate distance to ball", "passer distance to ball", "ball x relative to passer", "ball y relative to passer", "candidate x relative to ball", "candidate y relative to ball", "ball vx", "ball vy", "ball speed", "cosine of ball movement and direction to candidate", "distance of candidate from the ball's line of movement", "change of candidate-ball distance in the window", "ball moved x in the window", "ball moved y in the window", "ball moved x in the last step", "ball moved y in the last step"]
def boosting_features(X, kind):
    """(n, 10, k). The original eight features first, then player velocity (GB1V, GB2), then ball features (GB2). Everything is read from the 13 steps of the window."""
    import step7_baselines as B
    F = B.candidate_features(X); z = X[:, -1]; a = X[:, 0]; m, p, b = z[:, 1:11], z[:, :1], z[:, 22:23]; one = lambda v: np.broadcast_to(v, m.shape[:2]); pv = [m[..., 2], m[..., 3], m[..., 2] - p[..., 2], m[..., 3] - p[..., 3], one(p[..., 2]), one(p[..., 3]), m[..., 0] - a[:, 1:11, 0], m[..., 1] - a[:, 1:11, 1]]; ex = pv
    if kind == "GB2":
        r = m[..., :2] - b[..., :2]; d = np.linalg.norm(r, axis=2); v = b[..., 2:4]; s = np.linalg.norm(v, axis=2); e = 1e-6; dot = (r * v).sum(2); cr = np.abs(r[..., 0] * v[..., 1] - r[..., 1] * v[..., 0]) / (s + e); d0 = np.linalg.norm(a[:, 1:11, :2] - a[:, 22:23, :2], axis=2); l = X[:, -2, 22:23]
        ex = pv + [d, one(np.linalg.norm(p[..., :2] - b[..., :2], axis=2)), one(b[..., 0] - p[..., 0]), one(b[..., 1] - p[..., 1]), r[..., 0], r[..., 1], one(v[..., 0]), one(v[..., 1]), one(s), dot / (d * s + e), cr, d - d0, one(b[..., 0] - a[:, 22:23, 0]), one(b[..., 1] - a[:, 22:23, 1]), one(b[..., 0] - l[..., 0]), one(b[..., 1] - l[..., 1])]
    return np.concatenate([F, np.stack(ex, 2)], 2).astype(np.float64)
def run_boosting(j):
    """Original settings, ten seeds; fits only."""
    import pickle; from sklearn.ensemble import HistGradientBoostingClassifier as HGB; import step7_baselines as B
    c = job_config(j); d = folder(j); t0 = time.time(); tr, _ = development(j["fold"], j["offset"]); F = boosting_features(tr["X"], j["exp"]); n, k, f = F.shape; y = np.zeros(n * k, int); y[np.arange(n) * k + tr["y"]] = 1; keep = B.present_mask(tr["X"]).reshape(-1)
    M = {s: HGB(max_iter=300, learning_rate=0.08, random_state=s).fit(F.reshape(n * k, f)[keep], y[keep]) for s in SEEDS}
    atomic(f"{d}/models.pkl", pickle.dumps(M)); o = dict(file="models.pkl", sha256=sha(f"{d}/models.pkl"), config_hash=config_hash(c), config=c, exp=j["exp"], features=GB1_NAMES + PV_NAMES + (BALL_NAMES if j["exp"] == "GB2" else []), matches_read=sorted(set(tr["match"].tolist())), candidate_rows=int(keep.sum()), trees={s: int(m.n_iter_) for s, m in M.items()}, seconds=time.time() - t0, finished=now()); dump(f"{d}/done.json", o); return o
def boosting_prob(models, X, kind, seed):
    import step7_baselines as B
    F = boosting_features(X, kind); pr = B.present_mask(X); p = models[seed].predict_proba(F.reshape(-1, F.shape[2]))[:, 1].reshape(len(X), 10); p = np.where(pr, p, 0.0); return p / np.clip(p.sum(1, keepdims=True), 1e-12, None)


def run(j, report=lambda **k: None): return dict(pretrain=lambda: run_pretrain(j, report=report), main=lambda: run_main(j, report=report), boosting=lambda: run_boosting(j))[j["kind"]]()
