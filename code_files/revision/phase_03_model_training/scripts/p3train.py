"""Pretraining and training. Same steps, order and random numbers as experiment.fit_model; data stay on the GPU."""
import os; os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from p3core import *
sys.path[:0] = [f"{P1}/code"]
import numpy as np, torch, torch.nn as nn
import preprocessing as PP                                        # puts the project folder on the path
import experiment as E
from step8_model import PassReceiverNet, count_params
from step11_pretrain import TrajectoryHead
C = PP.C
def _no(*a, **k): raise RuntimeError("the original encoder, checkpoints and caches must not be used")
E._pretrained_state = E.get_or_train = E.load_split = E.ensure_datasets = E.load_match_arrays = _no
torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.use_deterministic_algorithms(True)
DEV = torch.device(os.environ.get("P3_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")); T_ = PR["training"]; PT = PR["pretraining"]
assert (C.LR, C.EPOCHS, C.PATIENCE, C.AUGMENT_MIRROR, C.TTA_MIRROR, C.USE_EDGE_ATTENTION, C.NORMALISE_PER_TYPE) == (T_["learning_rate"], T_["max_epochs"], T_["patience"], True, True, True, True) and count_params(PassReceiverNet()) == PR["model"]["parameters"]


CHUNK = 256                                                       # evaluation in small parts: 0.5 GB instead of 4.3 GB of GPU memory
if DEV.type == "cuda": torch.cuda.set_per_process_memory_fraction(0.35)
def mirror(X): X = X.clone(); X[..., 1] *= -1.0; X[..., 3] *= -1.0; return X
def gpu(a): return torch.tensor(a).to(DEV)
def tta(model, X, Xm): return torch.cat([(model(a) + model(b)) / 2.0 for a, b in zip(X.split(CHUNK), Xm.split(CHUNK))])
def plain(model, X): return torch.cat([model(a) for a in X.split(CHUNK)])


def epoch_order(n):
    """The permutation DataLoader(shuffle=True) of torch 2.5 would draw: one unused seed, then the sampler seed."""
    torch.empty((), dtype=torch.int64).random_(); s = int(torch.empty((), dtype=torch.int64).random_().item()); return torch.randperm(n, generator=torch.Generator().manual_seed(s))


def save_pt(path, o): b = io.BytesIO(); torch.save(o, b); b = b.getvalue(); atomic(path, b); atomic(path + ".sha256", hashlib.sha256(b).hexdigest())
def load_pt(path):
    """None if the file is missing or damaged."""
    try: return torch.load(path, map_location="cpu", weights_only=True) if sha(path) == open(path + ".sha256").read() else None
    except Exception: return None


# ------------------------------------------------------------- pretraining
def windows(match, per_half=2500):
    """Random in-play windows, as step11 builds them, on past-only filtered data and with the corrected window."""
    f = f"{CACHE}/pretrain_windows_{match}.npz"; cfg = config_hash(dict(tag=TAG, match=match, per_half=per_half, seed=PT["window_sampling_seed"], steps=PP.OFFSETS_CORRECTED.tolist(), ahead=25, filter=9))
    if os.path.exists(f):
        with np.load(f) as z:
            if str(z["config"]) == cfg: return {k: z[k] for k in z.files}
    raw = PP.load_raw(match); X, Y, D = [], [], []; ah = int(C.PRETRAIN_HORIZON_S * C.FRAMERATE); rng = np.random.default_rng([PT["window_sampling_seed"], MATCHES.index(match)])
    for hi, h in enumerate(PP.HALVES):
        s = PP.smooth(raw[h], "causal"); n = len(s["Ball"][0])
        for d, t in enumerate(rng.integers(38, n - ah - 1, per_half)):
            b = s["Ball"][0][t, 0]
            if np.isnan(b[0]): continue
            dist = {k: np.linalg.norm(s[k][0][t] - b, axis=1) for k in ("Home", "Away")}; near = {k: np.nanmin(v) if np.isfinite(v).any() else np.inf for k, v in dist.items()}; mine = "Home" if near["Home"] <= near["Away"] else "Away"
            if near[mine] > 5.0: continue
            theirs = "Away" if mine == "Home" else "Home"; on = int(np.nanargmin(dist[mine])); mates = np.where(~np.isnan(s[mine][0][t, :, 0]))[0]; mates = mates[mates != on]; opps = np.where(~np.isnan(s[theirs][0][t, :, 0]))[0]
            if not len(mates): continue
            sg = raw[h]["sign_past"][t] * (1 if mine == "Home" else -1); x, _, _, st = PP.build_window(s, sg, on, mates[0], mine, theirs, t, t, PP.OFFSETS_CORRECTED)      # the first team-mate is a placeholder, no label is kept
            if st != "ok" or sg == 0: continue
            y = np.zeros((C.N_OBJECTS, 2), np.float32); mv = lambda k, i: (s[k][0][t + ah, i] - s[k][0][t, i]) * sg; y[0] = mv(mine, on); y[1:1 + len(mates)] = mv(mine, mates); y[11:11 + len(opps)] = mv(theirs, opps); y[22] = mv("Ball", 0)
            if np.isnan(y).any(): continue
            X.append(x); Y.append(y); D.append((hi, d, t))
    o = dict(X=np.stack(X), Y=np.stack(Y), draw=np.array(D), config=np.array(cfg)); b = io.BytesIO(); np.savez(b, **o); atomic(f, b.getvalue()); return o


_pw = {}
def pretrain_data(fold):
    """Windows of the training matches only."""
    if fold not in _pw:
        _pw.clear(); tr = split(fold)[0]; k = max(1, PT["windows_requested"] // len(tr)) // 2; P = [(lambda w: (w["X"][w["draw"][:, 1] < k], w["Y"][w["draw"][:, 1] < k]))(windows(m)) for m in tr]; _pw[fold] = np.concatenate([p[0] for p in P]), np.concatenate([p[1] for p in P]), tr
    return _pw[fold]


def statistics_for(fold, offset, population="common"): return E.fit_normaliser(development(fold, offset, population)[0]["X"])


def run_pretrain(j, epochs=None, report=lambda **k: None, out=None):
    c = job_config(j); h = config_hash(c); d = out or folder(j); t0 = time.time(); X, Y, used = pretrain_data(j["fold"]); stats = statistics_for(j["fold"], j["offset"], "eligible" if j["fold"] == "original" else "common")
    E.seed_everything(j["seed"]); torch.cuda.reset_peak_memory_stats() if DEV.type == "cuda" else None; model = TrajectoryHead().to(DEV); opt = torch.optim.Adam(model.parameters(), lr=PT["learning_rate"]); X = gpu(E.apply_normaliser(X, stats)); Y = gpu(Y); nv = len(X) // 10; Xv, Yv, Xt, Yt = X[:nv], Y[:nv], X[nv:], Y[nv:]; hist = []; v = lambda P, Q, p: float((((P - Q).norm(dim=-1) * p).sum() / p.sum()).item()); cvv = Xv[:, -1, :, 2:4] * torch.cat([gpu(np.float32(stats["sd_p"][2:4])).expand(22, 2), gpu(np.float32(stats["sd_b"][2:4]))[None]]) + torch.cat([gpu(np.float32(stats["mu_p"][2:4])).expand(22, 2), gpu(np.float32(stats["mu_b"][2:4]))[None]])
    for ep in range(epochs or PT["epochs"]):
        model.train(); tot = torch.zeros((), device=DEV)
        for i in epoch_order(len(Xt)).to(DEV).split(PT["batch_size"]):
            opt.zero_grad(); p, pres = model(Xt[i]); loss = (((p - Yt[i]) ** 2).sum(-1) * pres).sum() / pres.sum(); loss.backward(); opt.step(); tot += loss.detach() * len(i)
        model.eval()
        with torch.no_grad(): p, pres = (torch.cat(z) for z in zip(*[model(a) for a in Xv.split(CHUNK)])); hist.append(dict(epoch=ep, train_loss=float(tot) / len(Xt), check_error_m=v(p, Yv, pres), constant_velocity_error_m=v(cvv, Yv, pres)))
        if not np.isfinite(hist[-1]["train_loss"]): raise FloatingPointError("pretraining loss is not finite")
        report(epoch=ep, train_loss=hist[-1]["train_loss"])
    save_pt(f"{d}/encoder.pt", {k: t.detach().cpu() for k, t in model.net.state_dict().items()}); o = dict(file="encoder.pt", sha256=sha(f"{d}/encoder.pt"), config_hash=h, config=c, matches_read=used, windows=len(X), training_windows=len(Xt), standardisation=stats, history=hist, epochs_run=len(hist), seconds=time.time() - t0, gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if DEV.type == "cuda" else 0, finished=now()); dump(f"{d}/done.json", o); return o


# ---------------------------------------------------------------- training
def checks(model, lg, present):
    p = lg.softmax(1)
    if not torch.isfinite(lg).all() or (p.sum(1) - 1).abs().max() > 1e-4: raise FloatingPointError("invalid probabilities")
    if (p[~present] > 0).any(): raise RuntimeError("an absent player received a probability")


def run_main(j, epochs=None, report=lambda **k: None, stop_after=None, encoder="job", out=None):
    """Train one model. Resumes from last.pt if its configuration hash is right. Reads training and validation matches only."""
    c = job_config(j); h = config_hash(c); d = out or folder(j); t0 = time.time(); pop = "eligible" if j["fold"] == "original" else "common"; tr, va = development(j["fold"], j["offset"], pop); stats = E.fit_normaliser(tr["X"]); es = eh = None
    if encoder == "job":
        q = dict(kind="pretrain", fold=j["fold"], offset=j["offset"], seed=j["encoder_seed"]); q["id"] = job_id(**q)
        if not is_done(q, deep=True): raise RuntimeError("the encoder of this run is missing or damaged")
        e = load(f"{folder(q)}/done.json"); eh = e["sha256"]; es = load_pt(f"{folder(q)}/encoder.pt"); assert e["standardisation"] == stats and set(e["matches_read"]) == set(split(j["fold"])[0])
    elif encoder is not None: es = encoder
    E.seed_everything(j["seed"]); np.random.seed(j["seed"]); torch.cuda.reset_peak_memory_stats() if DEV.type == "cuda" else None; n = len(tr["y"]); X = gpu(E.apply_normaliser(tr["X"], stats)); Xm = mirror(X); XX = torch.cat([X, Xm]); yy = gpu(np.r_[tr["y"], tr["y"]]); y = yy[:n]; V = gpu(E.apply_normaliser(va["X"], stats)); Vm = mirror(V); yv = gpu(va["y"]); pv = V[:, -1, 1:11, C.IDX_PRESENT] > .5
    model = PassReceiverNet(); es and model.load_state_dict(es, strict=False); model = model.to(DEV); opt = torch.optim.Adam(model.parameters(), lr=T_["learning_rate"]); lossf = nn.CrossEntropyLoss(); s = dict(epoch=0, best=-1.0, best_epoch=-1, best_state=None, since=0, history=[], seconds=0.0, resumed=0); last = f"{d}/last.pt"; r = load_pt(last)
    if r and r["config_hash"] == h: model.load_state_dict(r["model"]); opt.load_state_dict(r["optimiser"]); torch.set_rng_state(r["rng"]); s = r["state"]; s["resumed"] += 1; torch.cuda.set_rng_state(r["rng_cuda"]) if DEV.type == "cuda" else None
    elif os.path.exists(last): s["damaged_checkpoint_ignored"] = True
    cap = epochs or T_["max_epochs"]; stopped = s["since"] >= T_["patience"]; base = s["seconds"]
    while s["epoch"] < cap and not stopped:
        te = time.time(); model.train(); tot = torch.zeros((), device=DEV); gn = torch.zeros((), device=DEV)
        for i in epoch_order(len(XX)).to(DEV).split(T_["batch_size"]):
            opt.zero_grad(); loss = lossf(model(XX[i]), yy[i]); loss.backward(); gn = torch.maximum(gn, torch.stack([q.grad.norm() for q in model.parameters()]).norm()); opt.step(); tot += loss.detach() * len(i)
        model.eval()
        with torch.no_grad(): lt = plain(model, X); lv = tta(model, V, Vm); checks(model, lv, pv); o = lv.argsort(dim=1, descending=True, stable=True); row = dict(epoch=s["epoch"], train_loss=float(tot) / len(XX), val_loss=float(lossf(lv, yv)), train_top1=float((lt.argmax(1) == y).float().mean()), val_top1=float((lv.argmax(1) == yv).float().mean()), val_top3=float((o[:, :3] == yv[:, None]).any(1).float().mean()), learning_rate=opt.param_groups[0]["lr"], max_gradient_norm=float(gn), distinct_predictions=int(lv.argmax(1).unique().numel()))
        if not np.isfinite([row["train_loss"], row["val_loss"], row["max_gradient_norm"]]).all(): raise FloatingPointError(f"not finite in epoch {s['epoch']}")
        if row["val_top1"] > s["best"]: s.update(best=row["val_top1"], best_epoch=s["epoch"], best_state={k: t.detach().cpu().clone() for k, t in model.state_dict().items()}, since=0)
        else: s["since"] += 1
        row.update(seconds=time.time() - te, gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if DEV.type == "cuda" else 0); s["history"].append(row); s["epoch"] += 1; s["seconds"] = base + time.time() - t0; stopped = s["since"] >= T_["patience"]
        save_pt(last, dict(config_hash=h, model={k: t.detach().cpu() for k, t in model.state_dict().items()}, optimiser=opt.state_dict(), rng=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state() if DEV.type == "cuda" else torch.zeros(1), state=s)); report(epoch=row["epoch"], train_loss=row["train_loss"], val_top1=row["val_top1"], best_val_top1=s["best"], gpu_mb=row["gpu_mb"])
        if stop_after and s["epoch"] >= stop_after: return None
    save_pt(f"{d}/best.pt", s["best_state"]); model.load_state_dict(load_pt(f"{d}/best.pt")); model.eval()
    with torch.no_grad(): again = float((tta(model, V, Vm).argmax(1) == yv).float().mean())
    if again != s["best"]: raise RuntimeError(f"restored checkpoint gives {again}, expected {s['best']}")
    if max(r["distinct_predictions"] for r in s["history"]) < 2: raise RuntimeError("the model always predicts the same slot")
    o = dict(file="best.pt", sha256=sha(f"{d}/best.pt"), config_hash=h, config=c, encoder_sha256=eh, matches_read=sorted(split(j["fold"])[0] + [split(j["fold"])[1]]), standardisation=stats, training_passes=n, validation_passes=len(yv), best_epoch=s["best_epoch"], epochs_run=s["epoch"], stopped_early=stopped, best_val_top1=s["best"], history=s["history"], resumed=s["resumed"], seconds=s["seconds"], gpu_mb=s["history"][-1]["gpu_mb"], finished=now()); dump(f"{d}/done.json", o); [os.remove(last + x) for x in ("", ".sha256") if os.path.exists(last + x)]; return o


def load_model(d):
    i = load(f"{d}/done.json"); w = load_pt(f"{d}/best.pt")
    if w is None or sha(f"{d}/best.pt") != i["sha256"]: raise RuntimeError(f"damaged checkpoint in {d}")
    m = PassReceiverNet(); m.load_state_dict(w); return m.to(DEV).eval(), i["standardisation"], i


def logits(model, stats, X):
    with torch.no_grad(): X = gpu(E.apply_normaliser(X, stats)); return tta(model, X, mirror(X)).cpu().numpy().astype(np.float64)


# ------------------------------------------------------- gradient boosting
def run_boosting(j):
    """Original features and settings. Fits only; predictions are made by the evaluation script."""
    import pickle, warnings; from sklearn.ensemble import HistGradientBoostingClassifier as HGB; import step7_baselines as B
    c = job_config(j); d = folder(j); t0 = time.time(); orig = j["fold"] == "original"; tr, va = development(j["fold"], j["offset"], "eligible" if orig else "common"); tr = join([tr, va]) if orig else tr; F = B.candidate_features(tr["X"]); n, k, f = F.shape; y = np.zeros(n * k, int); y[np.arange(n) * k + tr["y"]] = 1; keep = B.present_mask(tr["X"]).reshape(-1); M = {}
    for s in ([0] if orig else SEEDS): M[s] = HGB(max_iter=300, learning_rate=0.08, random_state=s).fit(F.reshape(n * k, f)[keep], y[keep])
    atomic(f"{d}/models.pkl", pickle.dumps(M)); o = dict(file="models.pkl", sha256=sha(f"{d}/models.pkl"), config_hash=config_hash(c), config=c, matches_read=sorted(set(tr["match"].tolist())), candidate_rows=int(keep.sum()), trees={s: int(m.n_iter_) for s, m in M.items()}, seconds=time.time() - t0, finished=now()); dump(f"{d}/done.json", o); return o
