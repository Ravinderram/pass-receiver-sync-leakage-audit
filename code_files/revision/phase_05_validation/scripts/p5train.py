"""Training for Phase 5. Same steps, order and random numbers as Phase 3 (p3train), with the six factors of step12_ablation.py as switches.

tests/test_training.py shows that all factors on gives exactly the Phase 3 weights and that the plain setting equals experiment.fit_model.
"""
from p5core import *
import p3train as T
import torch, torch.nn as nn
from p3train import E, gpu, mirror, tta, plain, epoch_order, save_pt, load_pt, PassReceiverNet, TrajectoryHead, T_, PT, DEV, C, CHUNK
torch.utils.deterministic.fill_uninitialized_memory = False       # faster, bit-identical (Phase 4)


def statistics(X, setting): return E.fit_normaliser(inputs(X, setting), per_type=SETTINGS[setting]["pertype"])
def prepare(X, setting, stats): return E.apply_normaliser(inputs(X, setting), stats)
def scores(model, X, averaged): return tta(model, X, mirror(X)) if averaged else plain(model, X)


_w = {}
def windows(fold, n):
    """Unlabelled windows of the n training matches only, from the Phase 3 cache: 20,000 requested, at most 5,000 per match."""
    if (fold, n) not in _w:
        _w.clear(); k = min(2500, PT["windows_requested"] // n // 2); P = []
        for m in subset(fold, n): w = T.windows(m); q = w["draw"][:, 1] < k; P.append((w["X"][q], w["Y"][q]))
        _w[fold, n] = np.concatenate([p[0] for p in P]), np.concatenate([p[1] for p in P])
    return _w[fold, n]


def run_pretrain(j, epochs=None, out=None):
    c = job_config(j); d = out or folder(j); t0 = time.time(); fl = SETTINGS[j["run"]]; X, Y = windows(j["fold"], j["n"]); stats = statistics(development(j["fold"], j["offset"], j["n"])[0]["X"], j["run"])
    E.seed_everything(j["seed"]); model = TrajectoryHead(); model.net.edge_attention = fl["edge"]; model = model.to(DEV); opt = torch.optim.Adam(model.parameters(), lr=PT["learning_rate"]); X = gpu(prepare(X, j["run"], stats)); Y = gpu(Y); nv = len(X) // 10; Xv, Yv, Xt, Yt = X[:nv], Y[:nv], X[nv:], Y[nv:]; H = []
    for ep in range(epochs or PT["epochs"]):
        model.train(); tot = torch.zeros((), device=DEV)
        for i in epoch_order(len(Xt)).to(DEV).split(PT["batch_size"]): opt.zero_grad(); p, pres = model(Xt[i]); loss = (((p - Yt[i]) ** 2).sum(-1) * pres).sum() / pres.sum(); loss.backward(); opt.step(); tot += loss.detach() * len(i)
        H.append(float(tot) / len(Xt))
        if not np.isfinite(H[-1]): raise FloatingPointError("pretraining loss is not finite")
    model.eval()
    with torch.no_grad(): p, pres = (torch.cat(z) for z in zip(*[model(a) for a in Xv.split(CHUNK)])); err = float((((p - Yv).norm(dim=-1) * pres).sum() / pres.sum()).item())
    save_pt(f"{d}/encoder.pt", {k: t.detach().cpu() for k, t in model.net.state_dict().items()}); o = dict(file="encoder.pt", sha256=sha(f"{d}/encoder.pt"), config_hash=config_hash(c), config=c, matches_read=subset(j["fold"], j["n"]), windows=len(X), standardisation=stats, train_loss=H, check_error_m=err, epochs_run=len(H), seconds=time.time() - t0, finished=now()); dump(f"{d}/done.json", o); return o


def run_main(j, epochs=None, encoder="job", out=None):
    """One training run. For each selection the epoch with the best validation top-1 is kept; a selection stops after 8 epochs without improvement, as if it were alone."""
    c = job_config(j); d = out or folder(j); t0 = time.time(); fl = SETTINGS[j["run"]]; sel = outputs(j); tr, va = development(j["fold"], j["offset"], j["n"]); stats = statistics(tr["X"], j["run"]); es = eh = None
    if fl["pretrain"] and encoder == "job":
        q = {**j, "kind": "pretrain"}; q["id"] = job_id(**q)
        if not is_done(q, deep=True): raise RuntimeError("the encoder of this run is missing or damaged")
        e = load(f"{folder(q)}/done.json"); eh = e["sha256"]; es = load_pt(f"{folder(q)}/encoder.pt"); assert e["standardisation"] == stats and e["matches_read"] == subset(j["fold"], j["n"])
    elif encoder not in ("job", None): es = encoder
    E.seed_everything(j["seed"]); np.random.seed(j["seed"]); X = gpu(prepare(tr["X"], j["run"], stats)); y = gpu(tr["y"]); n = len(y)
    if fl["mirror_train"]: X = torch.cat([X, mirror(X)]); y = torch.cat([y, y])
    V = gpu(prepare(va["X"], j["run"], stats)); yv = gpu(va["y"]); pv = V[:, -1, 1:11, C.IDX_PRESENT] > .5; model = PassReceiverNet(edge_attention=fl["edge"]); es and model.load_state_dict(es, strict=False); model = model.to(DEV); opt = torch.optim.Adam(model.parameters(), lr=T_["learning_rate"]); lossf = nn.CrossEntropyLoss()
    S = {s: dict(best=-1.0, best_epoch=-1, since=0, epochs_run=0, state=None) for s in sel}; H = []; kinds = max(1, 0); live = lambda s: S[s]["since"] < T_["patience"]
    for ep in range(epochs or T_["max_epochs"]):
        if not any(map(live, sel)): break
        model.train(); tot = torch.zeros((), device=DEV)
        for i in epoch_order(len(X)).to(DEV).split(T_["batch_size"]): opt.zero_grad(); loss = lossf(model(X[i]), y[i]); loss.backward(); opt.step(); tot += loss.detach() * len(i)
        model.eval(); row = dict(epoch=ep, train_loss=float(tot) / len(X))
        for s in filter(live, sel):
            with torch.no_grad(): lv = scores(model, V, SETTINGS[s]["tta"]); T.checks(model, lv, pv); a = float((lv.argmax(1) == yv).float().mean()); row[f"val_{s}"] = a; row[f"val_loss_{s}"] = float(lossf(lv, yv)); kinds = max(kinds, int(lv.argmax(1).unique().numel()))
            q = S[s]; q["epochs_run"] = ep + 1
            if a > q["best"]: q.update(best=a, best_epoch=ep, since=0, state={k: t.detach().cpu().clone() for k, t in model.state_dict().items()})
            else: q["since"] += 1
        if not np.isfinite([v for v in row.values()]).all(): raise FloatingPointError(f"not finite in epoch {ep}")
        H.append(row)
    if kinds < 2: raise RuntimeError("the model always predicts the same slot")
    save_pt(f"{d}/best.pt", {s: q["state"] for s, q in S.items()}); W = load_pt(f"{d}/best.pt")
    for s in sel:
        model.load_state_dict(W[s]); model.eval()
        with torch.no_grad(): again = float((scores(model, V, SETTINGS[s]["tta"]).argmax(1) == yv).float().mean())
        if again != S[s]["best"]: raise RuntimeError(f"restored checkpoint gives {again}, expected {S[s]['best']}")
    o = dict(file="best.pt", sha256=sha(f"{d}/best.pt"), config_hash=config_hash(c), config=c, encoder_sha256=eh, matches_read=[*subset(j["fold"], j["n"]), split(j["fold"])[1]], standardisation=stats, training_passes=n, training_rows=len(y), validation_passes=len(yv), selections={s: {k: v for k, v in q.items() if k != "state"} for s, q in S.items()}, history=H, seconds=time.time() - t0, gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if DEV.type == "cuda" else 0, finished=now()); dump(f"{d}/done.json", o); return o


def load_models(j, d=None):
    d = d or folder(j); i = load(f"{d}/done.json"); W = load_pt(f"{d}/best.pt")
    if W is None or sha(f"{d}/best.pt") != i["sha256"]: raise RuntimeError(f"damaged checkpoint in {d}")
    M = {}
    for s, w in W.items(): m = PassReceiverNet(edge_attention=SETTINGS[j["run"]]["edge"]); m.load_state_dict(w); M[s] = m.to(DEV).eval()
    return M, i
def predict(model, X, setting, stats, averaged=None):
    with torch.no_grad(): return scores(model, gpu(prepare(X, setting, stats)), SETTINGS[setting]["tta"] if averaged is None else averaged).cpu().numpy().astype(np.float64)


def run_boosting(j):
    """GB2 of Phase 4 on the tensors of another filter: same features, settings and ten seeds. Fits only."""
    import pickle, p4train as Q; from sklearn.ensemble import HistGradientBoostingClassifier as HGB; import step7_baselines as B
    c = job_config(j); d = folder(j); t0 = time.time(); tr, _ = K4.development(j["fold"], j["offset"], j["run"]); F = Q.boosting_features(tr["X"], "GB2"); n, k, f = F.shape; y = np.zeros(n * k, int); y[np.arange(n) * k + tr["y"]] = 1; keep = B.present_mask(tr["X"]).reshape(-1)
    M = {s: HGB(max_iter=300, learning_rate=0.08, random_state=s).fit(F.reshape(n * k, f)[keep], y[keep]) for s in SEEDS}
    atomic(f"{d}/models.pkl", pickle.dumps(M)); o = dict(file="models.pkl", sha256=sha(f"{d}/models.pkl"), config_hash=config_hash(c), config=c, features=int(f), matches_read=sorted(set(tr["match"].tolist())), candidate_rows=int(keep.sum()), trees={s: int(m.n_iter_) for s, m in M.items()}, seconds=time.time() - t0, finished=now()); dump(f"{d}/done.json", o); return o
def run(j): return dict(pretrain=run_pretrain, main=run_main, boosting=run_boosting)[j["kind"]](j)
