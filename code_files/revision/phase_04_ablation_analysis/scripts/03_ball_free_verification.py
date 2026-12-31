"""Changes the raw ball track, rebuilds the complete ball-free input and compares inputs, candidates and predictions.
Uses the trained R1 model that never saw the match if it exists, otherwise a short training run (fold 1, no held-out data)."""
from p4train import *
import pandas as pd, shutil
import prepare_filters as F
N, NW = 15, 40; G = np.random.default_rng(4); R = []
def model_for(match, o):
    f = next(k for k in FOLDS if split(k)[2] == [match]); d = f"{CKPT}/R1/{job_id('R1', 'main', f, o, 0)}"
    if os.path.exists(f"{d}/done.json"): return (*T.load_model(d)[:2], "trained R1 model")
    global _s
    if "_s" not in globals(): j = dict(exp="R1", kind="main", fold=1, offset=0.4, seed=0, encoder_seed=0); j["id"] = job_id(**j); D = f"{CACHE}/verify"; run_main(j, epochs=3, encoder=T.TrajectoryHead().net.state_dict(), out=D); _s = T.load_model(D)[:2]; shutil.rmtree(D)
    return (*_s, "short test run")
def full_for(match, o): return T.load_model(f"{P3}/checkpoints/main_fold{next(k for k in FOLDS if split(k)[2] == [match])}_off{o:.1f}_seed0")[:2]
def change(b, k):
    """b: (T, 1, 2) raw ball positions."""
    t = np.arange(len(b))[:, None, None] / 25
    return {"other trajectory": lambda: np.concatenate([20 * np.sin(1.3 * t + 1), 15 * np.cos(0.9 * t)], 2), "random positions": lambda: G.uniform((-52, -34), (52, 34), b.shape), "reversed movement": lambda: b[::-1].copy(), "stationary ball": lambda: np.broadcast_to(b[:1], b.shape).copy(), "synthetic straight line": lambda: np.concatenate([-50 + 4 * t, 30 - 2 * t], 2)}[k]()
KINDS = ("other trajectory", "random positions", "reversed movement", "stationary ball", "synthetic straight line", "random velocities")
def build(cl, r, sg, at): mine = r["team_slot"]; return PP.build_window(cl, sg, int(r["passer_slot"]), int(r["recipient_slot"]), mine, "Away" if mine == "Home" else "Home", at, at, PP.OFFSETS_CORRECTED)
def smooth(raw): return PP.smooth(raw, "causal")
P = lambda m, st, X, rule: T.torch.softmax(T.torch.tensor(predict(m, st, X, rule)), 1).numpy()
for match in MATCHES:
    raw = PP.load_raw(match); raw.pop("_match")
    for o in OFFSETS:
        d = match_arrays(match, o); idx = np.sort(G.choice(len(d["y"]), N, replace=False)); tb = K3._seen["table"].loc[match].loc[d["pass_row"][idx]].to_dict("records"); m, st, which = model_for(match, o); fm, fst = full_for(match, o); S = []
        for r in tb: h = r["half"]; cut = int(r["sync_frame"]) - round(25 * o); lo = max(0, cut - 80); S.append(({k: raw[h][k][lo:cut + 1] for k in ("Home", "Away", "Ball")}, raw[h]["sign_past"][cut] * (1 if r["team_slot"] == "Home" else -1), cut - lo))
        W0 = [build(smooth(s), r, sg, at) for (s, sg, at), r in zip(S, tb)]; X0 = np.stack([w[0] for w in W0]); assert np.array_equal(X0, d["X"][idx]); Z0 = prepare(X0, st, "R1"); p0 = P(m, st, X0, "R1"); q0 = P(fm, fst, X0, "none")
        for k in (*KINDS, "control: one opponent moved 1 m", "control: passer velocity changed"):
            W = []
            for (s, sg, at), r in zip(S, tb):
                if k == "random velocities": c = smooth(s); c["Ball"] = (c["Ball"][0], G.normal(0, 12, c["Ball"][1].shape).astype(np.float32))
                elif k.startswith("control: one"): t = "Away" if r["team_slot"] == "Home" else "Home"; a = s[t].copy(); a[:, np.where(~np.isnan(a[-1, :, 0]))[0][0]] += 1.0; c = smooth(s | {t: a})
                elif k.startswith("control: passer"): c = smooth(s); v = c[r["team_slot"]][1].copy(); v[:, int(r["passer_slot"])] += 2.0; c[r["team_slot"]] = (c[r["team_slot"]][0], v)
                else: c = smooth(s | {"Ball": change(s["Ball"], k)})
                W.append(build(c, r, sg, at))
            X = np.stack([w[0] for w in W]); Z = prepare(X, st, "R1"); p = P(m, st, X, "R1"); q = P(fm, fst, X, "none"); di = float(np.abs(Z - Z0).max()); dp = float(np.abs(p - p0).max()); geo = bool(np.array_equal(X[:, :, :22, 9], X0[:, :, :22, 9])); cand = all(np.array_equal(a[2], b[2]) and a[1] == b[1] for a, b in zip(W, W0)); ctl = k.startswith("control")
            R.append(dict(part="supervised input", match_id=match, offset_s=o, change=k, passes=N, model=which, ball_free_input_max_change=di, player_geometry_identical=geo, candidates_identical=cand, ball_free_probability_max_change=dp, full_input_max_change=float(np.abs(X - X0).max()), full_model_probability_max_change=float(np.abs(q - q0).max()), passed=(di > .1 and dp > 1e-6) if ctl else (di == 0 and geo and cand and dp == 0 and np.abs(X - X0).max() > .1)))
    # pretraining windows: same frames and roles, other ball
    ref = {h: smooth({k: raw[h][k] for k in ("Home", "Away", "Ball")}) for h in PP.HALVES}; alt = {h: ref[h] | {"Ball": smooth({"Ball": change(raw[h]["Ball"], "other trajectory")} | {k: raw[h][k][:20] for k in ("Home", "Away")})["Ball"]} for h in PP.HALVES}; w = T_windows(match); pick = G.choice(len(w["X"]), NW, replace=False); X1 = []
    for i in pick:
        hi, _, t = w["draw"][i]; h = PP.HALVES[hi]; s = ref[h]; b = s["Ball"][0][t, 0]; near = {k: np.nanmin(np.linalg.norm(s[k][0][t] - b, axis=1)) for k in ("Home", "Away")}; mine = min(near, key=lambda k: (near[k], k != "Home")); on = int(np.nanargmin(np.linalg.norm(s[mine][0][t] - b, axis=1))); mates = np.where(~np.isnan(s[mine][0][t, :, 0]))[0]; mates = mates[mates != on]; sg = raw[h]["sign_past"][t] * (1 if mine == "Home" else -1); X1.append(PP.build_window(alt[h], sg, on, mates[0], mine, "Away" if mine == "Home" else "Home", t, t, PP.OFFSETS_CORRECTED)[0])
    X1 = np.stack(X1); X0 = w["X"][pick]; Y0 = w["Y"][pick]; Y1 = Y0.copy(); Y1[:, 22] += 25.0; f = next(k for k in FOLDS if match in split(k)[0]); st = fit(development(f, 0.4)[0]["X"], "R1"); Z0, Z1 = prepare(X0, st, "R1"), prepare(X1, st, "R1"); torch.manual_seed(0); H = T.TrajectoryHead().to(DEV).eval()
    def loss(Z, Y): p, pres = H(T.gpu(Z)); return float((((p - T.gpu(Y)) ** 2).sum(-1) * pres).sum() / pres.sum())
    with torch.no_grad(): a, b, c = loss(Z0, Y0), loss(Z1, Y1), loss(prepare(X0, st, "none"), Y0) - loss(prepare(X0, st, "none"), Y1)
    di = float(np.abs(Z1 - Z0).max()); R.append(dict(part="pretraining input and loss", match_id=match, offset_s="", change="other trajectory, ball target moved 25 m", passes=NW, model="new network", ball_free_input_max_change=di, player_geometry_identical=bool(np.array_equal(X1[:, :, :22, 9], X0[:, :, :22, 9])), candidates_identical=True, ball_free_probability_max_change=abs(a - b), full_input_max_change=float(np.abs(X1 - X0).max()), full_model_probability_max_change=abs(c), passed=di == 0 and a == b and abs(c) > .1)); print(match, all(x["passed"] for x in R), flush=True)
s1 = fit(development(1, 0.4)[0]["X"], "R1"); X = development(1, 0.4)[1]["X"][:50].copy(); Y = X.copy(); Y[:, :, 22] = 99.; Y[..., 10] = 99.; ok = np.array_equal(prepare(X, s1, "R1"), prepare(Y, s1, "R1")) and s1["mu_b"] == [0.0] * 4; R.append(dict(part="cached tensors", match_id="all", offset_s=0.4, change="all ball values in the cached tensor set to 99", passes=50, model="", ball_free_input_max_change=0.0 if ok else 1.0, player_geometry_identical=True, candidates_identical=True, ball_free_probability_max_change=0.0, passed=ok))
atomic(f"{ROOT}/ball_free_verification.csv", "\ufeff" + pd.DataFrame(R).to_csv(index=False, lineterminator="\n")); D = pd.DataFrame(R); print(D.groupby(["part", "change"])[["ball_free_input_max_change", "ball_free_probability_max_change", "full_input_max_change", "full_model_probability_max_change"]].max().round(4).to_string()); print(D.model.unique(), int(D.passed.sum()), "of", len(D), "passed"); sys.exit(not D.passed.all())
