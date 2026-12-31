"""B1. Frozen models on matches that are not part of the IDSSE data. No such match is available yet; this is the tested tool for it.

  external_validation.py freeze                 checksums of the frozen models (once, before any external data are read)
  external_validation.py check FOLDER           validates one match folder; format: external/README_external_data.md
  external_validation.py run FOLDER [FOLDER..]  tests the frozen models; results/external_*.csv
"""
from p5core import *
import pandas as pd, prepare_filters as PF
PP, C = PF.PP, PF.C; NEED = dict(tracking=["period", "frame", "side", "player_id", "x", "y"], passes=["pass_id", "period", "frame", "side", "passer_id", "receiver_id", "completed", "open_play"], players=["side", "player_id", "goalkeeper"]); META = ["match_id", "provider", "competition", "date", "home_team", "away_team", "frame_rate_hz", "units", "origin", "pitch_length_m", "pitch_width_m", "synchronisation", "permission"]; FROZEN = f"{ROOT}/external/frozen_models.json"
class NotUsable(RuntimeError): pass


def read(folder):
    m = load(f"{folder}/match.json") or {}; miss = [k for k in META if m.get(k) in (None, "")]
    if miss: raise NotUsable(f"match.json: missing {miss}")
    D = {}
    for n, cols in NEED.items():
        f = next((p for p in (f"{folder}/{n}.csv", f"{folder}/{n}.csv.gz") if os.path.exists(p)), None)
        if not f: raise NotUsable(f"{n}.csv is missing")
        D[n] = pd.read_csv(f, dtype={"player_id": str, "passer_id": str, "receiver_id": str, "pass_id": str}, keep_default_na=True); x = [c for c in cols if c not in D[n]]
        if x: raise NotUsable(f"{n}.csv: missing columns {x}")
    return m, D


def check(folder):
    """Stops with a clear message if the match cannot be used. Returns coverage and warnings."""
    m, D = read(folder); t, p, q = D["tracking"], D["passes"], D["players"]; W = []; bad = lambda c, s: (_ for _ in ()).throw(NotUsable(s)) if c else None
    bad(m["units"] != "m" or m["origin"] != "centre", "positions must be metres with the origin at the centre spot"); bad(m["match_id"] in MATCHES, "this match is part of the IDSSE data"); bad(not 5 <= float(m["frame_rate_hz"]) <= 100, "frame rate"); bad(not set(t.side) <= {"home", "away", "ball"} or "ball" not in set(t.side), "side must be home, away or ball"); bad(t.duplicated(["period", "frame", "side", "player_id"]).any(), "an object appears twice in one frame"); bad(p.pass_id.duplicated().any(), "duplicate pass_id")
    lim = (float(m["pitch_length_m"]) / 2 + 12, float(m["pitch_width_m"]) / 2 + 12); bad(t.x.abs().quantile(.999) > lim[0] or t.y.abs().quantile(.999) > lim[1], "positions are outside the pitch; check units and origin"); bad(t.x.abs().quantile(.99) < 20, "positions are too small; check units"); bad((q[q.goalkeeper.astype(bool)].groupby("side").size().reindex(["home"]).fillna(0) < 1).any(), "the home goalkeeper is needed for the direction of play")
    for h, g in t.groupby("period"):
        f = np.sort(g[g.side == "ball"].frame.unique()); bad((np.diff(f) <= 0).any(), "frames are not in order"); gaps = int((np.diff(f) > 1).sum()); gaps and W.append(f"period {h}: {gaps} gaps in the frame numbers")
    side = q.drop_duplicates("player_id").set_index("player_id").side; bad((p.passer_id.map(side) != p.side).any(), "a passer is not in the team of the pass"); r = p[p.receiver_id.notna()]; bad((r.receiver_id.map(side) != r.side).any(), "a receiver is not in the team of the pass"); bad((r.receiver_id == r.passer_id).any(), "passer and receiver are the same")
    for s in MATCHES[:0]: pass
    b = t[(t.side == "ball") & (t.period == t.period.min())].sort_values("frame")[["x", "y"]].dropna().round(2).to_numpy()[:5000]
    known = load(f"{ROOT}/external/idsse_ball_fingerprints.json", {}); bad(fingerprint(b) in known.values(), "the ball path is identical to an IDSSE match"); return dict(match=m, passes=len(p), completed_open_play=int((p.completed.astype(bool) & p.open_play.astype(bool)).sum()), with_receiver=int(p.receiver_id.notna().sum()), frame_rate=m["frame_rate_hz"], warnings=W)
def fingerprint(b): return __import__("hashlib").sha256(np.round(b[~np.isnan(b).any(1)][:2000], 1).tobytes()).hexdigest()


def arrays(t, q):
    """{period: raw arrays (frame, player, 2), first frame, direction of play from past frames only}, and the player slots."""
    S = {s: sorted(q[q.side == s].player_id) for s in ("home", "away")}; R = {}; gk = S["home"].index(q[(q.side == "home") & q.goalkeeper.astype(bool)].player_id.iloc[0])
    for h, g in t.groupby("period"):
        a, z = int(g.frame.min()), int(g.frame.max()); r = {}
        for s, K in (("home", "Home"), ("away", "Away"), ("ball", "Ball")):
            d = g[g.side == s]; j = np.zeros(len(d), int) if s == "ball" else d.player_id.map({p: i for i, p in enumerate(S[s])}).to_numpy(); A = np.full((z - a + 1, 1 if s == "ball" else len(S[s]), 2), np.nan); A[d.frame.to_numpy() - a, j] = d[["x", "y"]].to_numpy(float); r[K] = A
        k = r["Home"][:, gk, 0]; r["sign_past"] = -np.sign(np.cumsum(np.where(np.isnan(k), 0., k))); r["first"] = a; R[h] = r
    return R, S


def past_grid(raw, end, rate, n=46):
    """Raw positions every 0.04 s, ending at raw frame `end`. Every value lies between two frames at or before `end`."""
    pos = end - np.arange(n - 1, -1, -1) * rate / 25; ok = pos >= 0; lo = np.floor(np.where(ok, pos, 0) + 1e-9).astype(int); w = np.where(ok, pos, 0) - lo; hi = np.minimum(lo + 1, end); out = {}
    for k in ("Home", "Away", "Ball"): v = raw[k]; x = np.where((w < 1e-9)[:, None, None], v[lo], v[lo] * (1 - w)[:, None, None] + v[hi] * w[:, None, None]); x[~ok] = np.nan; out[k] = x
    return out


def tensors(folder, offset):
    """Inputs of all usable passes at one offset, and the number of excluded passes by reason."""
    m, D = read(folder); R, S = arrays(D["tracking"], D["players"]); rate = float(m["frame_rate_hz"]); X, y, ms, ids = [], [], [], []; out = dict(not_completed_open_play=0, receiver_unknown=0); smooth = {h: PP.smooth(r, "causal") for h, r in R.items()} if rate == 25 else None
    for p in D["passes"].to_dict("records"):
        if not (p["completed"] and p["open_play"]): out["not_completed_open_play"] += 1; continue
        if not isinstance(p["receiver_id"], str): out["receiver_unknown"] += 1; continue
        r = R.get(p["period"]); s = p["side"]
        if r is None: out["period_missing"] = out.get("period_missing", 0) + 1; continue
        cut = int(np.floor(int(p["frame"]) - r["first"] - offset * rate + 1e-9))
        if cut < 0 or cut >= len(r["Ball"]): out["early"] = out.get("early", 0) + 1; continue
        c, at = (smooth[p["period"]], cut) if rate == 25 else (PP.smooth(past_grid(r, cut, rate), "causal"), 45); mine, theirs = ("Home", "Away") if s == "home" else ("Away", "Home"); x, yy, mates, st = PP.build_window(c, float(r["sign_past"][cut]) * (1 if mine == "Home" else -1), S[s].index(p["passer_id"]), S[s].index(p["receiver_id"]), mine, theirs, at, at, PP.OFFSETS_CORRECTED)
        if st != "ok": out[st] = out.get(st, 0) + 1; continue
        v = np.full(10, -1); v[:len(mates)] = mates; X.append(x); y.append(yy); ms.append(v); ids.append(p["pass_id"])
    if not X: raise NotUsable("no usable pass")
    return dict(X=np.stack(X), y=np.array(y), mate_slots=np.stack(ms), pass_id=np.array(ids)), out


def model_files(): return {f"{e}_{f}_{o:.1f}_{s}": f"{P3}/checkpoints/{K3.job_id('main', f, o, s)}/best.pt" if e == "full" else f"{P4}/checkpoints/R1/{K4.job_id('R1', 'main', f, o, s)}/best.pt" for e in ("full", "R1") for f in FOLDS for o in OFFSETS for s in SEEDS} | {f"GB2_{f}_{o:.1f}": f"{P4}/results/boosting/GB2/{K4.job_id('GB2', 'boosting', f, o)}/models.pkl" for f in FOLDS for o in OFFSETS}
def freeze():
    if os.path.exists(FROZEN): raise SystemExit("frozen_models.json exists already")
    dump(FROZEN, dict(written=now(), protocol=open(f"{CONF}/protocol.sha256").read().split()[0], models={k: sha(p) for k, p in model_files().items()})); F = {}
    for m in MATCHES: r = PP.load_raw(m); F[m] = fingerprint(np.round(r["firstHalf"]["Ball"][:5000, 0], 2))
    dump(f"{ROOT}/external/idsse_ball_fingerprints.json", F); print("frozen", len(model_files()), "files")


def evaluate(folder, offsets=OFFSETS, seeds=SEEDS, folds=None):
    """Mean over the 70 models of an offset inside the match, and the averaged probabilities as a second reading."""
    import pickle, p3eval as V, p4train as Q, p3train as T
    info = check(folder); Z = load(FROZEN)["models"]; F = model_files(); R, L = [], []; n = info["match"]["match_id"]; folds = folds or list(FOLDS)
    for o in offsets:
        d, ex = tensors(folder, o); pr = d["mate_slots"] >= 0; N = len(d["y"]); b = dict(match_id=n, offset_s=o, passes=N, excluded=json.dumps(ex)); rules = V.rules(d); [R.append(b | dict(model=k, models=0, top1=float((rules[k] == d["y"]).mean()))) for k in ("ball_direction", "passer_direction", "nearest_teammate")]; R.append(b | dict(model="random", models=0, top1=float(rules["random"].mean())))
        for e in ("full", "R1", "GB2"):
            P, M = [], []
            for f in folds:
                k = [f"{e}_{f}_{o:.1f}"] if e == "GB2" else [f"{e}_{f}_{o:.1f}_{s}" for s in seeds]
                for q in k:
                    if sha(F[q]) != Z[q]: raise RuntimeError(f"{q} is not the frozen model")
                if e == "GB2": G = pickle.load(open(F[k[0]], "rb")); P += [Q.boosting_prob(G, d["X"], "GB2", s) for s in seeds]
                else:
                    for q in k: m, st, _ = T.load_model(os.path.dirname(F[q])); P.append(V.softmax_present(Q.predict(m, st, d["X"], "none" if e == "full" else "R1"), pr))
            M = [V.metrics(p, d["y"], pr) for p in P]; R.append(b | dict(model=e, models=len(P), sd_over_models=float(np.std([v["top1"] for v in M]))) | {c: float(np.mean([v[c] for v in M])) for c in ("top1", "top3", "mrr", "nll", "ece")}); a = np.mean(P, 0); R.append(b | dict(model=f"{e} (averaged probabilities)", models=len(P)) | {c: v for c, v in V.metrics(a, d["y"], pr).items() if c in ("top1", "top3", "mrr", "nll", "ece")}); L.append(pd.DataFrame(dict(match_id=n, offset_s=o, model=e, pass_id=d["pass_id"], receiver_index=d["y"], predicted_index=a.argmax(1), p_receiver=a[np.arange(N), d["y"]])))
    return pd.DataFrame(R), pd.concat(L)


if __name__ == "__main__":
    protocol(); a = sys.argv[1:]
    if a[:1] == ["freeze"]: freeze()
    elif a[:1] == ["check"]: print(json.dumps(check(a[1]), indent=1))
    elif a[:1] == ["run"]: E = [evaluate(f) for f in a[1:]]; write("external_validation_results.csv", pd.concat([e[0] for e in E])); write("results/external_predictions.csv", pd.concat([e[1] for e in E])); print(pd.concat([e[0] for e in E]).to_string())
    else: print(__doc__)
