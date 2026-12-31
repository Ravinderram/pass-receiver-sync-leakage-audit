"""Frozen Bundesliga models on Metrica (plan A).  metrica_eval.py run GAME [threads] | collect.  Finished parts are kept, so it can be started again."""
from p5core import *
import pandas as pd, pickle, external_validation as X, p3eval as V
PP = X.PP; D_ = f"{ROOT}/external_data/metrica_converted"; O_ = f"{RES}/metrica"; ANCHORS = dict(own="frame_own_sync", provider="frame"); COLS = ["top1", "top3", "top5", "mrr", "nll", "brier", "ece"]


def all_tensors(g):
    """{(anchor, offset): inputs of the common passes}, table of exclusions."""
    m, D = X.read(f"{D_}/game_{g}"); R, S = X.arrays(D["tracking"], D["players"]); sm = {h: PP.smooth(r, "causal") for h, r in R.items()}; T, E = {}, []
    for a, col in ANCHORS.items():
        for o in OFFSETS:
            r_ = {}
            for p in D["passes"].to_dict("records"):
                r, s = R[p["period"]], p["side"]; mine, theirs = ("Home", "Away") if s == "home" else ("Away", "Home"); cut = int(p[col]) - r["first"] - round(o * 25)
                if cut < 0: E.append((a, o, p["pass_id"], "early")); continue
                x, y, mates, st = PP.build_window(sm[p["period"]], float(r["sign_past"][cut]) * (1 if mine == "Home" else -1), S[s].index(p["passer_id"]), S[s].index(p["receiver_id"]), mine, theirs, cut, cut, PP.OFFSETS_CORRECTED)
                if st != "ok": E.append((a, o, p["pass_id"], st)); continue
                v = np.full(10, -1); v[:len(mates)] = mates; r_[p["pass_id"]] = (x, y, v)
            T[a, o] = r_
    keep = sorted(set.intersection(*(set(r) for r in T.values()))); E = pd.DataFrame(E, columns=["anchor", "offset_s", "pass_id", "reason"]).assign(match=f"Metrica {g}"); return {k: dict(X=np.stack([r[p][0] for p in keep]), y=np.array([r[p][1] for p in keep]), mate_slots=np.stack([r[p][2] for p in keep]), pass_id=np.array(keep)) for k, r in T.items()}, E, len(D["passes"])


def run(g, threads=2):
    import torch, p3train as T_, p4train as Q; torch.set_num_threads(threads); Z = load(X.FROZEN)["models"]; F = X.model_files(); T, E, n = all_tensors(g); os.makedirs(O_, exist_ok=True); E.to_csv(f"{O_}/exclusions_{g}.csv", index=False); dump(f"{O_}/cohort_{g}.json", dict(match=f"Metrica {g}", passes_for_import=n, common=len(T["own", 0.0]["y"]), usable={f"{a} {o}": n - int(((E.anchor == a) & (E.offset_s == o)).sum()) for a in ANCHORS for o in OFFSETS})); print(load(f"{O_}/cohort_{g}.json"), flush=True)
    for (a, o), d in T.items():
        f = f"{O_}/scores_{g}_{a}_{o}.parquet"
        if os.path.exists(f): continue
        t0 = time.time(); pr = d["mate_slots"] >= 0; r = np.arange(len(pr)); b = dict(match=f"Metrica {g}", anchor=a, offset_s=o, passes=len(pr)); R, L = [], []; ru = V.rules(d); R += [b | dict(model=k, fold=0, seed=0, top1=float((ru[k] == d["y"]).mean())) for k in ("ball_direction", "passer_direction", "nearest_teammate")] + [b | dict(model="random", fold=0, seed=0, top1=float(ru["random"].mean()))]; L += [pd.DataFrame(b | dict(model=k, pass_id=d["pass_id"], correct=(ru[k] == d["y"]).astype(float))) for k in ("ball_direction", "passer_direction", "nearest_teammate")]
        for e in ("full", "R1", "GB2"):
            P = []
            for k in FOLDS:
                if e == "GB2":
                    q = f"GB2_{k}_{o:.1f}"; assert sha(F[q]) == Z[q], q; M = pickle.load(open(F[q], "rb")); P += [(k, s, Q.boosting_prob(M, d["X"], "GB2", s)) for s in SEEDS]
                else:
                    for s in SEEDS: q = f"{e}_{k}_{o:.1f}_{s}"; assert sha(F[q]) == Z[q], q; m, st, _ = T_.load_model(os.path.dirname(F[q])); P.append((k, s, V.softmax_present(Q.predict(m, st, d["X"], "none" if e == "full" else "R1"), pr)))
            for k, s, p in P: assert np.isfinite(p).all() and np.allclose(p.sum(1), 1) and (p[~pr] == 0).all(); m = V.metrics(p, d["y"], pr); R.append(b | dict(model=e, fold=k, seed=s) | {c: m[c] for c in COLS})
            z = np.mean([p for *_, p in P], 0); m = V.metrics(z, d["y"], pr); R.append(b | dict(model=f"{e} averaged", fold=0, seed=0) | {c: m[c] for c in COLS}); L.append(pd.DataFrame(b | dict(model=e, pass_id=d["pass_id"], correct=np.mean([p.argmax(1) == d["y"] for *_, p in P], 0), p_receiver=z[r, d["y"]], rank_averaged=V.ranks(z, d["y"]), p_top=z.max(1))))
        pd.concat(L).to_parquet(f"{O_}/passes_{g}_{a}_{o}.parquet", index=False); V.parquet(f, pd.DataFrame(R)); print(g, a, o, len(pr), f"{time.time() - t0:.0f} s", flush=True)
def collect():
    G = [f"{O_}/scores_{g}_{a}_{o}.parquet" for g in (1, 2, 3) for a in ANCHORS for o in OFFSETS]; miss = [f for f in G if not os.path.exists(f)]
    if miss: raise SystemExit(f"{len(miss)} of {len(G)} parts are missing")
    D = pd.concat(map(pd.read_parquet, G)); assert D[D.model.isin(["full", "R1", "GB2"])].groupby(["match", "anchor", "offset_s", "model"]).size().eq(70).all(); return D
if __name__ == "__main__": protocol(); run(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2) if sys.argv[1] == "run" else print(collect().groupby(["anchor", "model", "offset_s"]).top1.mean().unstack().round(3))
