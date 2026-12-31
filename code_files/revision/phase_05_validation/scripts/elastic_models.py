"""Plan B, step 8: frozen models with windows that end before the ELASTIC reference, before our frame and before DataBallPy's frame. Each match is tested only by the fold that held it out.  elastic_models.py run MATCH | collect"""
from p5core import *
import pandas as pd, pickle, external_validation as X, p3eval as V, elastic_timing as ET
PP = X.PP; O_ = f"{RES}/elastic"; ANCH = dict(reference="ref_frame", own="sync_frame", databallpy="dbp_frame"); COLS = ["top1", "top3", "top5", "mrr", "nll", "brier", "ece"]


def half_data(m):
    import common; raw = PP.load_raw(m); H = {}
    for h in PP.HALVES: gk, _ = common.goalkeeper_slot(raw["_match"]["xy"][h]["Home"], raw["_match"]["teamsheets"]["Home"].teamsheet); k = raw[h]["Home"][:, gk, 0]; H[h] = dict(raw={q: raw[h][q] for q in ("Home", "Away", "Ball")}, clean=PP.smooth(raw[h], "causal"), sign=-np.sign(np.cumsum(np.where(np.isnan(k), 0., k))))
    return H
def window(H, r, frame, o):
    h = H[r["half"]]; mine = r["team_slot"]; theirs = "Away" if mine == "Home" else "Home"; cut = int(frame) - round(o * 25)
    if cut < 36 or cut >= len(h["sign"]): return None, -1, None, "early or outside the half"
    return PP.build_window(h["clean"], float(h["sign"][cut]) * (1 if mine == "Home" else -1), int(r["passer_slot"]), int(r["recipient_slot"]), mine, theirs, cut, cut, PP.OFFSETS_CORRECTED)
def tensors(m, D=None, H=None):
    D = ET.groups(pd.read_csv(f"{O_}/matched_passes.csv")) if D is None else D; D = D[D.match_id == m]; H = H or half_data(m); T, E = {}, []
    for a, c in ANCH.items():
        for o in OFFSETS:
            T[a, o] = {}
            for r in D.to_dict("records"):
                x, y, mates, st = window(H, r, r[c], o)
                if st != "ok": E.append(dict(match_id=m, anchor=a, offset_s=o, pass_id=r["pass_id"], reason=st)); continue
                v = np.full(10, -1); v[:len(mates)] = mates; T[a, o][r["pass_id"]] = (x, y, v)
    keep = sorted(set.intersection(*(set(t) for t in T.values()))); return {k: dict(X=np.stack([t[p][0] for p in keep]), y=np.array([t[p][1] for p in keep]), mate_slots=np.stack([t[p][2] for p in keep]), pass_id=np.array(keep)) for k, t in T.items()}, pd.DataFrame(E), len(D)


def run(m, threads=2):
    import torch, p3train as T_, p4train as Q; torch.set_num_threads(threads); Z = load(X.FROZEN)["models"]; F = X.model_files(); T, E, n = tensors(m); E.to_csv(f"{O_}/exclusions_{m}.csv", index=False); f_ = next(k for k in FOLDS if split(k)[2] == [m]); dump(f"{O_}/cohort_{m}.json", dict(match_id=m, main_group=n, common=len(T["own", 0.0]["y"]), fold=f_)); print(load(f"{O_}/cohort_{m}.json"), flush=True)
    for (a, o), d in T.items():
        f = f"{O_}/scores_{m}_{a}_{o}.parquet"
        if os.path.exists(f): continue
        pr = d["mate_slots"] >= 0; r = np.arange(len(pr)); b = dict(match_id=m, anchor=a, offset_s=o, passes=len(pr)); ru = V.rules(d); R = [b | dict(model=k, seed=0, top1=float((ru[k] == d["y"]).mean())) for k in ("ball_direction", "passer_direction", "nearest_teammate")] + [b | dict(model="random", seed=0, top1=float(ru["random"].mean()))]; L = [pd.DataFrame(b | dict(model=k, seed=0, pass_id=d["pass_id"], correct=ru[k] == d["y"])) for k in ("ball_direction", "passer_direction", "nearest_teammate")]
        for e in ("full", "R1", "GB2"):
            if e == "GB2": q = f"GB2_{f_}_{o:.1f}"; assert sha(F[q]) == Z[q]; M = pickle.load(open(F[q], "rb"))
            for s in SEEDS:
                if e == "GB2": p = Q.boosting_prob(M, d["X"], "GB2", s)
                else: q = f"{e}_{f_}_{o:.1f}_{s}"; assert sha(F[q]) == Z[q]; net, st, _ = T_.load_model(os.path.dirname(F[q])); p = V.softmax_present(Q.predict(net, st, d["X"], "none" if e == "full" else "R1"), pr)
                q = V.metrics(p, d["y"], pr); R.append(b | dict(model=e, seed=s) | {c: q[c] for c in COLS}); L.append(pd.DataFrame(b | dict(model=e, seed=s, pass_id=d["pass_id"], correct=p.argmax(1) == d["y"], p_receiver=p[r, d["y"]])))
        pd.concat(L).to_parquet(f"{O_}/passes_{m}_{a}_{o}.parquet", index=False); V.parquet(f, pd.DataFrame(R)); print(m, a, o, len(pr), flush=True)
def collect(kind="scores"): D = [pd.read_parquet(f"{O_}/{kind}_{m}_{a}_{o}.parquet") for m in ET.M3 for a in ANCH for o in OFFSETS]; return pd.concat(D)
if __name__ == "__main__": protocol(); run(sys.argv[2]) if sys.argv[1] == "run" else print(collect().groupby(["model", "anchor", "offset_s", "match_id"]).top1.mean().groupby(["model", "anchor", "offset_s"]).mean().unstack().round(3).to_string())
