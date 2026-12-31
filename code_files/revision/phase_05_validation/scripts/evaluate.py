"""Held-out evaluation of one finished stage: evaluate.py GB|T10|T11. Models are frozen; nothing is selected here."""
import pickle
from p5train import *
import p3eval as V, pandas as pd
PQ = V.parquet; KEY = lambda j: dict(fold=j["fold"], match_id=split(j["fold"])[2][0], offset_s=j["offset"])
def table(p, d, full, **k):
    r = np.arange(len(p)); y = d["y"]; q = pd.DataFrame(k | dict(pass_id=d["pass_id"], receiver_index=y.astype(np.int8), receiver_rank=V.ranks(p, y).astype(np.int8), predicted_index=p.argmax(1).astype(np.int8), p_receiver=p[r, y].astype(np.float32), p_top=p.max(1).astype(np.float32)))
    if full: q[[f"p_{i}" for i in range(10)]] = p.astype(np.float32)
    return q
def store(f, L, per):
    D = pd.concat(L, ignore_index=True); assert len(D) == 4226 * per and not D.duplicated([c for c in ("setting", "matches", "offset_s", "seed", "pass_id") if c in D]).any(), (f, len(D))
    for c in ("setting", "match_id", "pass_id"): D[c] = D[c].astype("category")
    PQ(f"{PRED}/{f}.parquet", D)
def probabilities(m, X, s, st, pr, averaged=None): p = V.softmax_present(predict(m, X, s, st, averaged), pr); assert np.isfinite(p).all() and np.allclose(p.sum(1), 1) and (p[~pr] == 0).all(); return p


def boosting():
    import p4train as Q
    A = jobs("GB"); assert all(is_done(j, deep=True) for j in A); R = []
    for filt in FILTERS:
        L = []
        for j in [j for j in A if j["run"] == filt]:
            d = held_out(j["fold"], j["offset"], folder(j), filt); i = load(f"{folder(j)}/done.json"); assert split(j["fold"])[2][0] not in i["matches_read"]; M = pickle.load(open(f"{folder(j)}/models.pkl", "rb")); pr = d["mate_slots"] >= 0
            for s in SEEDS: p = Q.boosting_prob(M, d["X"], "GB2", s); assert np.allclose(p.sum(1), 1) and (p[~pr] == 0).all(); R.append(dict(setting=f"GB2_{filt}", **KEY(j), seed=s, passes=len(p)) | V.metrics(p, d["y"], pr)); L.append(table(p, d, True, setting=f"GB2_{filt}", **KEY(j), seed=np.int8(s)))
        store(f"GB2_{filt}", L, 50); print(filt, flush=True)
    PQ(f"{RES}/model_GB.parquet", pd.DataFrame(R))


def networks(stage):
    """Each selection of each run; for plain and mirror also test-time averaging on the frozen weights."""
    for run_ in (RUNS if stage == "T10" else CURVE):
        A = [j for j in jobs(stage) if j["run"] == run_ and j["kind"] == "main"]; assert all(is_done(j, deep=True) for j in A), run_; R, H, L = [], [], {}
        for j in A:
            d = held_out(j["fold"], j["offset"], folder(j)); M, i = load_models(j); st = i["standardisation"]; pr = d["mate_slots"] >= 0; assert split(j["fold"])[2][0] not in i["matches_read"] and len(i["matches_read"]) == j["n"] + 1; X = d["X"]
            V_ = [(s, M[s], None) for s in M] + ([({"plain": "tta_frozen", "mirror": "both_frozen"}[run_], M[run_], True)] if stage == "T10" and len(M) == 2 else [])
            for s, m, av in V_:
                p = probabilities(m, X, run_ if av else s, st, pr, av); k = dict(setting=s, matches=j["n"], **KEY(j), seed=j["seed"]); q = V.ranking(V.ranks(p, d["y"])) | dict(nll=float(-np.log(np.clip(p[np.arange(len(p)), d["y"]], 1e-12, None)).mean())) if stage == "T11" else V.metrics(p, d["y"], pr); R.append(k | dict(passes=len(p)) | q); L.setdefault(s, []).append(table(p, d, stage == "T10", setting=s, matches=np.int8(j["n"]), **KEY(j), seed=np.int8(j["seed"])))
            for s, z in i["selections"].items(): H.append(dict(setting=s, matches=j["n"], **KEY(j), seed=j["seed"], best_epoch=z["best_epoch"], epochs_run=z["epochs_run"], best_val_top1=z["best"], training_passes=i["training_passes"], training_rows=i["training_rows"], training_matches=" ".join(subset(j["fold"], j["n"])), seconds=i["seconds"]))
        for s, z in L.items(): store(f"{stage}_{s}", z, 50 if stage == "T10" else 200)
        PQ(f"{RES}/model_{stage}_{run_}.parquet", pd.DataFrame(R)); PQ(f"{RES}/runs_{stage}_{run_}.parquet", pd.DataFrame(H)); print(run_, flush=True)
if __name__ == "__main__":
    protocol(); s = sys.argv[1]; t0 = time.time(); boosting() if s == "GB" else networks(s); dump(f"{RES}/evaluated_{s}.json", dict(stage=s, finished=now(), seconds=round(time.time() - t0)))
