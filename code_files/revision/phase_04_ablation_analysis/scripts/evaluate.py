"""Held-out evaluation of one finished sub-phase. Usage: evaluate.py 4A|4B|4C|4D [EXP ...]. Models must be frozen; nothing is selected here."""
import pickle
from p4train import *
import p3eval as V, pandas as pd
write = lambda n, d: atomic(f"{ROOT}/{n}", "\ufeff" + pd.DataFrame(d).to_csv(index=False, lineterminator="\n")); PQ = V.parquet
KEY = lambda f, o: dict(fold=f, match_id=split(f)[2][0], offset_s=o)
def probabilities(m, st, d, rule="none", mean=None):
    pr = d["mate_slots"] >= 0; p = V.softmax_present(predict(m, st, d["X"], rule, mean), pr); assert np.isfinite(p).all() and np.allclose(p.sum(1), 1) and (p[~pr] == 0).all(); return p, pr
def table(p, d, **k):
    r = np.arange(len(p)); y = d["y"]; q = pd.DataFrame(k | dict(pass_id=d["pass_id"], receiver_index=y.astype(np.int8), receiver_rank=V.ranks(p, y).astype(np.int8), predicted_index=p.argmax(1).astype(np.int8), p_receiver=p[r, y].astype(np.float32), p_top=p.max(1).astype(np.float32))); return q
def store(f, L):
    D = pd.concat(L, ignore_index=True)
    for c in ("experiment", "mask", "pass_id", "match_id", "config_hash"):
        if c in D: D[c] = D[c].astype("category")
    PQ(f"{PRED}/{f}.parquet", D); return D


def network(e):
    """All models of one experiment, each at its own offset (all probabilities) and at the five test offsets (rank and receiver probability)."""
    v = EXPS[e]; A = [j for j in jobs(v["sub"]) if j["exp"] == e and j["kind"] == "main"]; assert all(is_done(j, deep=True) for j in A), f"{e} is not complete"; own, cross, R, X, H = [], [], [], [], []
    for f in FOLDS:
        J = [j for j in A if j["fold"] == f]; D = {o: held_out(f, o, folder(J[0]), v["filter"]) for o in OFFSETS}; assert all((D[o]["pass_id"] == D[0.0]["pass_id"]).all() for o in OFFSETS)
        for j in J:
            m, st, i = T.load_model(folder(j)); assert i["ablation"] == v["ablation"] and i["filter"] == v["filter"] and i["exp"] == e and split(f)[2][0] not in i["matches_read"]; H.append(dict(experiment=e, fold=f, offset_s=j["offset"], seed=j["seed"], best_epoch=i["best_epoch"], epochs_run=i["epochs_run"], best_val_top1=i["best_val_top1"], seconds=i["seconds"]))
            for o, d in D.items():
                p, pr = probabilities(m, st, d, v["ablation"]); X.append(dict(experiment=e, fold=f, match_id=split(f)[2][0], train_offset_s=j["offset"], offset_s=o, seed=j["seed"], passes=len(p)) | V.ranking(V.ranks(p, d["y"]))); cross.append(table(p, d, fold=np.int8(f), seed=np.int8(j["seed"]), train_offset_s=np.float32(j["offset"]), test_offset_s=np.float32(o)).drop(columns="receiver_index"))
                if o == j["offset"]: R.append(dict(experiment=e, **KEY(f, o), seed=j["seed"], passes=len(p)) | V.metrics(p, d["y"], pr)); q = table(p, d, experiment=e, config_hash=i["config_hash"], match_id=split(f)[2][0], fold=np.int8(f), seed=np.int8(j["seed"]), offset_s=o); q[[f"p_{k}" for k in range(10)]] = p.astype(np.float32); own.append(q)
        print(e, f, flush=True)
    O = store(e, own); n = len(v["offsets"]) * len(v["seeds"]); assert len(O) == 4226 * n and not O.duplicated(["pass_id", "offset_s", "seed"]).any(); assert len(store(f"cross_{e}", cross)) == 4226 * n * 5; PQ(f"{RES}/model_{e}.parquet", pd.DataFrame(R)); PQ(f"{RES}/cross_{e}.parquet", pd.DataFrame(X)); PQ(f"{RES}/runs_{e}.parquet", pd.DataFrame(H))


def boosting(g):
    A = [j for j in jobs("4A") if j["exp"] == g]; assert all(is_done(j, deep=True) for j in A); R, L = [], []
    for j in A:
        d = held_out(j["fold"], j["offset"], folder(j)); M = pickle.load(open(f"{folder(j)}/models.pkl", "rb")); pr = d["mate_slots"] >= 0
        for s in SEEDS: p = boosting_prob(M, d["X"], g, s); assert np.allclose(p.sum(1), 1); R.append(dict(experiment=g, **KEY(j["fold"], j["offset"]), seed=s, passes=len(p)) | V.metrics(p, d["y"], pr)); q = table(p, d, experiment=g, fold=np.int8(j["fold"]), seed=np.int8(s), offset_s=j["offset"]); q[[f"p_{k}" for k in range(10)]] = p.astype(np.float32); L.append(q)
    PQ(f"{RES}/model_{g}.parquet", pd.DataFrame(R)); assert len(store(g, L)) == 211300; print(g, flush=True)


def neutral_distance(f, o, filt="causal9"):
    """Mean distance of present players to the ball in the five training matches."""
    X = development(f, o, filt)[0]["X"][:, :, :22]; return float(X[..., 10][X[..., 8] > .5].mean())
def masks():
    """All masks on the 350 frozen Phase 3 models. Weights are checked before and after."""
    A = [j for j in K3.jobs() if j["fold"] != "original" and j["kind"] == "main"]; R, L, N = [], [], []; ref = load(f"{P3}/phase_04_experiment_manifest.json")["frozen_models"]
    for f in FOLDS:
        for o in OFFSETS:
            J = [j for j in A if j["fold"] == f and j["offset"] == o]; d = held_out(f, o, K3.folder(J[0])); nd = neutral_distance(f, o); N.append(dict(fold=f, offset_s=o, mean_distance_to_ball_m=nd))
            for j in J:
                m, st, i = T.load_model(K3.folder(j)); w = {k: t.clone() for k, t in m.state_dict().items()}
                for mk, rule in {"none": "none", **{k: r for k, (r, _) in MASKS.items()}}.items(): p, pr = probabilities(m, st, d, rule, nd); R.append(dict(experiment=mk, **KEY(f, o), seed=j["seed"], passes=len(p), confidence=float(p.max(1).mean()), p_receiver=float(p[np.arange(len(p)), d["y"]].mean())) | V.metrics(p, d["y"], pr)); L.append(table(p, d, mask=mk, fold=np.int8(f), seed=np.int8(j["seed"]), offset_s=np.float32(o)))
                assert all(torch.equal(w[k], t) for k, t in m.state_dict().items()) and sha(f"{K3.folder(j)}/best.pt") == ref[j["id"]]
        print("masks", f, flush=True)
    R = pd.DataFrame(R); PQ(f"{RES}/masks.parquet", R); store("masks", L); write("results/mask_neutral_values.csv", N); a = R[R.experiment == "none"].set_index(["fold", "offset_s", "seed"]).top1; b = pd.read_parquet(f"{P3}/results/model.parquet").set_index(["fold", "offset_s", "seed"]).top1; assert (a == b.loc[a.index]).all(), "the unmasked models do not repeat Phase 3"
def filter_masks():
    """Complete ball mask (I1) on the S1 models."""
    R = []
    for e in [e for e in EXPS if e.startswith("S1")]:
        for j in [j for j in jobs("4D") if j["exp"] == e and j["kind"] == "main"]: d = held_out(j["fold"], j["offset"], folder(j), EXPS[e]["filter"]); m, st, _ = T.load_model(folder(j)); p, pr = probabilities(m, st, d, "R1"); R.append(dict(experiment=f"{e}_masked", **KEY(j["fold"], j["offset"]), seed=j["seed"], passes=len(p)) | V.metrics(p, d["y"], pr))
        for f in FOLDS:
            for o in OFFSETS: q = V.rules(d := held_out(f, o, folder(next(j for j in jobs("4D") if j["exp"] == e and j["kind"] == "main" and j["fold"] == f)), EXPS[e]["filter"])); R += [dict(experiment=f"{e}_{k}", **KEY(f, o), seed=-1, passes=len(d["y"]), top1=float((q[k] == d["y"]).mean())) for k in ("ball_direction", "nearest_teammate")]
    PQ(f"{RES}/filter_masks.parquet", pd.DataFrame(R))


def history(sub):
    """Training curves, pretraining and cost, from the result files."""
    H, E, K_ = [], [], []
    for j in jobs(sub):
        i = load(f"{folder(j)}/done.json"); b = dict(experiment=j["exp"], fold=j["fold"], offset_s=j["offset"], seed=j.get("seed", -1)); K_.append(b | dict(kind=j["kind"], seconds=i["seconds"], gpu_mb=i.get("gpu_mb", 0), epochs=i.get("epochs_run", 0), size_mb=os.path.getsize(f"{folder(j)}/{i['file']}") / 2 ** 20))
        if j["kind"] == "main": H += [b | {k: h[k] for k in ("epoch", "train_loss", "val_loss", "train_top1", "val_top1")} for h in i["history"]]
        if j["kind"] == "pretrain": E.append(b | dict(ablation=i["ablation"], filter=i["filter"], training_matches=" ".join(i["matches_read"]), windows=i["windows"], ball_in_input_and_loss=i["ablation"] != "R1", first_loss=i["history"][0]["train_loss"], final_loss=i["history"][-1]["train_loss"], check_error_m=i["history"][-1]["check_error_m"], seconds=i["seconds"], sha256=i["sha256"]))
    PQ(f"{RES}/history_{sub}.parquet", pd.DataFrame(H)); PQ(f"{RES}/cost_{sub}.parquet", pd.DataFrame(K_))
    if E: PQ(f"{RES}/pretraining_{sub}.parquet", pd.DataFrame(E))


if __name__ == "__main__":
    sub = sys.argv[1]; protocol(); amendment(); t0 = time.time(); only = sys.argv[2:]
    for e, v in EXPS.items():
        if v["sub"] == sub and (not only or e in only): network(e)
    for g in GBS:
        if sub == "4A" and (not only or g in only): boosting(g)
    if sub == "4C" and not only: masks()
    if sub == "4D" and not only: filter_masks()
    if not only: history(sub)
    print(sub, "evaluated in", round(time.time() - t0), "s")
