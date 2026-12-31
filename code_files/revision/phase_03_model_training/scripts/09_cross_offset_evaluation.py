"""Every frozen model at all five offsets, with its own standardisation."""
from p3eval import *
import p3train as T
A = [j for j in jobs() if j["fold"] != "original" and j["kind"] == "main"]; assert all(is_done(j) for j in A); R, Q = [], []
for f in FOLDS:
    J = [j for j in A if j["fold"] == f]; D = {o: held_out(f, o, folder(J[0])) for o in OFFSETS}; ids = D[0.0]["pass_id"]; assert all((D[o]["pass_id"] == ids).all() for o in OFFSETS)
    for j in J:
        model, st, i = T.load_model(folder(j))
        for o, d in D.items():
            pr = d["mate_slots"] >= 0; p = softmax_present(T.logits(model, st, d["X"]), pr); y = d["y"]; k = ranks(p, y); n = np.arange(len(y)); R.append(dict(fold=f, match_id=split(f)[2][0], train_offset_s=j["offset"], offset_s=o, seed=j["seed"], passes=len(y)) | ranking(k)); Q.append(pd.DataFrame(dict(fold=np.int8(f), seed=np.int8(j["seed"]), train_offset_s=np.float32(j["offset"]), test_offset_s=np.float32(o), pass_id=ids, receiver_rank=k.astype(np.int8), predicted_index=p.argmax(1).astype(np.int8), p_receiver=p[n, y].astype(np.float32), p_top=p.max(1).astype(np.float32))))
    print(f, flush=True)
X = pd.DataFrame(R); parquet(f"{RES}/cross_offset.parquet", X); Q = pd.concat(Q, ignore_index=True); Q["pass_id"] = Q.pass_id.astype("category"); assert len(Q) == 4226 * 25 * 10; parquet(f"{PRED}/cross_offset_predictions.parquet", Q)
own = pd.read_parquet(f"{RES}/model.parquet"); g = X[X.train_offset_s == X.offset_s].merge(own, on=["fold", "offset_s", "seed"]); assert len(g) == 350 and (g.top1_x == g.top1_y).all()          # the diagonal equals the main results
m = X.groupby(["train_offset_s", "offset_s", "match_id"])[["top1", "top3", "mrr"]].mean()
for k in ("top1", "top3", "mrr"): write(f"cross_offset_{k}_matrix.csv", m[k].groupby(level=[0, 1]).mean().unstack().rename(columns=lambda c: f"tested_{c}s").reset_index())
s = X.groupby(["train_offset_s", "offset_s", "seed"]).top1.mean().groupby(level=[0, 1]).std().rename("sd_over_seeds").reset_index(); l = m.reset_index().merge(s, on=["train_offset_s", "offset_s"]); d = m.top1.reset_index(); d = d[d.train_offset_s == d.offset_s][["train_offset_s", "match_id", "top1"]].rename(columns={"top1": "own"}); l = l.merge(d, on=["train_offset_s", "match_id"]); l["change_points"] = 100 * (l.top1 - l.own); l["direction"] = np.where(l.offset_s > l.train_offset_s, "tested earlier", np.where(l.offset_s < l.train_offset_s, "tested later", "same")); write("results/cross_offset_per_match.csv", l.rename(columns={"offset_s": "test_offset_s", "own": "top1_at_own_offset"})); print((100 * m.top1.groupby(level=[0, 1]).mean().unstack()).round(1).to_string()); print(l.groupby("direction").change_points.mean())
