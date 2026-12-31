"""Held-out evaluation of the frozen models, the rules and gradient boosting."""
import pickle
from p3eval import *
import p3train as T
A = [j for j in jobs() if j["fold"] != "original"]; assert all(is_done(j, deep=True) for j in A), "training is not complete"
ids = f"{CONF}/player_ids.csv"
if not os.path.exists(ids):
    R = []
    for m in MATCHES:
        t = T.PP.load_raw(m)["_match"]["teamsheets"]; R += [dict(match_id=m, team=s, slot=int(r.xID), player_id=r.pID) for s in ("Home", "Away") for r in t[s].teamsheet.itertuples() if pd.notna(r.xID)]
    pd.DataFrame(R).to_csv(ids, index=False)
P = pd.read_csv(ids).set_index(["match_id", "team", "slot"]).player_id.to_dict()
IDS = [""] + sorted(set(P.values()) | {p for m in MATCHES for p in match_arrays(m, 0.0)["passer_id"]}); cat = lambda v: pd.Categorical(v, categories=IDS)          # one shared list keeps the table small
rows, res, ens, gb, base = [], [], [], [], []
for f in FOLDS:
    m = split(f)[2][0]
    for o in OFFSETS:
        J = [j for j in A if j["fold"] == f and j["offset"] == o]; mj = sorted((j for j in J if j["kind"] == "main"), key=lambda j: j["seed"]); bj = next(j for j in J if j["kind"] == "boosting"); d = held_out(f, o, folder(mj[0])); y, n = d["y"], len(d["y"]); r_ = np.arange(n); R = rules(d); pr = R["present"]; sl = d["mate_slots"]; B = pickle.load(open(f"{folder(bj)}/models.pkl", "rb")); key = dict(fold=f, match_id=m, offset_s=o); stack = []
        for k in RULES: base.append(key | dict(method=k, seed=-1, passes=n, top1=float((R[k] == y).mean())))
        base.append(key | dict(method="random", seed=-1, passes=n, top1=float(R["random"].mean()))); team = np.array([[P.get((m, t, int(s)), "") if s >= 0 else "" for s in q] for t, q in zip(d["team"], sl)])
        for j in mj:
            model, st, info = T.load_model(folder(j)); assert info["config"]["test_matches"] == [m] and m not in info["matches_read"]; p = softmax_present(T.logits(model, st, d["X"]), pr); assert np.isfinite(p).all() and np.allclose(p.sum(1), 1) and (p[~pr] == 0).all(); stack.append(p); rk = ranks(p, y); top = p.argmax(1); g = boosting_prob(B, d["X"], j["seed"]); gr = ranks(g, y)
            res.append(key | dict(seed=j["seed"], passes=n) | metrics(p, y, pr)); gb.append(key | dict(method="gradient_boosting", seed=j["seed"], passes=n) | metrics(g, y, pr))
            q = pd.DataFrame(dict(experiment_id=j["id"], config_hash=info["config_hash"], match_id=m, pass_id=d["pass_id"], fold=f, seed=j["seed"], offset_s=o, preprocessing="causal9", passer_id=cat(d["passer_id"]), receiver_id=cat(team[r_, y]), predicted_id=cat(team[r_, top]), predicted_probability=p[r_, top], receiver_rank=rk, top1=rk <= 1, top3=rk <= 3, top5=rk <= 5, **{f"{k}_id": cat(team[r_, R[k]]) for k in ("ball_direction", "passer_direction", "nearest_teammate")}, boosting_id=cat(team[r_, g.argmax(1)]), boosting_rank=gr, receiver_index=y, emitted_frame=d["sync_frame"], cutoff_frame=d["sync_frame"] - round(o * 25)))
            for i in range(10): q[f"candidate_{i}"] = cat(team[:, i]); q[f"p_{i}"] = p[:, i].astype(np.float32); q[f"boosting_p_{i}"] = g[:, i].astype(np.float32)
            rows.append(q)
        ens.append(key | dict(seed=-1, passes=n) | metrics(np.mean(stack, 0), y, pr)); print(f, o, m, n, flush=True)
O = pd.concat(rows, ignore_index=True); assert len(O) == 4226 * 5 * 10 and not O.duplicated(["pass_id", "offset_s", "seed"]).any() and (O.groupby(["offset_s", "seed"]).pass_id.nunique() == 4226).all() and (O.receiver_id != "").all()
for c in ("experiment_id", "config_hash", "match_id", "preprocessing"): O[c] = O[c].astype("category")
parquet(f"{ROOT}/out_of_fold_predictions.parquet", O); X, G, N, Z = (pd.DataFrame(v) for v in (res, gb, ens, base)); [parquet(f"{RES}/{n}.parquet", v) for n, v in (("model", X), ("boosting", G), ("ensemble", N), ("rules", Z))]
write("main_model_results.csv", X)
W = pd.concat([X.assign(method="model"), G, Z]); pm = W.groupby(["offset_s", "method", "match_id"]).agg(passes=("passes", "first"), top1=("top1", "mean"), top1_sd_over_seeds=("top1", "std"), **{k: (k, "mean") for k in M_[1:]}).reset_index(); write("per_match_results.csv", pm)
s = X.groupby(["offset_s", "seed"]); q = s[M_].mean().reset_index(); q["top1_pass_weighted"] = s.apply(lambda v: np.average(v.top1, weights=v.passes), include_groups=False).to_numpy(); write("per_seed_results.csv", q)
b = pm[pm.method != "model"]; write("baseline_results.csv", b)
def summary(d):
    v = d.set_index("match_id"); w = v.passes; return pd.Series({k: v[k].mean() for k in M_} | dict(top1_pass_weighted=np.average(v.top1, weights=w), top1_median_match=v.top1.median(), top1_min_match=v.top1.min(), top1_max_match=v.top1.max(), top1_sd_matches=v.top1.std(), easiest_match=v.top1.idxmax(), hardest_match=v.top1.idxmin()))
al = pd.concat([pm, N.assign(method="model, seed ensemble")]); rk = al.groupby(["offset_s", "method"]).apply(summary, include_groups=False).reset_index(); rk["top1_sd_seeds"] = [q[q.offset_s == o].top1.std() if m == "model" else G[G.offset_s == o].groupby("seed").top1.mean().std() if m == "gradient_boosting" else np.nan for o, m in zip(rk.offset_s, rk.method)]; write("ranking_metrics.csv", rk.drop(columns=["nll", "brier", "ece"])); write("calibration_metrics.csv", rk[rk.method.isin(["model", "gradient_boosting", "model, seed ensemble"])][["offset_s", "method", "nll", "brier", "ece"]])
v = rk.pivot(index="offset_s", columns="method", values="top1"); po = pd.DataFrame({"model_top1": v["model"], "model_top3": rk[rk.method == "model"].set_index("offset_s").top3, **{k: v[k] for k in ("gradient_boosting", "ball_direction", "passer_direction", "nearest_teammate", "most_advanced", "random")}}); po = po.assign(**{f"model_minus_{k}_points": 100 * (po.model_top1 - po[k]) for k in ("gradient_boosting", "ball_direction", "passer_direction", "nearest_teammate", "most_advanced", "random")}); write("per_offset_results.csv", po.reset_index())
# reliability, all seeds and passes of a match pooled, then matches weighted by passes
pb = O[[f"p_{i}" for i in range(10)]].to_numpy(float); rel = []
for o in OFFSETS: k = (O.offset_s == o).to_numpy(); rel.append(ML.reliability_table(pb[k], O.receiver_index[k].to_numpy(), 10).assign(offset_s=o))
write("results/reliability_bins.csv", pd.concat(rel)); print(po.round(4).to_string())
H, V, E_, C_ = [], [], [], []
for j in jobs():
    i = load(f"{folder(j)}/done.json"); e = dict(experiment_id=j["id"], fold=j["fold"], offset_s=j["offset"], seed=j.get("seed"))
    if j["kind"] == "main": H += [e | h for h in i["history"]]; V.append(e | {k: i[k] for k in ("best_epoch", "epochs_run", "stopped_early", "best_val_top1", "training_passes", "validation_passes", "resumed")} | dict(validation_match=i["config"]["validation_match"], val_top3=i["history"][i["best_epoch"]]["val_top3"], val_loss=i["history"][i["best_epoch"]]["val_loss"]))
    if j["kind"] == "pretrain": E_.append(e | dict(training_matches=" ".join(i["matches_read"]), windows=i["windows"], training_windows=i["training_windows"], preprocessing="causal9", epochs=i["epochs_run"], learning_rate=PR["pretraining"]["learning_rate"], final_loss=i["history"][-1]["train_loss"], check_error_m=i["history"][-1]["check_error_m"], constant_velocity_error_m=i["history"][-1]["constant_velocity_error_m"], seconds=i["seconds"], checkpoint=f"pretrained_encoders/{j['id']}/encoder.pt", sha256=i["sha256"]))
    C_.append(dict(kind=j["kind"], protocol="original split" if j["fold"] == "original" else "seven folds", seconds=i["seconds"], gpu_mb=i.get("gpu_mb", 0), epochs=i.get("epochs_run", 0), size_mb=os.path.getsize(f"{folder(j)}/{i['file']}") / 2 ** 20))
write("training_history.csv", H); write("validation_results.csv", V); write("pretraining_results.csv", E_); c = pd.DataFrame(C_).groupby(["kind", "protocol"]).agg(jobs=("seconds", "size"), total_minutes=("seconds", lambda s: s.sum() / 60), mean_seconds=("seconds", "mean"), max_seconds=("seconds", "max"), mean_epochs=("epochs", "mean"), max_gpu_mb=("gpu_mb", "max"), storage_mb=("size_mb", "sum")).reset_index(); write("computational_cost_summary.csv", c); print(c.round(1).to_string())
dump(f"{ROOT}/preprocessing_statistics.json", {j["id"]: load(f"{folder(j)}/done.json")["standardisation"] for j in jobs() if j["kind"] == "main" and j["seed"] == 0})
