"""Published values, old models on corrected inputs (Phase 1) and new models, kept apart."""
import pickle
from p3eval import *
import p3train as T
A = [j for j in jobs() if j["fold"] == "original"]; assert all(is_done(j, deep=True) for j in A); R = []
def add(who, o, s, test_o, d, prob=None, hit=None, note=""):
    for g in ("both", *ORIG["test"]):
        k = np.ones(len(d["y"]), bool) if g == "both" else d["match"] == g; pr = d["mate_slots"] >= 0; R.append(dict(method=who, train_offset_s=o, test_offset_s=test_o, seed=s, test_set=g, passes=int(k.sum()), note=note) | (metrics(prob[k], d["y"][k], pr[k]) if prob is not None else dict(top1=float(hit[k].mean()))))
for o in ORIG["offsets_s"]:
    J = [j for j in A if j["kind"] == "main" and j["offset"] == o]; d = held_out("original", o, folder(J[0]), "eligible"); pr = d["mate_slots"] >= 0; r = rules(d); [add(k, o, "", o, d, hit=r[k] == d["y"]) for k in RULES]; add("random", o, "", o, d, hit=r["random"]); G = pickle.load(open(f"{folder(next(j for j in A if j['kind'] == 'boosting' and j['offset'] == o))}/models.pkl", "rb")); add("gradient_boosting", o, 0, o, d, boosting_prob(G, d["X"], 0)); C5 = {t: held_out("original", t, folder(J[0]), "common") for t in OFFSETS}
    for j in J:
        m, st, _ = T.load_model(folder(j)); add("model", o, j["seed"], o, d, softmax_present(T.logits(m, st, d["X"]), pr))
        for t, e in C5.items(): add("model, common passes", o, j["seed"], t, e, softmax_present(T.logits(m, st, e["X"]), e["mate_slots"] >= 0), note="cross-offset")
R = pd.DataFrame(R); write("matched_original_split_results.csv", R); g = R[R.test_set == "both"].groupby(["method", "train_offset_s", "test_offset_s"])[["top1", "top3"]].mean(); sd = R[R.test_set == "both"].groupby(["method", "train_offset_s", "test_offset_s"]).top1.std()
P = pd.read_csv(f"{ROOT}/per_offset_results.csv", encoding="utf-8-sig").set_index("offset_s"); C = pd.read_csv(f"{ROOT}/cross_offset_top1_matrix.csv", encoding="utf-8-sig").set_index("train_offset_s"); B = pd.read_csv(f"{P1}/data/inference_pooled.csv", encoding="utf-8-sig").set_index(["lead_s", "inputs"]).top1_mean; L = lambda m, o, k="top1": g.loc[(m, o, o), k]; Q = []
def q(name, a, b, c, d): Q.append(dict(quantity=name, A_submitted=a, B_old_models_corrected_inputs=b, C1_new_models_original_split=c, C2_new_models_seven_folds=d, C1_minus_A_points=100 * (c - a), C2_minus_C1_points=100 * (d - c), C2_minus_A_points=100 * (d - a)))
q("model top-1 at 0.0 s", .831, B[0.0, "causal"], L("model", 0.0), P.model_top1[0.0]); q("model top-1 at 0.4 s", .656, B[0.4, "causal"], L("model", 0.4), P.model_top1[0.4]); q("model top-3 at 0.4 s", .902, None, L("model", 0.4, "top3"), P.model_top3[0.4]); q("gradient boosting top-1 at 0.4 s", .458, None, L("gradient_boosting", 0.4), P.gradient_boosting[0.4]); q("nearest team-mate top-1 at 0.4 s", .276, None, L("nearest_teammate", 0.4), P.nearest_teammate[0.4]); q("trained at 0.0 s, tested at 0.4 s, top-1", .441, None, g.loc[("model, common passes", 0.0, 0.4), "top1"], C["tested_0.4s"][0.0])
Q = pd.DataFrame(Q); Q["how_to_read"] = "A: two test matches, two-way filter. B: the same old weights, Phase 1. C1: same matches, corrected filter and window, new training. C2: mean of seven held-out matches, ten seeds. C1 minus A mixes filter, window end, line-up time and standardisation of pretraining; it is not the effect of the filter alone."; write("original_vs_corrected_results.csv", Q); print(Q.drop(columns="how_to_read").round(3).to_string()); print(g.round(4).to_string()); print(sd.round(4).to_string())
