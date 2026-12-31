"""Tables of Phase 5B from saved scores only.  external_analysis.py [metrica] [elastic]"""
from p5core import *
import pandas as pd, metrica_eval as ME, elastic_models as EM, elastic_timing as ET, p3eval as V
COLS = ["top1", "top3", "top5", "mrr", "nll", "brier", "ece"]; MODELS = ["full", "R1", "GB2", "ball_direction", "passer_direction", "nearest_teammate", "random"]


def bundesliga():
    """The internal reference, recomputed from the saved held-out scores and rules: match, offset, model."""
    a = [pd.read_parquet(f).assign(model=n) for n, f in (("full", f"{P3}/results/model.parquet"), ("R1", f"{P4}/results/model_R1.parquet"), ("GB2", f"{P4}/results/model_GB2.parquet"))]; D = pd.concat(a).groupby(["model", "match_id", "offset_s"])[COLS].mean().reset_index(); R = []
    for o in OFFSETS:
        for m in MATCHES: d = K4.match_arrays(m, o); r = V.rules(d); R += [dict(model=k, match_id=m, offset_s=o, top1=float(r[k].mean() if k == "random" else (r[k] == d["y"]).mean())) for k in MODELS[3:]]
    return pd.concat([D, pd.DataFrame(R)]).rename(columns={"match_id": "match"}).assign(data="Bundesliga", anchor="own")
def metrica():
    D = ME.collect(); D["reading"] = np.where(D.model.str.endswith("averaged"), "averaged probabilities", "mean of 70 models"); D["model"] = D.model.str.replace(" averaged", ""); M = D.groupby(["reading", "anchor", "model", "match", "offset_s"]).agg(passes=("passes", "first"), models=("top1", "size"), sd_over_models=("top1", "std"), **{c: (c, "mean") for c in COLS}).reset_index(); M.loc[M.model.isin(MODELS[3:]), "models"] = 0; B = bundesliga(); X_ = pd.concat([M.assign(data="Metrica"), B.assign(reading="ten seeds of the held-out fold")]); write("external_per_match_results.csv", X_[["data", "reading", "anchor", "model", "match", "offset_s", "passes", "models", "sd_over_models", *COLS]])
    b = B.groupby(["model", "offset_s"])[COLS].mean(); lo, hi = (B.groupby(["model", "offset_s"]).top1.agg(f) for f in ("min", "max")); R = []
    for (rd, a, m, o), g in M.groupby(["reading", "anchor", "model", "offset_s"]):
        q = b.loc[(m, o)]; R.append(dict(reading=rd, anchor=a, model=m, offset_s=o, matches=len(g), passes=int(g.passes.sum())) | {c: g[c].mean() for c in COLS} | dict(top1_lowest_match=g.top1.min(), top1_highest_match=g.top1.max(), bundesliga_top1=q.top1, bundesliga_lowest_match=lo[m, o], bundesliga_highest_match=hi[m, o], difference_points=100 * (g.top1.mean() - q.top1), matches_below_bundesliga_mean=int((g.top1 < q.top1).sum())) | {f"bundesliga_{c}": q[c] for c in COLS[1:]})
    P = pd.DataFrame(R); write("external_model_performance.csv", P); G = []
    for n, q in [(f"Metrica, {a} frame", M[(M.anchor == a) & (M.reading == "mean of 70 models")]) for a in ("own", "provider")] + [("Bundesliga", B)]:
        t = q.pivot_table(index=["match", "offset_s"], columns="model", values="top1") * 100
        for o in OFFSETS: z = t.xs(o, level="offset_s"); G += [dict(data=n, offset_s=o, comparison=c, mean_points=v.mean(), lowest_match=v.min(), highest_match=v.max(), matches_positive=int((v > 0).sum()), matches=len(v)) for c, v in (("full minus R1", z.full - z.R1), ("full minus GB2", z.full - z.GB2), ("full minus nearest team-mate", z.full - z.nearest_teammate), ("ball direction minus nearest team-mate", z.ball_direction - z.nearest_teammate), ("R1 minus nearest team-mate", z.R1 - z.nearest_teammate))]
        for m in ("full", "R1", "GB2", "ball_direction"): v = t[m].unstack(); d = v[0.0] - v[1.2]; G.append(dict(data=n, offset_s="0.0 minus 1.2", comparison=m, mean_points=d.mean(), lowest_match=d.min(), highest_match=d.max(), matches_positive=int((d > 0).sum()), matches=len(d)))
    G = pd.DataFrame(G); write("external_ball_dependency.csv", G)
    # audit
    C = pd.read_csv(f"{ROOT}/ball_reconstruction_check.csv", encoding="utf-8-sig").set_index("data"); A = []
    for g in (1, 2, 3):
        d = f"{ME.D_}/game_{g}"; a = load(f"{d}/audit.json"); c = load(f"{ME.O_}/cohort_{g}.json"); e = pd.read_csv(f"{ME.O_}/exclusions_{g}.csv"); once = e.drop_duplicates(["pass_id", "reason"]); a |= dict(passes_usable_everywhere=c["common"], passes_lost_after_import=a["passes_for_import"] - c["common"]) | {f"lost, at least once: {k}": int(v) for k, v in once.reason.value_counts().items()} | {f"usable, {k} s": v for k, v in c["usable"].items()} | C.loc[f"Metrica {g}"].drop("passes").to_dict(); A.append(a)
    T = pd.DataFrame(A).set_index("match").T.rename_axis("item").reset_index(); T["Bundesliga (three ELASTIC matches)"] = [C.loc[list(ET.M3), i].astype(float).mean() if i in C else "" for i in T["item"]]; write("metrica_dataset_audit.csv", T.fillna(0)); return P, G, T


def elastic():
    S = EM.collect(); M = S.groupby(["model", "anchor", "offset_s", "match_id"]).agg(passes=("passes", "first"), **{c: (c, "mean") for c in COLS}).reset_index(); t = M.groupby(["model", "anchor", "offset_s"])[COLS].mean().reset_index().assign(match_id="mean of matches", passes=int(M.drop_duplicates("match_id").passes.sum())); write("elastic_reference_models.csv", pd.concat([M, t]))
    # our own windows: do the late ones score better?
    E = pd.read_csv(f"{RES}/elastic/errors_per_pass.csv").set_index("pass_id"); P = EM.collect("passes"); P = P[(P.anchor == "own")]; P["end_after"] = P.pass_id.map(E.error_own).to_numpy() - np.round(P.offset_s * 25); R = []; r_ = dict(before="ends at or before the reference", after="ends after the reference")
    for (m, o), g in P.groupby(["model", "offset_s"]):
        z = g[g.end_after <= 0], g[g.end_after > 0]; R.append(dict(model=m, offset_s=o) | {f"passes_{k}": q.pass_id.nunique() for k, q in zip(r_, z)} | {f"top1_{k}": q.correct.astype(float).mean() if len(q) else np.nan for k, q in zip(r_, z)} | dict(top1_all=g.correct.astype(float).mean()))
    L = pd.DataFrame(R); write("elastic_late_windows.csv", L); return pd.concat([M, t]), L
if __name__ == "__main__":
    protocol(); w = sys.argv[1:] or ["metrica", "elastic"]
    if "elastic" in w: T, L = elastic(); print(T[T.match_id == "mean of matches"].pivot_table(index=["model", "anchor"], columns="offset_s", values="top1").round(3).to_string()); print(L.round(3).to_string())
    if "metrica" in w: P, G, T = metrica(); q = P[P.reading == "mean of 70 models"]; print(q.pivot_table(index=["model", "anchor"], columns="offset_s", values="top1").round(3).to_string()); print(q[q.model.isin(["full", "R1", "GB2"])].pivot_table(index=["model"], columns="offset_s", values="bundesliga_top1").round(3).to_string()); print(G.round(2).to_string()); print(T.to_string())
