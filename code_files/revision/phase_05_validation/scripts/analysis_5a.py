"""Statistics of Phase 5A for every stage that is complete.  analysis_5a.py   The match is the unit: seeds first, then matches. Families as in the protocol."""
from p5core import *
import pandas as pd, glob
sys.path.insert(0, f"{P4}/scripts"); import analyse as AN
describe, K2, V = AN.describe, AN.K2, AN.V; done = lambda s: os.path.exists(f"{RES}/evaluated_{s}.json"); MET = ("top1", "top3", "mrr", "nll")
def diff(a, b, o, metric="top1", seeds=None, by_seed=False): return AN.paired(a, b, o, metric, seeds, 1 if metric in ("mrr", "nll") else 100, by_seed)
def holm(D):
    D["p_holm"] = np.nan
    for f, g in D[D.role == "primary"].groupby("family"): D.loc[g.index, "p_holm"] = K2.holm(g.p_sign_flip.to_numpy())
    return D
def row(family, role, name, o, d, s=None, metric="top1", **k): return dict(family=family, role=role, comparison=name, offset_s=o, metric=metric) | k | describe(d, s) | {m: float(v) for m, v in zip(MATCHES, d)}
def compare(family, name, a, b, seeds=None, mean_family=None, metrics=MET, **k):
    R = []
    for me in metrics:
        d = {o: diff(a, b, o, me, seeds) for o in OFFSETS}; s = {o: diff(a, b, o, me, seeds, True) for o in OFFSETS}; R += [row(family if me == "top1" else "", "primary" if me == "top1" and family else "secondary", name, o, d[o], s[o], me, **k) for o in OFFSETS]; R.append(row(mean_family or "", "primary" if me == "top1" and mean_family else "secondary", name, "mean of five", sum(d.values()) / 5, sum(s.values()) / 5, me, **k))
    return R
def acc(D, by): g = D.groupby([*by, "match_id"])[["top1", "top3", "mrr", "nll"]].mean(); m = g.groupby(by).mean(); m["lowest_match"], m["highest_match"], m["seeds"] = g.top1.groupby(by).min(), g.top1.groupby(by).max(), D.groupby(by).seed.nunique(); return m.reset_index()


def filters():
    G = pd.read_parquet(f"{RES}/model_GB.parquet"); net = {"causal9": AN.frame("full")} | {f: pd.read_parquet(f"{P4}/results/model_S1_{f}.parquet") for f in FILTERS}; gb = {"causal9": AN.frame("GB2")} | {f: G[G.setting == f"GB2_{f}"] for f in FILTERS}; R, T = [], []
    for f in net: R += compare(f"GB {f}", "network minus GB2", net[f], gb[f], [0, 1, 2], filter=f)
    for f in FILTERS: R += compare("", "GB2 with this filter minus GB2 nine-frame (ten seeds)", gb[f], gb["causal9"], filter=f, metrics=("top1",))
    for f in FILTERS:
        d = {o: diff(net[f], gb[f], o, seeds=[0, 1, 2]) - diff(net["causal9"], gb["causal9"], o, seeds=[0, 1, 2]) for o in OFFSETS}; R += [row("", "secondary", "network advantage minus the advantage with nine frames", o, d[o], filter=f) for o in OFFSETS] + [row("", "secondary", "network advantage minus the advantage with nine frames", "mean of five", sum(d.values()) / 5, filter=f)]
    for f in net: c = lambda D, s: acc(D[D.seed.isin(s)], ["offset_s"]).assign(filter=f); T += [c(net[f], [0, 1, 2]).assign(model="network", reading="seeds 0 to 2"), c(gb[f], [0, 1, 2]).assign(model="GB2", reading="seeds 0 to 2"), c(gb[f], SEEDS).assign(model="GB2", reading="ten seeds")]
    R = holm(pd.DataFrame(R)); write("filter_gb2_statistics.csv", R); T = pd.concat(T); write("filter_gb2_accuracy.csv", T); return R, T
def ablation():
    D = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{RES}/model_T10_*.parquet")]); F = {s: D[D.setting == s] for s in D.setting.unique()} | {"everything": AN.frame("full").assign(setting="everything")}; assert all(len(f) == 350 for f in F.values()), {k: len(f) for k, f in F.items()}; R = []
    for s in SETTINGS:
        if s != "plain": R += compare(f"T10 {s}", f"{s} minus plain", F[s], F["plain"], mean_family="T10 mean", setting=s)
    for a, b, n in (("tta", "tta_frozen", "test-time averaging: own selection minus frozen plain weights"), ("tta_frozen", "plain", "frozen plain weights with averaging minus plain"), ("both", "mirror", "averaging on top of train mirroring"), ("both", "both_frozen", "both: own selection minus frozen mirror weights")): R += compare("", n, F[a], F[b], metrics=("top1",), setting=a)
    ind = [s for s in SETTINGS if KIND[s] == "individual"]; e = {o: diff(F["everything"], F["plain"], o) - sum(diff(F[s], F["plain"], o) for s in ind) for o in OFFSETS}; R += [row("", "exploratory", "everything minus the sum of the single gains", o, e[o]) for o in OFFSETS]
    R = holm(pd.DataFrame(R)); write("ablation_table_statistics.csv", R); T = pd.concat([acc(f, ["offset_s"]).assign(setting=s) for s, f in F.items()]); write("ablation_table_accuracy.csv", T); return R, T
def sizes():
    A = pd.concat([pd.read_parquet(f"{RES}/model_T11_{r}.parquet") for r in CURVE]); B = [A[["setting", "matches", "fold", "match_id", "offset_s", "seed", "passes", *MET]]]
    for s in CURVE: q = AN.frame("full").assign(setting=s) if s == "everything" else (lambda z: z[z.setting == s])(pd.read_parquet(f"{RES}/model_T10_{s}.parquet")); B.append(q.assign(matches=5)[B[0].columns])
    D = pd.concat(B); assert D.groupby(["setting", "matches"]).size().eq(350).all(); f = lambda s, n: D[(D.setting == s) & (D.matches == n)]; R = []
    for s in CURVE[1:]:
        for n in SIZES: R += [r | dict(family=f"T11 {s}" if r["offset_s"] == "mean of five" else "", role="primary" if r["offset_s"] == "mean of five" else "secondary") for r in compare("", f"{s} minus plain", f(s, n), f("plain", n), metrics=("top1",), setting=s, training_matches=n)]
        g = lambda n: sum(diff(f(s, n), f("plain", n), o) for o in OFFSETS) / 5; R.append(row("", "secondary", f"gain of {s} with five matches minus gain with one", "mean of five", g(5) - g(1), setting=s, training_matches="5 minus 1"))
    for s in CURVE: R += [row("", "secondary", f"{s}: this size minus one match", "mean of five", sum(diff(f(s, n), f(s, 1), o) for o in OFFSETS) / 5, setting=s, training_matches=n) for n in SIZES[1:]]
    R = holm(pd.DataFrame(R)); write("training_size_statistics.csv", R); T = acc(D, ["setting", "matches", "offset_s"]); write("training_size_accuracy.csv", T); C_ = D.groupby(["setting", "matches", "fold", "match_id", "offset_s"]).top1.mean().reset_index(); write("training_size_fold_curves.csv", C_); write("training_size_subsets.csv", [dict(fold=k, test_match=split(k)[2][0], validation_match=split(k)[1], training_matches=n, matches=" ".join(subset(k, n)), unique_training_passes=len(development(k, .4, n)[0]["y"])) for k in FOLDS for n in SIZES]); return R, T
if __name__ == "__main__":
    protocol(); show = lambda R: print(R[R.role == "primary"][["family", "offset_s", "mean_points", "bootstrap_low", "bootstrap_high", "matches_positive", "p_sign_flip", "p_holm"]].round(3).to_string())
    for s, g in dict(GB=filters, T10=ablation, T11=sizes).items():
        if done(s): R, T = g(); print(f"== {s}"); show(R); print(T.round(3).to_string() if s == "GB" else "")
        else: print(f"== {s} is not evaluated yet")
