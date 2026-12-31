"""All result tables and statistics from the evaluated experiments that exist so far. Same rules at every stage; only complete experiments are used.
The match is the unit: paired differences per seed, then the mean over seeds inside a match, then the equal-weight mean over the seven matches."""
from p4core import *
import p3eval as V, pandas as pd
K2 = V.K2; M_ = ["top1", "top2", "top3", "top5", "mrr", "mean_rank", "median_rank", "nll", "brier", "ece"]; F5 = ("R1", "R2", "R3", "R4", "R5"); RULES = ("ball_direction", "passer_direction", "nearest_teammate", "most_advanced")
write = lambda n, d: atomic(f"{ROOT}/{n}", "\ufeff" + pd.DataFrame(d).to_csv(index=False, lineterminator="\n"))
_f = {}
def frame(n):
    """Results per match, offset and seed of a method; None if it is not evaluated yet."""
    if n not in _f:
        if n == "full": d = pd.read_parquet(f"{P3}/results/model.parquet")
        elif n == "GB1": d = pd.read_parquet(f"{P3}/results/boosting.parquet")
        elif n in RULES or n == "random": d = pd.read_parquet(f"{P3}/results/rules.parquet"); d = d[d.method == n]
        elif n in MASKS: d = pd.read_parquet(p) if os.path.exists(p := f"{RES}/masks.parquet") else None; d = None if d is None else d[d.experiment == n]
        elif n.startswith("S1_") and n not in EXPS: d = pd.read_parquet(p) if os.path.exists(p := f"{RES}/filter_masks.parquet") else None; d = None if d is None else d[d.experiment == n]
        else: d = pd.read_parquet(p) if os.path.exists(p := f"{RES}/model_{n}.parquet") else None
        _f[n] = d
    return _f[n]
def cross(n):
    p = f"{P3}/results/cross_offset.parquet" if n == "full" else f"{RES}/cross_{n}.parquet"; return pd.read_parquet(p) if os.path.exists(p) else None
have = lambda *n: all(frame(x) is not None for x in n)


# ------------------------------------------------------------ statistics
def paired(a, b, offset, metric="top1", seeds=None, scale=100, by_seed=False):
    """Paired differences a - b per match in points. Refuses different passes, matches or seeds. Rules without seeds are used for every seed."""
    c = ["match_id", "seed", "passes", metric]; a, b = (x[x.offset_s == offset][c] for x in (a, b))
    if seeds is not None: a, b = (x[x.seed.isin([-1, *seeds])] for x in (a, b))
    fix = lambda x, s: pd.concat([x.assign(seed=k) for k in s]) if set(x.seed) == {-1} else x
    b, a = fix(b, sorted(set(a.seed))), fix(a, sorted(set(b.seed))); m = a.merge(b, on=["match_id", "seed"], how="outer", suffixes=("_a", "_b"), validate="1:1"); assert not m.isna().any().any(), "matches or seeds differ"; assert (m.passes_a == m.passes_b).all(), "passes differ"; assert set(m.match_id) == set(MATCHES)
    m["d"] = scale * (m[f"{metric}_a"] - m[f"{metric}_b"]); return m.groupby("seed").d.mean() if by_seed else m.groupby("match_id").d.mean().loc[MATCHES]
def describe(d, seed_means=None):
    d = pd.Series(d, dtype=float); lo, hi = K2.bootstrap(d); a, b = K2.t_interval(d); s = d.std(ddof=1); pos, neg = int((d > 0).sum()), int((d < 0).sum())
    return dict(mean_points=d.mean(), median_points=d.median(), sd_matches=s, sd_seeds=np.nan if seed_means is None or len(seed_means) < 2 else pd.Series(seed_means).std(ddof=1), minimum=d.min(), maximum=d.max(), matches_positive=pos, matches_negative=neg, bootstrap_low=lo, bootstrap_high=hi, t_low=a, t_high=b, effect_size_dz=d.mean() / s if s > 0 else np.nan, p_sign_flip=K2.sign_flip(d), reading="consistent" if max(pos, neg) == len(d) and lo * hi > 0 else "uncertain")
def drops(n, a, b):
    """Accuracy at the training offset a minus accuracy at the test offset b, per match and seed."""
    x = cross(n); x = x[x.train_offset_s == a].pivot(index=["match_id", "seed"], columns="offset_s", values="top1"); return 100 * (x[a] - x[b])
def drop_difference(n, a, b, by_seed=False):
    """Drop of the full model minus the drop of model n; same matches and seeds."""
    f, g = drops("full", a, b), drops(n, a, b); f = f.loc[g.index]; assert len(f) == len(g) == 7 * g.index.get_level_values("seed").nunique(); d = f - g; return d.groupby("seed").mean() if by_seed else d.groupby("match_id").mean().loc[MATCHES]
def FAMILIES():
    P = lambda a, b: [(a, b, o) for o in OFFSETS]; return dict(A=P("full", "R1"), B=P("full", "R2"), C=P("R1", "I1"), D=P("full", "R6"), E=P("full", "GB2"), F=[(e, 0.0, 0.4) for e in ("R1", "R2", "R5")])
SEC = {"full minus R3": ("full", "R3"), "full minus R4": ("full", "R4"), "full minus R5": ("full", "R5"), "R2 minus R4": ("R2", "R4"), "R2 minus I2": ("R2", "I2"), "R4 minus I3": ("R4", "I3"), "R1 minus GB1": ("R1", "GB1"), **{f"R1 minus {r.replace('_', ' ')}": ("R1", r) for r in ("nearest_teammate", "passer_direction", "ball_direction")}, "GB2 minus GB1": ("GB2", "GB1")}
SUP = {"R1 minus GB1V": ("R1", "GB1V"), "GB2 minus GB1V": ("GB2", "GB1V"), "GB1V minus GB1": ("GB1V", "GB1"), "GB2 minus R1": ("GB2", "R1"), "full minus GB1": ("full", "GB1"), "R2 minus R1": ("R2", "R1"), "R3 minus R1": ("R3", "R1"), "R4 minus R1": ("R4", "R1"), "R5 minus R1": ("R5", "R1"), "R2 minus R5": ("R2", "R5"), **{f"{e} minus GB1": (e, "GB1") for e in ("R2", "R3", "R4", "R5", "R6")}, **{f"full minus {m}": ("full", m) for m in MASKS}, "R3 minus I6": ("R3", "I6"), "R5 minus I7": ("R5", "I7")}


def statistics():
    R = []
    def add(fam, role, name, o, d, s=None, metric="top1", **k): R.append(dict(family=fam, role=role, comparison=name, metric=metric, offset_s=o) | k | describe(d, s) | {m: float(v) for m, v in zip(MATCHES, d)})
    def pair(fam, role, name, a, b, metric="top1", seeds=None, offs=OFFSETS, scale=100):
        if not have(a, b): return
        A, B = frame(a), frame(b)
        if seeds: A, B = (x[x.seed.isin([-1, *seeds])] for x in (A, B))
        d = {o: paired(A, B, o, metric, scale=scale) for o in offs}; s = {o: paired(A, B, o, metric, scale=scale, by_seed=True) for o in offs}
        for o in offs: add(fam, role, name, o, d[o], s[o], metric)
        if len(offs) == 5 and metric == "top1": add(fam and f"{fam} average", role, name, "mean of five", sum(d.values()) / 5, sum(s.values()) / 5)
    for f, L in FAMILIES().items():
        if f != "F": pair(f, "primary", f"{L[0][0]} minus {L[0][1]}", L[0][0], L[0][1])
        elif all(cross(e) is not None for e, *_ in L): [add("F", "primary", f"cross-offset drop: full minus {e}", b, drop_difference(e, a, b), drop_difference(e, a, b, True), train_offset_s=a) for e, a, b in L]
    for n, (a, b) in SEC.items(): pair("", "secondary", n, a, b)
    for n, (a, b) in SUP.items(): pair("", "supplementary", n, a, b)
    pair("", "supplementary (added after 4C)", "R1 minus I5", "R1", "I5")
    for k in ("top3", "mrr", "ece", "nll", "brier"):
        for e in (*F5, "R6"): pair("", "secondary" if e == "R6" and k in ("top3", "mrr") else "supplementary", f"full minus {e}", "full", e, k, scale=100 if k in ("top3", "ece") else 1)
    for e in (*F5, "R6"):
        if cross(e) is None: continue
        for a in OFFSETS:
            for b in OFFSETS:
                if a != b and (e, a, b) not in FAMILIES()["F"]: add("", "secondary" if a == 0.0 else "supplementary", f"cross-offset drop: full minus {e}", b, drop_difference(e, a, b), drop_difference(e, a, b, True), train_offset_s=a)
    pair("", "supplementary", "R1R minus R1 (three seeds)", "R1R", "R1", seeds=(0, 1, 2))
    if cross("R1R") is not None: add("", "supplementary", "cross-offset drop: full minus R1R", .4, drop_difference("R1R", 0., .4), drop_difference("R1R", 0., .4, True), train_offset_s=0.0)
    for f in FILTERS:
        s = (0, 1, 2); pair("", "secondary", f"filter {f} minus 9-frame filter (three seeds)", f"S1_{f}", "full", seeds=s); pair("", "supplementary", f"filter {f}: full minus masked I1", f"S1_{f}", f"S1_{f}_masked", seeds=s); pair("", "supplementary", f"filter {f}: full minus ball direction", f"S1_{f}", f"S1_{f}_ball_direction", seeds=s)
        if have(f"S2_{f}", f"S1_{f}"):
            pair("", "supplementary", f"filter {f}: full minus R1", f"S1_{f}", f"S2_{f}", seeds=s, offs=[0.0, 0.4])
            for o in (0.0, 0.4): add("", "supplementary", f"ball information gap: filter {f} minus 9-frame filter", o, paired(frame(f"S1_{f}"), frame(f"S2_{f}"), o) - paired(frame("full"), frame("R1"), o, seeds=s))
        if cross(f"S1_{f}") is not None: add("", "supplementary", f"cross-offset drop: 9-frame filter minus filter {f}", .4, drop_difference(f"S1_{f}", 0., .4), drop_difference(f"S1_{f}", 0., .4, True), train_offset_s=0.0)
    D = pd.DataFrame(R); D["p_holm"] = np.nan; D["tests_in_family"] = np.nan
    for f in "ABCDEF": k = D.family == f; D.loc[k, "p_holm"] = K2.holm(D[k].p_sign_flip); D.loc[k, "tests_in_family"] = k.sum()
    write("statistical_validation.csv", D); write("multiple_comparison_analysis.csv", D[D.family.isin(list("ABCDEF"))].assign(below_0_05_after_holm=lambda d: d.p_holm < .05, smallest_possible_p_holm=lambda d: d.tests_in_family * 2 / 128)[["family", "comparison", "offset_s", "tests_in_family", "mean_points", "p_sign_flip", "p_holm", "smallest_possible_p_holm", "below_0_05_after_holm", "reading"]]); return D


# ---------------------------------------------------------------- tables
def detail(e, name, *others):
    """One row per fold, offset and seed, next to the full model and simple baselines."""
    if not have(e): return
    d = frame(e).copy(); k = ["match_id", "offset_s", "seed"]; r = f"{RES}/runs_{e}.parquet"
    if os.path.exists(r): h = pd.read_parquet(r); d = d.merge(h[["fold", "offset_s", "seed", "best_epoch", "epochs_run", "seconds"]].rename(columns={"seconds": "training_seconds"}), on=["fold", "offset_s", "seed"]).assign(parameters=35909)
    for o in ("full", *others):
        b = frame(o); b = b[["match_id", "offset_s", "top1"] + ([] if (b.seed == -1).all() else ["seed"])].rename(columns={"top1": f"{o}_top1"}); d = d.merge(b, on=[c for c in k if c in b]); d[f"minus_{o}_points"] = 100 * (d.top1 - d[f"{o}_top1"])
    write(name, d.assign(label=(EXPS.get(e) or GBS[e])["label"]))
ORDER = ["full", *F5, "R6", "R1R", "GB1", "GB1V", "GB2", *RULES, "random", *MASKS, *[f"S1_{f}" for f in FILTERS], *[f"S2_{f}" for f in FILTERS], *[f"S1_{f}_masked" for f in FILTERS]]
def summaries():
    W = pd.concat([frame(n).assign(method=n) for n in ORDER if have(n)]); pm = W.groupby(["method", "offset_s", "match_id"]).agg(passes=("passes", "first"), seeds=("seed", "nunique"), sd_over_seeds=("top1", "std"), **{m: (m, "mean") for m in M_}).reset_index(); write("per_match_results.csv", pm); ps = W[W.seed >= 0].groupby(["method", "offset_s", "seed"])[M_].mean().reset_index(); write("per_seed_results.csv", ps)
    g = pm.groupby(["method", "offset_s"]); s = g[M_].mean(); s["sd_matches"] = g.top1.std(); s["minimum_match"] = g.top1.min(); s["maximum_match"] = g.top1.max(); s["sd_seeds"] = ps.groupby(["method", "offset_s"]).top1.std(); s["seeds"] = g.seeds.first(); ci = {k: K2.bootstrap(100 * v.set_index("match_id").top1.loc[MATCHES]) for k, v in g}; s["bootstrap_low"] = [ci[k][0] for k in s.index]; s["bootstrap_high"] = [ci[k][1] for k in s.index]; s = s.reset_index(); s["order"] = s.method.map(ORDER.index); s = s.sort_values(["order", "offset_s"]).drop(columns="order"); s.insert(1, "description", s.method.map(lambda m: "full input (Phase 3)" if m == "full" else (EXPS.get(m) or GBS.get(m) or {}).get("label", m.replace("_", " "))))
    write("per_offset_results.csv", s); write("ranking_metrics.csv", s[["method", "description", "offset_s", "seeds", "top1", "top2", "top3", "top5", "mrr", "mean_rank", "median_rank"]]); write("calibration_metrics.csv", s[s.nll.notna()][["method", "description", "offset_s", "nll", "brier", "ece"]]); return s
def crosses():
    L = []
    for e in ("full", *F5, "R6", "R1R", *[f"S1_{f}" for f in FILTERS], *[f"S2_{f}" for f in FILTERS]):
        x = cross(e)
        if x is None: continue
        m = x.groupby(["train_offset_s", "offset_s", "match_id"])[["top1", "top3", "mrr"]].mean().groupby(level=[0, 1]).agg("mean").reset_index(); own = m[m.train_offset_s == m.offset_s].set_index("train_offset_s").top1; at = m[m.train_offset_s == m.offset_s].set_index("offset_s").top1; m["drop_points"] = 100 * (m.train_offset_s.map(own) - m.top1); m["relative_drop_percent"] = 100 * (1 - m.top1 / m.train_offset_s.map(own)); m["loss_against_model_trained_there_points"] = 100 * (m.offset_s.map(at) - m.top1); L.append(m.rename(columns={"offset_s": "test_offset_s"}).assign(method=e, seeds=x.seed.nunique()))
    if len(L) > 1: write("cross_offset_ablation_results.csv", pd.concat(L)[["method", "seeds", "train_offset_s", "test_offset_s", "top1", "top3", "mrr", "drop_points", "relative_drop_percent", "loss_against_model_trained_there_points"]])
def masking(S):
    if not have("I1"): return
    D = pd.read_parquet(f"{RES}/masks.parquet"); k = ["match_id", "fold", "offset_s", "seed"]; m = D[D.experiment != "none"].merge(D[D.experiment == "none"][k + ["top1", "top3", "ece", "nll", "brier", "mean_rank", "confidence", "p_receiver"]], on=k, suffixes=("", "_original")); m["drop_points"] = 100 * (m.top1_original - m.top1); m["top3_drop_points"] = 100 * (m.top3_original - m.top3)
    for c in ("ece", "nll", "brier", "mean_rank", "confidence", "p_receiver"): m[f"{c}_change"] = m[c] - m[f"{c}_original"]
    N = {"I1": "all ball information, distance = 0 m (rule R1)", "I2": "ball velocity 0", "I3": "all velocities 0", "I4": "ball object only, distance kept (submitted paper)", "I5": "ball object, distance = training mean (submitted paper)", "I6": "player velocity 0", "I7": "ball held at its last position"}; q = m.groupby(["experiment", "offset_s", "match_id"]).mean(numeric_only=True).groupby(["experiment", "offset_s"]).mean().reset_index(); q["relative_drop_percent"] = 100 * (1 - q.top1 / q.top1_original); q.insert(1, "mask", q.experiment.map(N)); q.insert(2, "matching_retrained_model", q.experiment.map(lambda e: MASKS[e][1] or "none")); write("inference_masking_results.csv", q[["experiment", "mask", "matching_retrained_model", "offset_s", "top1_original", "top1", "drop_points", "relative_drop_percent", "top3_original", "top3", "top3_drop_points", "mean_rank_original", "mean_rank", "ece_original", "ece", "nll_original", "nll", "brier_original", "brier", "confidence_original", "confidence", "confidence_change", "p_receiver_original", "p_receiver"]])
    T = lambda n, o: S[(S.method == n) & (S.offset_s == o)].iloc[0].top1; L = []
    for i, e in (*((i, e) for i, (r, e) in MASKS.items()), ("I5", "R1")):  # I5/R1 was added after the 4C results were seen: same information removed, but with a possible distance
        if e and have(e):
            for o in OFFSETS: d = describe(paired(frame(e), frame(i), o)); L.append(dict(mask=i, retrained=e, removed=N[i], offset_s=o, full=T("full", o), masked=T(i, o), retrained_top1=T(e, o), masking_drop_points=100 * (T("full", o) - T(i, o)), retraining_gap_points=100 * (T("full", o) - T(e, o)), retrained_minus_masked_points=d["mean_points"], bootstrap_low=d["bootstrap_low"], bootstrap_high=d["bootstrap_high"], matches_retrained_better=d["matches_positive"]))
    write("masking_vs_retraining.csv", L)
    A = pd.read_csv(f"{PROJECT}/work/ball_mask_summary.csv"); L = []; pool = lambda o, k, c: (lambda x: float(np.average(x[c], weights=x.n)))(A[(A.train_lead_s == o) & (A["mask"] == k)]); z = lambda o, k: pool(o, "ball_token", "normal_mean") if k == "none" else pool(o, k, "masked_mean")
    for o in (0.0, 0.4):
        for k, i in (("ball_token", "I4"), ("ball_token_and_balldist", "I5")): L.append(dict(offset_s=o, mask=N[i], phase_4_id=i, submitted_full=z(o, "none"), submitted_masked=z(o, k), submitted_drop_points=100 * (z(o, "none") - z(o, k)), corrected_full=T("full", o), corrected_masked=T(i, o), corrected_drop_points=100 * (T("full", o) - T(i, o)), corrected_random=T("random", o), retrained_without_ball=T("R1", o), retraining_gap_points=100 * (T("full", o) - T("R1", o)), how_to_read="Submitted: two test matches, two-way filter. Corrected: seven held-out matches, past-only filter, ten seeds. The two columns differ in more than the filter."))
    write("original_vs_corrected_masking.csv", L)
def costs():
    L = [pd.read_parquet(f"{RES}/cost_{s}.parquet").assign(sub_phase=s) for s in SUBS if os.path.exists(f"{RES}/cost_{s}.parquet")]
    if L: c = pd.concat(L); write("computational_cost_summary.csv", c.groupby(["sub_phase", "experiment", "kind"]).agg(jobs=("seconds", "size"), total_minutes=("seconds", lambda s: s.sum() / 60), mean_seconds=("seconds", "mean"), max_seconds=("seconds", "max"), mean_epochs=("epochs", "mean"), max_gpu_mb=("gpu_mb", "max"), storage_mb=("size_mb", "sum")).reset_index())
    L = [pd.read_parquet(p) for s in SUBS if os.path.exists(p := f"{RES}/pretraining_{s}.parquet")]
    if L: write("pretraining_results.csv", pd.concat(L))
def pretraining():
    if not have("R6"): return
    a = pd.read_csv(f"{P3}/validation_results.csv", encoding="utf-8-sig"); a = a[a.fold.astype(str) != "original"].astype({"fold": int}); R = pd.read_csv(f"{P3}/experiment_registry.csv", encoding="utf-8-sig"); sec = R[R.kind == "main"].set_index("experiment_id").seconds; enc = R[(R.kind == "pretrain")].assign(fold=lambda d: d.fold.astype(str)).set_index(["fold", "offset_s", "seed"]).seconds; enc.index = [(str(f), float(o), int(s)) for f, o, s in enc.index]
    a = a.assign(training_seconds=a.experiment_id.map(sec).astype(float), pretraining_seconds=[float(enc[(str(f), float(o), int(s))]) for f, o, s in zip(a.fold, a.offset_s, a.seed)]); k = ["fold", "offset_s", "seed"]; f = frame("full")[k + ["match_id", "top1", "top3", "mrr"]].merge(a[k + ["best_epoch", "epochs_run", "best_val_top1", "training_seconds", "pretraining_seconds"]], on=k).assign(start="pretrained (Phase 3)"); g = frame("R6")[k + ["match_id", "top1", "top3", "mrr"]].merge(pd.read_parquet(f"{RES}/runs_R6.parquet")[k + ["best_epoch", "epochs_run", "best_val_top1", "seconds"]].rename(columns={"seconds": "training_seconds"}), on=k).assign(pretraining_seconds=0.0, start="random (R6)"); L = [f, g]
    for e in ("R1", "R1R"):
        if have(e): r = pd.read_parquet(f"{RES}/runs_{e}.parquet")[k + ["best_epoch", "epochs_run", "best_val_top1", "seconds"]].rename(columns={"seconds": "training_seconds"}); L.append(frame(e)[k + ["match_id", "top1", "top3", "mrr"]].merge(r, on=k).assign(pretraining_seconds=np.nan if e == "R1" else 0.0, start=f"ball-free, {'pretrained (R1)' if e == 'R1' else 'random (R1R)'}"))
    write("pretraining_ablation.csv", pd.concat(L).assign(note="Phase 3 seconds were measured before the speed-up of Phase 4 (same numbers, about 40% less time); compare epochs, not seconds"))
def filters(S):
    if not have("S1_causal7"): return
    L = []; T = lambda n, o, s=(0, 1, 2): frame(n)[(frame(n).offset_s == o) & frame(n).seed.isin([-1, *s])].groupby("match_id").top1.mean().mean()
    for f in ("causal9", *FILTERS):
        full, free, mk, bd, nt = (("full", "R1", "I1", "ball_direction", "nearest_teammate") if f == "causal9" else (f"S1_{f}", f"S2_{f}", f"S1_{f}_masked", f"S1_{f}_ball_direction", f"S1_{f}_nearest_teammate"))
        for o in OFFSETS: r = dict(filter=f, offset_s=o, seeds=3, full=T(full, o), masked_I1=T(mk, o), ball_direction=T(bd, o), nearest_teammate=T(nt, o), ball_free=T(free, o) if o in (0.0, 0.4) else np.nan); d = drops("full" if f == "causal9" else full, 0.0, o) if o else None; r |= dict(gap_full_minus_ball_free_points=100 * (r["full"] - r["ball_free"]), masking_drop_points=100 * (r["full"] - r["masked_I1"]), advantage_over_ball_direction_points=100 * (r["full"] - r["ball_direction"]), cross_offset_drop_from_0_points=np.nan if d is None else d[d.index.get_level_values("seed").isin([0, 1, 2])].groupby("match_id").mean().mean()); L.append(r)
    write("filter_sensitivity_results.csv", L)


def main():
    protocol(); amendment(); S = summaries(); D = statistics()
    for e, n in (("R1", "ball_free_model_results.csv"), ("R2", "ball_velocity_ablation.csv"), ("R3", "player_velocity_ablation.csv"), ("R4", "all_velocity_ablation.csv"), ("R5", "additional_feature_ablation.csv")): detail(e, n, *(("GB1", "nearest_teammate") if e == "R1" else ("R1", "GB1")))
    if have("GB2", "GB1V"): write("ball_aware_gradient_boosting.csv", pd.concat([frame(g).assign(method=g, ball_information=g == "GB2") for g in ("GB1", "GB1V", "GB2")]))
    crosses(); masking(S); costs(); pretraining(); filters(S); print(S[["method", "offset_s", "top1", "top3", "bootstrap_low", "bootstrap_high"]].round(3).to_string()); print(D[D.role == "primary"][["family", "comparison", "offset_s", "mean_points", "bootstrap_low", "bootstrap_high", "matches_positive", "p_holm", "reading"]].round(3).to_string())
if __name__ == "__main__": main()
