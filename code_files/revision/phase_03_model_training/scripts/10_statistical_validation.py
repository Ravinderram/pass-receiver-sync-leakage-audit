"""Match-level statistics. The match is the unit; seeds are averaged first."""
from p3eval import *
W = pd.read_csv(f"{ROOT}/per_match_results.csv", encoding="utf-8-sig"); T = lambda m, o, k="top1": W[(W.method == m) & (W.offset_s == o)].set_index("match_id")[k].loc[MATCHES].to_numpy()
X = pd.read_parquet(f"{RES}/cross_offset.parquet").groupby(["train_offset_s", "offset_s", "match_id"]).top1.mean(); cell = lambda a, b: X.loc[(a, b)].loc[MATCHES].to_numpy(); rows = []
def add(family, status, name, offset, d):
    d = 100 * np.asarray(d, float); lo, hi = K2.bootstrap(d); a, b = K2.t_interval(d); q = np.percentile(d, [25, 75]); rows.append(dict(family=family, status=status, comparison=name, offset_s=offset, mean_difference_points=d.mean(), bootstrap_low=lo, bootstrap_high=hi, t_low=a, t_high=b, median=np.median(d), quartile_1=q[0], quartile_3=q[1], minimum=d.min(), maximum=d.max(), matches_positive=int((d > 0).sum()), p_sign_flip=K2.sign_flip(d), **{m: v for m, v in zip(MATCHES, d)}))
for o in OFFSETS: add("A", "primary", "model minus gradient boosting", o, T("model", o) - T("gradient_boosting", o))
for o in OFFSETS: add("B", "primary", "model minus ball direction", o, T("model", o) - T("ball_direction", o))
for k in ("nearest_teammate", "passer_direction"):
    for o in OFFSETS: add("C", "secondary", f"model minus {k.replace('_', ' ')}", o, T("model", o) - T(k, o))
for a, b in zip(OFFSETS, OFFSETS[1:]): add("D", "secondary", f"model at {b} s minus model at {a} s", b, T("model", b) - T("model", a))
add("E", "secondary", "trained 0.0 s, tested 0.4 s, minus the same model tested at 0.0 s", .4, cell(0., .4) - cell(0., 0.)); add("E", "secondary", "trained 0.0 s, tested 0.4 s, minus the model trained at 0.4 s", .4, cell(0., .4) - cell(.4, .4))
for k in ("most_advanced", "random"):
    for o in OFFSETS: add("", "exploratory", f"model minus {k.replace('_', ' ')}", o, T("model", o) - T(k, o))
for a in OFFSETS:
    for b in OFFSETS:
        if a != b: add("", "exploratory", f"trained {a} s: tested at {b} s minus tested at {a} s", b, cell(a, b) - cell(a, a))
add("", "exploratory", "advantage over ball direction at 1.2 s minus the advantage at 0.0 s", 1.2, (T("model", 1.2) - T("ball_direction", 1.2)) - (T("model", 0.) - T("ball_direction", 0.)))
D = pd.DataFrame(rows); D["p_holm"] = np.nan
for f in "ABCDE": k = D.family == f; D.loc[k, "p_holm"] = K2.holm(D[k].p_sign_flip)
write("statistical_validation.csv", D); write("multiple_comparison_analysis.csv", D[D.family != ""].assign(comparisons_in_family=lambda d: d.groupby("family").p_holm.transform("size"), below_0_05_after_holm=lambda d: d.p_holm < .05)[["family", "status", "comparison", "offset_s", "comparisons_in_family", "mean_difference_points", "p_sign_flip", "p_holm", "below_0_05_after_holm"]])
I = []
for m in ("model", "gradient_boosting", *RULES, "random"):
    for o in OFFSETS: v = 100 * T(m, o); lo, hi = K2.bootstrap(v); I.append(dict(method=m, offset_s=o, mean=v.mean(), bootstrap_low=lo, bootstrap_high=hi, median=np.median(v), minimum=v.min(), maximum=v.max(), sd_between_matches=v.std(ddof=1)))
write("results/match_level_intervals.csv", I); print(D[D.family != ""][["family", "comparison", "offset_s", "mean_difference_points", "bootstrap_low", "bootstrap_high", "matches_positive", "p_holm"]].round(3).to_string())
