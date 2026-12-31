"""Outer and nested selection. Selections are written to disk BEFORE any held-out value is computed."""
from p2core import *
A = pd.read_pickle(f"{RES}/pred_main.pkl"); A = A[A.status == "ok"]; P = A[A.common_primary & A.lead.isin(PRIMARY)]; TOL = [0.0] + [t / 100 for t in PR_["secondary_tolerances_pp"]]
fmt = lambda s: NONE if s is None else f"{s / FPS:.2f}"; O, I = outer_folds(), inner_folds()
json.dump(O, open(f"{ROOT}/outer_fold_definitions.json", "w"), indent=1); json.dump(I, open(f"{ROOT}/inner_fold_definitions.json", "w"), indent=1)
sel = [dict(level="outer", fold=o["fold"], held_out=o["test"], development=" ".join(o["development"]), tolerance_pp=100 * t, rule="primary" if t == 0 else "secondary", selected_frames=select_for(P, o["development"], PRIMARY, t)) for o in O for t in TOL]
sel += [dict(level="inner", fold=f"{f['outer_fold']}.{f['inner_fold']}", held_out=f["validation"], outer_test=f["outer_test"], development=" ".join(f["development"]), tolerance_pp=100 * t, rule="primary" if t == 0 else "secondary", selected_frames=select_for(P, f["development"], PRIMARY, t)) for f in I for t in TOL]
S = pd.DataFrame(sel); S.to_csv(f"{RES}/selections_frozen.csv", index=False)          # step 5: saved before held-out evaluation
h = hashlib.sha256(open(f"{RES}/selections_frozen.csv", "rb").read()).hexdigest(); print("selections saved", h)
D = excess_table(P, PRIMARY); B, N = (P.groupby(["match_id", "lead"])[f"{k}_hit"].mean().unstack() for k in ("ball_direction", "nearest_teammate"))
S["selected_offset"] = S.selected_frames.map(lambda v: NONE if pd.isna(v) else f"{v / FPS:.2f}")
for pre, col in (("heldout_at_selected", S.selected_frames), ("heldout_at_0p4", pd.Series(10, S.index))):
    for nm, Q in (("ball_direction", B), ("nearest", N), ("excess", D)): S[f"{pre}_{nm}"] = [np.nan if pd.isna(c) else Q.loc[m, int(c)] for m, c in zip(S.held_out, col)]
dev = [D.loc[d.split()].mean() for d in S.development]
for l in PRIMARY: S[f"development_mean_excess_{l / FPS:.1f}s"] = [d[l] for d in dev]; S[f"heldout_excess_{l / FPS:.1f}s"] = [D.loc[m, l] for m in S.held_out]
S.drop(columns="selected_frames")[S.level == "outer"].dropna(axis=1, how="all").to_csv(f"{ROOT}/independent_offset_selection.csv", index=False, encoding="utf-8-sig"); S.drop(columns="selected_frames")[S.level == "inner"].to_csv(f"{ROOT}/nested_validation_results.csv", index=False, encoding="utf-8-sig")
st = S.groupby(["level", "tolerance_pp", "selected_offset"]).size().rename("folds").reset_index(); st["share"] = st.folds / st.groupby(["level", "tolerance_pp"]).folds.transform("sum")
inn = S[S.level == "inner"].merge(S[S.level == "outer"][["held_out", "tolerance_pp", "selected_offset"]], left_on=["outer_test", "tolerance_pp"], right_on=["held_out", "tolerance_pp"], suffixes=("", "_outer")); agr = (inn.selected_offset == inn.selected_offset_outer).groupby(inn.tolerance_pp).mean(); st["inner_agrees_with_outer_share"] = np.where(st.level == "inner", st.tolerance_pp.map(agr), np.nan)
st.to_csv(f"{ROOT}/offset_selection_stability.csv", index=False, encoding="utf-8-sig"); print(st.to_string()); print((100 * D).round(1).to_string()); print("macro", (100 * D.mean()).round(2).to_dict())
print(S[(S.level == "outer") & (S.tolerance_pp == 0)][[c for c in S if c.startswith("development_mean")]].mul(100).round(2).to_string()); print("inner development mean at 1.2 s, min/max", 100 * S[(S.level == "inner") & (S.tolerance_pp == 0)]["development_mean_excess_1.2s"].agg(["min", "max"]).round(4))
# labels of the outer test match changed in 200 ways: selection must not move; a change in a development match must be able to move it
rng = np.random.default_rng(PR_["random_seeds"]["perturbation"]); bad = tried = 0
base = {(r.fold, r.tolerance_pp): r.selected_offset for r in S[S.level == "outer"].itertuples()}
for o in O:
    for rep in range(200):
        Q = P[["match_id", "lead", "ball_direction_hit", "nearest_teammate_hit"]].copy(); k = (Q.match_id == o["test"]).to_numpy()
        for c in ("ball_direction_hit", "nearest_teammate_hit"): Q.loc[k, c] = rng.integers(0, 2, k.sum()) if rep else 1.0 * (c == "nearest_teammate_hit")
        t = TOL[rep % len(TOL)]; tried += 1; bad += fmt(select_for(Q, o["development"], PRIMARY, t)) != base[(o["fold"], 100 * t)]
json.dump(dict(replacements=tried, selections_changed=bad), open(f"{RES}/label_change_check.json", "w")); print("changed outer-test outcomes", tried, "selection changed", bad)
# original split
R = []
for nm, d, ev in (("four training matches", MATCHES[:4], [["J03WR9"]]), ("five non-test matches", MATCHES[:5], [MATCHES[5:]])):
    for t in TOL:
        s = select_for(P, d, PRIMARY, t)
        for e in ev:
            q = dict(selection_on=nm, tolerance_pp=100 * t, rule="primary" if t == 0 else "secondary", recomputed_offset=fmt(s), originally_published_offset="0.40", evaluated_on="validation J03WR9" if len(e) == 1 else "test J03WMX and J03WN1 (previously examined)", passes=int(P[P.match_id.isin(e) & (P.lead == 0)].shape[0]))
            for lab, l in (("at_recomputed", s), ("at_0p4", 10)):
                for n_, Q in (("ball_direction", B), ("nearest", N), ("excess", D)): q[f"{lab}_{n_}"] = np.nan if l is None else Q.loc[e, l].mean()
            for l in PRIMARY: q[f"selection_mean_excess_{l / FPS:.1f}s"] = D.loc[d, l].mean()
            q["offset_0p4_justified"] = "yes" if t == 0 and s == 10 else "no" if t == 0 else "not decided by a secondary tolerance"; q["any_offset_meets_primary_rule"] = select_for(P, d, PRIMARY) is not None; R.append(q)
R = pd.DataFrame(R); R.to_csv(f"{ROOT}/original_split_comparison.csv", index=False, encoding="utf-8-sig"); print(R.iloc[:, [0, 1, 3, 5, 10, 13]].to_string()); print((100 * R[[c for c in R if c.startswith("selection_mean")]].iloc[[0, 5]]).round(2).to_string())
