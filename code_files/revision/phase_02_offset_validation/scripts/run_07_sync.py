"""DataBallPy against our synchroniser: same raw arrays, filter, candidates, labels and (common) passes."""
from p2core import *
own, dbp = pd.read_pickle(f"{RES}/pred_methods.pkl"), pd.read_pickle(f"{RES}/pred_dbp.pkl"); fine = pd.read_pickle(f"{RES}/pred_main.pkl"); T = pd.read_csv(f"{RES}/pass_table.csv")
def elig(t): g = t[(t.status == "ok") & t.lead.isin(PRIMARY) & (t.method == "causal9")].groupby("pass_id").size(); return set(g.index[g == len(PRIMARY)])
common = elig(own) & elig(dbp); clean = common - set(T.pass_id[T.collision_any]); R = []
SET = [("DataBallPy, emitted frame", dbp, 0), ("DataBallPy, 0.4 s earlier", dbp, 10), ("Own synchroniser, emitted frame", own, 0), ("Own synchroniser, 0.4 s earlier", own, 10)]
for meth in ("causal9", "raw_backward"):
    for pop in ("common passes", "common passes without frame collisions", "each pipeline's own passes"):
        for nm, t, l in SET:
            q = t[(t.method == meth) & (t.lead == l) & (t.status == "ok")]; q = q if pop.startswith("each") else q[q.pass_id.isin(common if pop == "common passes" else clean)]
            g = q.groupby("match_id")[["ball_direction_hit", "nearest_teammate_hit", "passer_direction_hit"]].mean(); D = (g.ball_direction_hit - g.nearest_teammate_hit).loc[MATCHES]; ci = bootstrap(D)
            R.append(dict(comparison=nm, velocity_method=meth, population=pop, passes=len(q), coverage_of_4230=len(q) / 4230, median_ball_speed=q.ball_speed.median(), median_ball_to_passer=q.ball_to_passer.median(), ball_direction_macro=g.ball_direction_hit.mean(), ball_direction_pooled=q.ball_direction_hit.mean(), nearest_macro=g.nearest_teammate_hit.mean(), nearest_pooled=q.nearest_teammate_hit.mean(), excess_macro=D.mean(), excess_ci_low=ci[0], excess_ci_high=ci[1], excess_min_match=D.min(), excess_max_match=D.max(), matches_above=int((D > 0).sum()), undefined_ball_direction=int((~q.ball_direction_defined).sum())))
R = pd.DataFrame(R); R.loc[len(R)] = dict(comparison="Own synchroniser, independently selected offset", velocity_method="causal9", population=NONE + " in every fold: no row can be computed"); R.to_csv(f"{ROOT}/synchronisation_comparison.csv", index=False, encoding="utf-8-sig"); print(R.round(3).drop(columns=["coverage_of_4230"]).to_string())
# full curves on the common passes, and the frozen rule applied to DataBallPy frames
C_ = []
for nm, t in (("own", fine[fine.lead.isin(FINE)]), ("databallpy", dbp[dbp.method == "causal9"])):
    q = t[(t.status == "ok") & t.pass_id.isin(common)]; n = q.groupby("pass_id").size(); q = q[q.pass_id.isin(n.index[n == len(FINE)])]
    g = q.groupby(["match_id", "lead"])[["ball_direction_hit", "nearest_teammate_hit", "ball_speed"]].agg({"ball_direction_hit": "mean", "nearest_teammate_hit": "mean", "ball_speed": "median"}).reset_index(); g["synchroniser"] = nm; C_.append(g)
    print(nm, "outer selections, primary rule:", [select_for(q, o["development"], PRIMARY) for o in outer_folds()], "tolerance 5 pp:", [select_for(q, o["development"], PRIMARY, .05) for o in outer_folds()], "| fine grid, primary rule:", [select_for(q, o["development"], FINE) for o in outer_folds()])
C_ = pd.concat(C_); C_["excess"] = C_.ball_direction_hit - C_.nearest_teammate_hit; C_.to_csv(f"{RES}/sync_curves.csv", index=False); print((100 * C_.groupby(["synchroniser", "lead"]).excess.mean().unstack(0)).round(1).T.to_string())
d = T[T.dbp_frame.notna()]; d = d.assign(diff=d.dbp_frame - d.sync_frame); d[["pass_id", "match_id", "sync_frame", "dbp_frame", "diff"]].to_csv(f"{RES}/frame_difference.csv", index=False)
print("DataBallPy minus own frame:", d["diff"].describe(percentiles=[.05, .25, .5, .75, .95]).round(1).to_dict(), "same", (d["diff"] == 0).mean(), "within 2", (d["diff"].abs() <= 2).mean(), "later", (d["diff"] > 0).mean(), "DataBallPy frame collisions", int(d.duplicated(["match_id", "half", "dbp_frame"], keep=False).sum()))
