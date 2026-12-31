"""EXPLORATORY, added after the results were seen. Where does the ball's advantage come from? Full network minus R1 for passes whose window (own frame or DataBallPy minus the
offset) ends at or before the human reference, and for passes whose window ends after it. Control: the same passes with windows before the reference. Writes elastic_ball_gain_by_timing.csv."""
from p5core import *
import pandas as pd
EM = ("J03WMX", "J03WN1", "J03WPY"); D = f"{RES}/elastic"; E = pd.read_csv(f"{D}/errors_per_pass.csv").set_index("pass_id"); R = []
def gain(m, a, o): p = pd.read_parquet(f"{D}/passes_{m}_{a}_{o:.1f}.parquet"); p = p[p.model.isin(["full", "R1"])]; return p.groupby(["pass_id", "model"], observed=True).correct.mean().unstack()
for m in EM:
    for o in OFFSETS:
        ref = gain(m, "reference", o)
        for a, c in (("own", "error_own"), ("databallpy", "error_databallpy")):
            g = gain(m, a, o); err = E.loc[g.index, c]; assert err.notna().all() and g.notna().all().all(); after = err - round(o * 25) > 0; r = ref.reindex(g.index); assert r.notna().all().all(); n = len(g); d = 100 * (g.full - g.R1); q = 100 * (r.full - r.R1)
            for k, i in (("at or before the reference", ~after), ("after the reference", after), ("all", after | ~after)): R.append(dict(match_id=m, anchor=a, offset_s=o, window_ends=k, passes=int(i.sum()), full=100 * g.full[i].mean(), R1=100 * g.R1[i].mean(), gain=d[i].mean(), share_of_total_gain_points=d[i].sum() / n, same_passes_reference_window_gain=q[i].mean()))
T = pd.DataFrame(R); V = ["full", "R1", "gain", "share_of_total_gain_points", "same_passes_reference_window_gain"]; M = T.groupby(["anchor", "offset_s", "window_ends"]).agg({"passes": "sum"} | {v: "mean" for v in V}).reset_index().assign(match_id="mean of matches"); T = pd.concat([M, T]); write("elastic_ball_gain_by_timing.csv", T)
print(M.round(1).to_string()); print(T[(T.window_ends == "at or before the reference") & (T.match_id != "mean of matches")].pivot_table(index=["anchor", "offset_s"], columns="match_id", values="gain").round(1).to_string()); print(T[(T.window_ends == "after the reference") & (T.match_id != "mean of matches")].pivot_table(index=["anchor", "offset_s"], columns="match_id", values=["gain", "passes"]).round(1).to_string())
