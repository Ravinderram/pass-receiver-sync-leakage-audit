"""Section III-C and Table 4: distance of the ball to the passer at each synchroniser's emitted frame, by filter and cohort. Read from raw tracking."""
from p5core import *
import pandas as pd, prepare_filters as PF
from concurrent.futures import ProcessPoolExecutor
PP, K2 = PF.PP, PF.K2
def one(m):
    raw = PP.load_raw(m); p = pd.read_csv(f"{P2}/results/pass_table.csv", dtype={"event_id": str}); p = p[p.match_id == m]; R = []
    for h in PP.HALVES:
        S = {"raw positions": {k: raw[h][k] for k in ("Home", "Away", "Ball")}, "two-way 1 Hz Butterworth (submitted)": {k: PP.filter_original(raw[h][k]) for k in ("Home", "Away", "Ball")}, "past-only, nine frames": {k: K2.smooth(raw[h][k], "causal9")[0] for k in ("Home", "Away", "Ball")}}
        V = {"two-way 1 Hz Butterworth (submitted)": PP.velocity_original(S["two-way 1 Hz Butterworth (submitted)"]["Ball"])[:, 0], "raw positions": K2.smooth(raw[h]["Ball"], "raw_backward")[1][:, 0], "past-only, nine frames": K2.smooth(raw[h]["Ball"], "causal9")[1][:, 0]}
        for r in p[p.half == h].to_dict("records"):
            for a, c in (("own", "sync_frame"), ("DataBallPy", "dbp_frame")):
                if pd.isna(r[c]): continue
                f = int(r[c]); [R.append(dict(match_id=m, pass_id=r["pass_id"], synchroniser=a, filter=n, distance=float(np.linalg.norm(q["Ball"][f, 0] - q[r["team_slot"]][f, int(r["passer_slot"])])), ball_speed=float(np.linalg.norm(V[n][f])))) for n, q in S.items()]
    return pd.DataFrame(R)
if __name__ == "__main__":
    protocol()
    with ProcessPoolExecutor(3) as X: D = pd.concat(X.map(one, MATCHES))
    e = pd.read_csv(f"{P2}/configurations/phase_03_eligible_passes.csv").set_index("pass_id").eligible_all_primary; both = set(D[D.synchroniser == "DataBallPy"].pass_id); C_ = {"all synchronised passes (4,230)": lambda d: d, "Phase 3 passes (4,226)": lambda d: d[d.pass_id.map(e).astype(bool)], "passes with both synchronisers": lambda d: d[d.pass_id.isin(both)]}; L = []
    for c, f in C_.items():
        for (s, n), g in f(D).groupby(["synchroniser", "filter"]): g = g[g.distance.notna()]; L.append(dict(cohort=c, synchroniser=s, filter=n, passes=len(g), median_distance_m=g.distance.median(), q25=g.distance.quantile(.25), q75=g.distance.quantile(.75), median_ball_speed=g.ball_speed.median()))
    L = pd.DataFrame(L); write("sync_reconciliation.csv", L); print(L.round(3).to_string())
