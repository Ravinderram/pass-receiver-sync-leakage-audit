"""Ball behaviour frame by frame around the event frame, the same calculation for Metrica and the Bundesliga (plan A 11, B 8)."""
from p5core import *
import pandas as pd, external_validation as X, elastic_models as EM, elastic_timing as ET, metrica_eval as ME
PP = X.PP; STEPS = np.arange(-40, 16)


def velocities(b):
    """nine: slope of the past-only filter used by the models. raw: last frame minus the one before, no smoothing. central: one frame before to one after."""
    raw = np.full_like(b, np.nan); raw[1:] = (b[1:] - b[:-1]) * 25; return dict(nine=PP.smooth(dict(Ball=b[:, None]), "causal", ("Ball",))["Ball"][1][:, 0], raw=raw)
def profile(name, P, H, frame):
    """P: passes with half, side, passer, receiver, frame. H[half]: raw arrays."""
    V = {h: velocities(H[h]["Ball"][:, 0]) for h in H}; R = []
    for s in STEPS:
        c = {k: [] for k in ("nine", "raw", "nearest", "speed", "distance")}
        for r in P:
            h = H[r["half"]]; f = int(r[frame]) + s
            if f < 10 or f >= len(h["Ball"]): continue
            b, t = h["Ball"][f, 0], h[r["side"]][f]; p = t[r["passer"]]; m = t.copy(); m[r["passer"]] = np.nan
            if np.isnan(b[0]) or np.isnan(p[0]) or np.isnan(m[r["receiver"], 0]): continue
            c["nearest"].append(np.nanargmin(np.linalg.norm(m - p, axis=1)) == r["receiver"]); c["distance"].append(np.linalg.norm(b - p)); c["speed"].append(np.linalg.norm(V[r["half"]]["raw"][f])); w = m - b
            for k in ("nine", "raw"):
                v = V[r["half"]][k][f]
                if np.isnan(v[0]): c[k].append(np.nan); continue
                q = (w @ v) / (np.linalg.norm(w, axis=1) * np.linalg.norm(v) + 1e-9); c[k].append(float(np.nanargmax(q) == r["receiver"]))
        R.append(dict(data=name, frame_from_event=s, passes=len(c["nearest"]), direction_nine=np.nanmean(c["nine"]), direction_raw=np.nanmean(c["raw"]), nearest=np.mean(c["nearest"]), median_speed_raw=np.nanmedian(c["speed"]), median_ball_to_passer_m=np.median(c["distance"])))
    return R
def straightness(name, P, H, start, end):
    """Share of inner frames in which the ball continues exactly straight and evenly (second difference below 2 mm and 1 cm)."""
    F, G, last = [], [], {}
    for r in sorted(P, key=lambda r: (r["half"], r[start])):
        b = H[r["half"]]["Ball"][:, 0]; a, z = int(r[start]), r[end]
        if z == z and int(z) - a >= 6: d = np.linalg.norm(np.diff(b[a:int(z) + 1], 2, axis=0), axis=1); F.append(d[1:-1])
        q = last.get(r["half"])
        if q is not None and 6 <= a - q <= 125: d = np.linalg.norm(np.diff(b[q:a + 1], 2, axis=0), axis=1); G.append(d[1:-1])
        if z == z: last[r["half"]] = int(z)
    f, g = (np.concatenate(k) for k in (F, G)); f, g = f[~np.isnan(f)], g[~np.isnan(g)]; return dict(data=name, flight_frames=len(f), flight_straight_2mm=(f < .002).mean(), flight_straight_10mm=(f < .01).mean(), flight_median_second_difference_mm=1000 * np.median(f), between_frames=len(g), between_straight_2mm=(g < .002).mean(), between_straight_10mm=(g < .01).mean(), between_median_second_difference_mm=1000 * np.median(g))


if __name__ == "__main__":
    protocol(); A, B, C_ = [], [], []
    for g in (1, 2, 3):
        m, D = X.read(f"{ME.D_}/game_{g}"); R, S = X.arrays(D["tracking"], D["players"]); q = D["passes"]; f0 = q.period.map({h: r["first"] for h, r in R.items()}); P = pd.DataFrame(dict(half=q.period, side=q.side.str.capitalize(), passer=[S[s].index(p) for s, p in zip(q.side, q.passer_id)], receiver=[S[s].index(p) for s, p in zip(q.side, q.receiver_id)], provider=q.frame - f0, own=q.frame_own_sync - f0, end=q.end_frame - f0, ex=q.event_x, ey=q.event_y)).to_dict("records"); n = f"Metrica {g}"
        for a in ("provider", "own"): A += [r | dict(anchor=a) for r in profile(n, P, R, a)]
        B.append(straightness(n, P, R, "provider", "end")); d = np.array([np.linalg.norm(R[r["half"]]["Ball"][r["provider"], 0] - [r["ex"], r["ey"]]) for r in P]); k = np.array([np.linalg.norm(R[r["half"]]["Ball"][r["provider"], 0] - R[r["half"]][r["side"]][r["provider"], r["passer"]]) for r in P]); C_.append(dict(data=n, passes=len(P), ball_missing_at_event=np.isnan(d).mean(), median_ball_to_event_m=np.nanmedian(d), ball_to_event_below_1m=np.nanmean(d < 1), median_ball_to_passer_m=np.nanmedian(k), ball_to_passer_below_1m=np.nanmean(k < 1), median_ball_to_receiver_at_end_m=np.nanmedian([np.linalg.norm(R[r["half"]]["Ball"][min(int(r["end"]), len(R[r["half"]]["Ball"]) - 1), 0] - R[r["half"]][r["side"]][min(int(r["end"]), len(R[r["half"]]["Ball"]) - 1), r["receiver"]]) for r in P])))
    D = ET.groups(pd.read_csv(f"{RES}/elastic/matched_passes.csv"))
    for m in ET.M3:
        raw = PP.load_raw(m); H = {h: {k: raw[h][k] for k in ("Home", "Away", "Ball")} for h in PP.HALVES}; q = D[D.match_id == m]; P = pd.DataFrame(dict(half=q.half, side=q.team_slot, passer=q.passer_slot, receiver=q.recipient_slot, reference=q.ref_frame, own=q.sync_frame, databallpy=q.dbp_frame, end=q.receive_frame, ex=q.ev_x, ey=q.ev_y)).to_dict("records")
        for a in ("reference", "own", "databallpy"): A += [r | dict(anchor=a) for r in profile(m, P, H, a)]
        B.append(straightness(m, P, H, "reference", "end")); at = lambda r, f, s, j: np.linalg.norm(H[r["half"]]["Ball"][int(f), 0] - H[r["half"]][s][int(f), j]); d = np.array([np.linalg.norm(H[r["half"]]["Ball"][int(r["reference"]), 0] - [r["ex"], r["ey"]]) for r in P]); k = np.array([at(r, r["reference"], r["side"], r["passer"]) for r in P]); C_.append(dict(data=m, passes=len(P), ball_missing_at_event=np.isnan(d).mean(), median_ball_to_event_m=np.nanmedian(d), ball_to_event_below_1m=np.nanmean(d < 1), median_ball_to_passer_m=np.nanmedian(k), ball_to_passer_below_1m=np.nanmean(k < 1), median_ball_to_receiver_at_end_m=np.nanmedian([at(r, r["end"], r["side"], r["receiver"]) for r in P if r["end"] == r["end"]])))
    A = pd.DataFrame(A); write("ball_profiles.csv", A); Q = pd.DataFrame(C_).merge(pd.DataFrame(B), on="data"); write("ball_reconstruction_check.csv", Q); print(Q.set_index("data").T.round(3).to_string()); A["group"] = np.where(A.data.str.startswith("Metrica"), "Metrica", "Bundesliga"); print(A[A.frame_from_event.isin([-30, -20, -10, -5, -4, -3, -2, -1, 0, 1, 2, 3, 5, 10])].groupby(["group", "anchor", "frame_from_event"])[["direction_nine", "direction_raw", "nearest", "median_speed_raw", "median_ball_to_passer_m"]].mean().round(3).to_string())
