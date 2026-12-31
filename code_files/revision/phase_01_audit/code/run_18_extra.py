"""Per-match consistency of the corrected probe, filter overshoot, repeated tensors."""
from preprocessing import *
rd = lambda n: pd.concat([pd.read_csv(f"{DATA}/tests/{n}_{m}.csv.gz", low_memory=False) for m in C.MATCHES], ignore_index=True)
p = rd("probes"); g = p.groupby(["mode", "lead_s", "match"])[["ball_dir", "nearest"]].mean(); g["excess"] = g.ball_dir - g.nearest
t = g.reset_index(); t.to_csv(f"{DATA}/probe_by_match.csv", index=False)
print((100 * t[t["mode"].isin(["original", "causal"])].pivot_table(index=["mode", "lead_s"], columns="match", values="excess")).round(1).to_string())
c = pd.read_csv(f"{DATA}/databallpy_causal_probe.csv"); d = pd.concat([pd.read_csv(f"{DATA}/databallpy/causal_probe_{m}.csv.gz") for m in C.MATCHES])
q = d[(d.frames_before == 0) & (d.velocity_rule == "raw backward difference")].groupby("match")[["hit", "nearest_hit"]].mean(); print((100 * (q.hit - q.nearest_hit)).round(1).to_dict())
# the corrected rule at DataBallPy's frame, so that both synchronisers are compared alike
for f, v0 in ((15.0, 0.0),):
    T, K = 400, 200; x = np.zeros((T, 1, 2)); x[K + 1:, 0, 0] = f * np.arange(1, T - K) / FPS
    v = pos_vel_causal_poly(x, 9, 2)[1][:, 0, 0]; o = velocity_original(filter_original(x))[:, 0, 0]
    print("corrected: peak", np.nanmax(v), "at +", (np.nanargmax(v) - K) * 40, "ms; within 10% of the true speed from +", (np.where(np.abs(v - f) > .1 * f)[0].max() + 1 - K) * 40, "ms; original peak", o.max())
seen = {}; same = []
for m in C.MATCHES:
    z = np.load(f"{C.WORK}/dataset_{m}.npz", allow_pickle=True)
    for X, y, r in zip(z["X"], z["y"], z["pass_row"]):
        k = X.tobytes()
        if k in seen: same.append((m, seen[k][1], int(r), seen[k][0] == y))
        seen[k] = (y, int(r))
print("identical tensors", same)
a = pd.concat([pd.read_csv(f"{DATA}/tests/proxy_{m}.csv.gz") for m in C.MATCHES]); print(a[a.data == "original filter"].offset_frames.count(), "defined over 4,230")
print(pd.read_csv(f"{DATA}/inference_pooled.csv").round(4).to_string())
b = rd("detail"); b = b[(b["mode"] == "original") & b.test.str.startswith("B")]; print(b.groupby("lead_s")[["last_ball_velocity", "last_player_velocity", "last_ball_position", "last_player_position"]].median().round(3))
s = pd.read_csv(f"{DATA}/agg_perturb.csv"); 
