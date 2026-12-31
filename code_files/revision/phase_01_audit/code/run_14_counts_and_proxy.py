"""Table 2 event counts from the parsed files, and a synthetic check of the direction
of the filter bias in the kick proxy (step27)."""
from preprocessing import *
rows = []
for m in C.MATCHES:
    with open(f"{C.WORK}/{m}_parsed.pkl", "rb") as fh: ev = pickle.load(fh)["events"]
    e = pd.concat([ev[h][t].events for h in ev for t in ev[h]])
    i = e.eID.astype(str); p = i.str.contains("Play_Pass|Play_Cross")
    rows.append(dict(match=m, events=len(e), delete=int((i == "Delete").sum()), open_play=int(i.isin(["Play_Pass", "Play_Cross"]).sum()), set_piece_pass_like=int((p & ~i.isin(["Play_Pass", "Play_Cross"])).sum())))
d = pd.DataFrame(rows); d.loc[len(d)] = ["ALL"] + d.iloc[:, 1:].sum().tolist(); d.to_csv(f"{DATA}/event_counts_recomputed.csv", index=False); print(d.to_string())
import step27_kick_proxy as K27
out = []
for speed in (8.0, 15.0, 25.0):
    for v0 in (0.0, 3.0):
        T, K = 1200, 600; t = np.arange(T); x = np.zeros((T, 1, 2)); x[:, 0, 0] = v0 * (t - K) / FPS; a = t > K
        x[a, 0, 0] = speed * (t[a] - K) / FPS; stop = t > K + 25; x[stop, 0, 0] = x[K + 25, 0, 0]       # one-second pass
        pl = x.copy(); pl[K:, 0] = pl[K, 0]
        row = dict(pass_speed=speed, dribble_speed=v0, true_kick_frame=0)
        for nm, (bp, bv) in {"original filter": (filter_original(x), velocity_original(filter_original(x))), "no filter": (x, velocity_backward(x))}.items():
            q = K27.proxy_for_half(bp, np.nan_to_num(bv), np.repeat(pl, 1, 1), [K + 5], [0]); row[f"onset_minus_kick_frames, {nm}"] = q[0][0] - K
        out.append(row)
d = pd.DataFrame(out); d.to_csv(f"{DATA}/kick_proxy_bias.csv", index=False); print(C.KICK_PROXY); print(d.to_string())
