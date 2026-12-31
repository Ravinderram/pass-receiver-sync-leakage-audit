"""The paper's kick-proxy rule (step27, unchanged) on filtered and on unfiltered ball data."""
from preprocessing import *
import step27_kick_proxy as K27
mid = sys.argv[1]
raw = load_raw(mid); ev = raw.pop("_match")["events"]; p = load_passes(mid); rows = []
use = set(np.load(f"{C.WORK}/dataset_{mid}.npz", allow_pickle=True)["pass_row"].tolist())
e = pd.concat([ev[h][t].events.assign(h=h) for h in ev for t in ev[h]]); k = ["h", "eID", "timestamp", "pID", "at_x", "at_y", "gameclock"]
u = e.astype({c: str for c in k}).drop_duplicates(k)
print(mid, "events", len(e), "distinct", len(u), "distinct deletes", int((u.eID == "Delete").sum()))
for h in HALVES:
    R = raw[h]; src = {"original filter": {n: (filter_original(R[n]),) for n in ("Home", "Away", "Ball")}, "raw, central difference": {n: (R[n],) for n in ("Home", "Away", "Ball")}}
    vel = {"original filter": velocity_original(src["original filter"]["Ball"][0]), "raw, central difference": velocity_original(R["Ball"])}
    src["causal quadratic"] = {n: pos_vel_causal_poly(R[n], 9, 2) for n in ("Home", "Away", "Ball")}; vel["causal quadratic"] = src["causal quadratic"]["Ball"][1]
    for s in ("Home", "Away"):
        q = p[(p.half == h) & (p.team_slot == s)]
        for nm in src:
            o, pk, gap = K27.proxy_for_half(src[nm]["Ball"][0], np.nan_to_num(vel[nm]), src[nm][s][0], q.sync_frame.to_numpy(int), q.passer_slot.to_numpy(int))
            rows.append(pd.DataFrame(dict(match=mid, pass_row=q.index, usable=[i in use for i in q.index], data=nm, offset_frames=o - q.sync_frame.to_numpy(int))))
pd.concat(rows).to_csv(f"{DATA}/tests/proxy_{mid}.csv.gz", index=False)
