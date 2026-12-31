"""Step 8: recompute every disputed number from the raw coordinates and show which
combination of data (raw / filtered), frame and averaging produces the printed one.
    python run_07_metrics.py match <id>   per-pass quantities for one match
    python run_07_metrics.py table        the reconciliation table"""
from run_04_databallpy import *

MODE = sys.argv[1]
out = f"{DATA}/metrics"; os.makedirs(out, exist_ok=True)
FR = {"emitted frame f": 0, "f-1 (last window frame at 0.0 s)": 1, "f-10 (exactly 0.4 s)": 10, "f-11 (last window frame at 0.4 s)": 11}

if MODE == "match":
    mid = sys.argv[2]
    raw = load_raw(mid); raw.pop("_match")
    p = load_passes(mid)
    use = set(np.load(f"{C.WORK}/dataset_{mid}.npz", allow_pickle=True)["pass_row"].tolist())
    import json
    g = saved(mid); td = g.tracking_data
    m = pd.read_csv(f"{DATA}/databallpy/merged_{mid}.csv.gz", dtype=str)
    rows = []
    for h in HALVES:
        rb = raw[h]["Ball"]; fb = filter_original(rb); vb = velocity_original(fb)[:, 0]; vr = velocity_original(rb)[:, 0]
        vf = np.full_like(vr, np.nan); vf[:-1] = (rb[1:, 0] - rb[:-1, 0]) * FPS
        P_ = {k: raw[h][k] for k in ("Home", "Away")}; F_ = {k: filter_original(P_[k]) for k in P_}
        for i, r in p[p.half == h].iterrows():
            f = int(r.sync_frame); T, s, rc = r.team_slot, int(r.passer_slot), int(r.recipient_slot) if pd.notna(r.recipient_slot) else -1
            for nm, d in FR.items():
                t = f - d
                if t < 1: continue
                q = dict(match=mid, pass_row=i, frame=nm, usable=i in use, dist_after=r.dist_after, dist_before=r.dist_before, saved_ball_to_passer=r.ball_to_passer,
                         gap_raw=np.linalg.norm(rb[t, 0] - P_[T][t, s]), gap_filt=np.linalg.norm(fb[t, 0] - F_[T][t, s]),
                         speed_raw_central=np.linalg.norm(vr[t]), speed_raw_forward=np.linalg.norm(vf[t]), speed_filt=np.linalg.norm(vb[t]))
                mates = np.where(np.isfinite(F_[T][f, :, 0]))[0]; mates = mates[mates != s]
                for tag, bp, bv, pl in (("filt", fb[t, 0], vb[t], F_[T][t]), ("raw_forward", rb[t, 0], vf[t], P_[T][t])):
                    to = pl[mates] - bp; c = (to @ bv) / (np.linalg.norm(to, axis=1) + 1e-9)
                    q[f"probe_{tag}"] = bool(rc in mates and mates[int(np.nanargmax(c))] == rc) if np.isfinite(c).any() else False
                rows.append(q)
    pd.DataFrame(rows).to_csv(f"{out}/ours_{mid}.csv.gz", index=False)
    # DataBallPy: raw (as published) and through the paper's filter, at ITS frames
    import step20_databallpy as S20
    ball = td[["ball_x", "ball_y"]].to_numpy(float)
    idx = {int(f): i for i, f in enumerate(td["frame"])}
    fr = td["frame"].to_numpy(); brk = np.r_[0, np.where(np.diff(fr) != 1)[0] + 1, len(fr)]
    fball = np.concatenate([filter_original(ball[a:b, None])[:, 0] for a, b in zip(brk[:-1], brk[1:])])
    vball = np.concatenate([velocity_original(fball[a:b, None])[:, 0] for a, b in zip(brk[:-1], brk[1:])])
    cols = {}
    rows = []
    for _, e in m.iterrows():
        i = idx.get(int(float(e.frame)))
        c = S20.to_column(g, e.player_id)
        if i is None or c is None or i + 1 >= len(td): continue
        if c not in cols:
            a = td[[f"{c}_x", f"{c}_y"]].to_numpy(float)
            cols[c] = (a, np.concatenate([filter_original(a[u:v, None])[:, 0] for u, v in zip(brk[:-1], brk[1:])]))
        a, fa = cols[c]
        rows.append(dict(match=mid, event_id=e.event_id, frame=int(float(e.frame)), gap_raw=np.linalg.norm(ball[i] - a[i]), gap_filt=np.linalg.norm(fball[i] - fa[i]),
                         speed_raw_forward=np.linalg.norm(ball[i + 1] - ball[i]) * FPS, speed_filt=np.linalg.norm(vball[i])))
    pd.DataFrame(rows).to_csv(f"{out}/databallpy_{mid}.csv.gz", index=False)
    print(mid, "done")
else:
    o = pd.concat([pd.read_csv(f"{out}/ours_{m}.csv.gz") for m in C.MATCHES]); d = pd.concat([pd.read_csv(f"{out}/databallpy_{m}.csv.gz") for m in C.MATCHES])
    col = ["gap_raw", "gap_filt", "speed_raw_central", "speed_raw_forward", "speed_filt", "dist_after"]
    R = []
    for nm in FR:
        for pop, q in (("4,230 synchronised passes", o), ("4,229 usable passes", o[o.usable]), ):
            q = q[q.frame == nm]
            for c in col:
                R.append(("ours", nm, pop, c, len(q), q[c].median(), q.groupby("match")[c].median().median(), q[c].mean()))
        q = o[(o.frame == nm) & o.usable]
        for c in ("probe_filt", "probe_raw_forward"):
            R.append(("ours", nm, "4,229 usable passes", c, len(q), np.nan, q.groupby("match")[c].mean().mean(), q[c].mean()))
    for c in ("gap_raw", "gap_filt", "speed_raw_forward", "speed_filt"):
        R.append(("DataBallPy", "its emitted frame", "joined passes with a mapped passer", c, len(d), d[c].median(), d.groupby("match")[c].median().median(), d[c].mean()))
    R = pd.DataFrame(R, columns=["pipeline", "frame", "population", "quantity", "n", "pooled_median", "median_or_mean_of_match_values", "pooled_mean"])
    R.to_csv(f"{DATA}/metric_combinations.csv", index=False)
    print(R.round(3).to_string())
    s = pd.concat([pd.read_csv(f"{DATA}/databallpy/summary_{m}.csv") for m in C.MATCHES]); w = pd.read_csv(f"{C.WORK}/databallpy_comparison.csv")
    j = s.merge(w[w.pipeline == "DataBallPy"], on="match")
    print("DataBallPy re-run vs saved, max abs difference:", {c: float((j[c + "_x"] - j[c + "_y"]).abs().max()) for c in ("n", "ball_direction_probe", "median_ball_speed", "median_ball_to_passer")})
    print(w.groupby("pipeline").apply(lambda q: pd.Series(dict(n=q.n.sum(), pooled_probe=(q.n * q.ball_direction_probe).sum() / q.n.sum(), mean_probe=q.ball_direction_probe.mean())), include_groups=False))
