"""Reproduce the canonical intermediate files from the parsed raw data, in memory.
Establishes that the code being audited is the code that made the paper's inputs."""
import sys
from audit_core import *
from floodlight.transforms.filter import butterworth_lowpass
import provenance as P

mid = sys.argv[1]
raw = load_raw(mid)
passes = load_passes()
rows, clean = [], {}
z = np.load(f"{C.WORK}/clean_{mid}.npz")
for h in HALVES:
    clean[f"{h}_sign_home"] = raw[h]["sign"]["Home"]; clean[f"{h}_sign_away"] = raw[h]["sign"]["Away"]
    rows.append((mid, f"{h} attack sign", abs(float(z[f"{h}_sign_home"]) - raw[h]["sign"]["Home"])))
    for k in ("Home", "Away", "Ball"):
        fl = common.coords(butterworth_lowpass(raw["_match"]["xy"][h][k], order=C.FILTER_ORDER, Wn=C.FILTER_CUTOFF_HZ))
        mine = filter_original(raw[h][k])
        assert (np.isnan(fl) == np.isnan(mine)).all()
        rows.append((mid, f"{h} {k} own filter vs floodlight", np.nanmax(np.abs(fl - mine))))
        p, v = fl.astype(np.float32), common.velocity(fl).astype(np.float32)
        clean[f"{h}_{k}_pos"], clean[f"{h}_{k}_vel"] = p, v
        for nm, a in (("pos", p), ("vel", v)):
            s = z[f"{h}_{k}_{nm}"]
            assert (np.isnan(s) == np.isnan(a)).all()
            rows.append((mid, f"{h} {k} {nm} vs saved clean file", np.nanmax(np.abs(s - a))))
a = S5.build_arrays(mid, passes, clean=clean, verbose=False)
d = np.load(f"{C.WORK}/dataset_{mid}.npz", allow_pickle=True)
rows.append((mid, "canonical tensor X vs saved dataset", np.abs(a["X"] - d["X"]).max()))
rows.append((mid, "labels y mismatches", int((a["y"] != d["y"]).sum())))
# re-run the ORIGINAL synchroniser for every pass
sub = passes[passes.match_id == mid]
bad = 0; dg = 0
for h in HALVES:
    s = sub[sub.half == h]; b = raw[h]["Ball"][:, 0]; bv = common.velocity(raw[h]["Ball"])[:, 0]
    ex, ey, nv = s.ev_x.values, s.ev_y.values, s.naive_frame.values
    shift, _ = S3.constant_offset(b, nv, ex, ey)
    for i, (_, r) in enumerate(s.iterrows()):
        st = int(np.clip(nv[i] + shift, 0, len(b) - 1))
        f = S3.refine_one(b, bv, st, raw[h][r.team_slot][:, int(r.passer_slot)], ex[i], ey[i])
        bad += f != r.sync_frame
    rows.append((mid, f"{h} constant shift (frames)", shift))
rows.append((mid, "sync frames that differ from saved", bad))
rows.append((mid, "raw ball NaN frames", int(sum(np.isnan(raw[h]["Ball"][:, 0, 0]).sum() for h in HALVES))))
pd.DataFrame(rows, columns=["match", "check", "value"]).to_csv(f"{DATA}/reproduce_{mid}.csv", index=False)
print(pd.DataFrame(rows).to_string())
if mid == "J03WMX":
    print("run id recomputed:", P.canonical_run_id())
