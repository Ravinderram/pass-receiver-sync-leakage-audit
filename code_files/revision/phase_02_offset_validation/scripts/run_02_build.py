"""Builds the cutoff snapshots for one match and checks them against the Phase 1 tensors."""
import time
from p2core import *
m = sys.argv[1]; t0 = time.time(); T = pd.read_csv(f"{RES}/pass_table.csv", dtype={"event_id": str}); T = T[T.match_id == m]; raw = PP.load_raw(m); raw.pop("_match")
D = T[T.dbp_frame.notna()].copy(); D["dbp_frame"] = D.dbp_frame.astype(int)
jobs = [("causal9", FINE + BACKG, "sync_frame", T), ("causal9", FINE, "dbp_frame", D), ("raw_backward", PRIMARY, "dbp_frame", D)] + [(f"causal{w}", PRIMARY, "sync_frame", T) for w in (5, 7, 11, 13, 15)] + [("raw_backward", PRIMARY, "sync_frame", T), ("cutoff_aware", PRIMARY, "sync_frame", T)]
for meth, leads, anchor, t in jobs:
    s = snapshots_cutoff_aware(raw, t, leads, anchor) if meth == "cutoff_aware" else snapshots(raw, t, meth, leads, anchor)
    save_snap(s, meth, leads, anchor, m, t.pass_id)
worst = 0.0; n = 0                                     # Phase 1 corrected tensors, last step, must be identical
for meth, mode in (("causal9", "causal"), ("cutoff_aware", "cutoff_aware")):
    for l in PRIMARY:
        a, b = load_snap(meth, l, "sync_frame", m), PP.load_cache(mode, l / FPS, m); ok = a["status"] == "ok"
        assert np.array_equal(T.pass_row.to_numpy()[ok], b["pass_row"]) and np.array_equal(a["y"][ok], b["y"]) and np.array_equal(a["slots"][ok], b["mate_slots"]); X = b["X"][:, -1]
        for k, v in (("passer", X[:, 0, :2]), ("passer_v", X[:, 0, 2:4]), ("ball", X[:, -1, :2]), ("ball_v", X[:, -1, 2:4])): worst = max(worst, np.abs(a[k][ok] - v).max())
        worst = max(worst, np.abs(np.nan_to_num(a["mates"][ok]) - X[:, 1:11, :2]).max()); n += ok.sum()
print(m, len(T), "compared", n, "max difference to Phase 1", worst, round(time.time() - t0), "s")
