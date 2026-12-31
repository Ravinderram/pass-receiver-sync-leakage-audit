"""Rebuild the causal tensors of one match with the final code and compare them with the
cached ones; also records which passes are lost or gained against the original mode."""
from preprocessing import *
mid = sys.argv[1]
raw = load_raw(mid); raw.pop("_match"); P_ = load_passes(mid)
cl = {h: smooth({k: raw[h][k] for k in ("Home", "Away", "Ball")}, "causal") for h in HALVES}
rows = []
for l in LEADS:
    z = load_cache("causal", l, mid); pos = {r: i for i, r in enumerate(z["pass_row"])}; n = 0; mx = 0.0; bad = 0
    for row, r in P_.iterrows():
        H = raw[r.half]; c = int(r.sync_frame) - lead_frames(l)
        if c < 36: continue
        s = float(H["sign_past"][c]) * (1 if r.team_slot == "Home" else -1)
        X, y, m, st = build_window(cl[r.half], s, int(r.passer_slot), int(r.recipient_slot), r.team_slot, "Away" if r.team_slot == "Home" else "Home", c, c, OFFSETS_CORRECTED)
        if X is None: bad += row in pos; continue
        n += 1
        if row not in pos: bad += 1; continue
        mx = max(mx, float(np.abs(X - z["X"][pos[row]]).max())); bad += y != z["y"][pos[row]]
    rows.append(dict(match=mid, lead_s=l, rebuilt=n, cached=len(pos), mismatches=bad, max_abs_difference=mx))
d = pd.DataFrame(rows); d.to_csv(f"{DATA}/tests/cache_check_{mid}.csv", index=False); print(d.to_string())
