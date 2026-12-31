"""One match: future-frame tests for every filter, fold-local filter criterion, speed around the emitted frame."""
import time
import scipy.signal as sps
from p2core import *
from audit_core import _per_segment
m = sys.argv[1]; t0 = time.time(); raw = PP.load_raw(m); raw.pop("_match"); T = pd.read_csv(f"{RES}/pass_table.csv"); T = T[T.match_id == m]; rng = np.random.default_rng(PR_["random_seeds"]["perturbation"])
ALL = ("causal5", "causal7", "causal9", "causal11", "causal13", "causal15", "raw_backward", "cutoff_aware"); F = [k for k in FIELDS if k != "y"]; rows = []
def one(meth, mini, row, lead):
    f = snapshots_cutoff_aware if meth == "cutoff_aware" else None; d = pd.DataFrame([row]); return f(mini, d, [lead]) if f else snapshots(mini, d, meth, [lead])
for i in rng.choice(T.index, 15, replace=False):
    r = T.loc[i].to_dict(); f = int(r["sync_frame"]); H = raw[r["half"]]; lo = max(0, f - 200); hi = f + 80; r["sync_frame"] = f - lo; o = [h for h in HALVES if h != r["half"]][0]
    cutk = {k: H[k][lo:hi] for k in ("Home", "Away", "Ball")}; side = H["sign_past"][lo:hi]; stub = {k: v[:1] for k, v in cutk.items()} | {"sign_past": side[:1], "sign": H["sign"]}
    mk = lambda c, s: {r["half"]: dict(c) | {"sign_past": s, "sign": H["sign"]}, o: stub}
    for lead in PRIMARY:
        c = r["sync_frame"] - lead; late = c + 1
        noisy = {k: np.concatenate([v[:late], v[late:] + rng.normal(0, 3, v[late:].shape)]) for k, v in cutk.items()}; gone = {k: np.concatenate([v[:late], np.full_like(v[late:], np.nan)]) for k, v in cutk.items()}
        at = {k: v.copy() for k, v in cutk.items()}; at["Ball"][c] += 1.0; s2 = side.copy(); s2[late:] *= -1
        for meth in ALL:
            a = one(meth, mk(cutk, side), r, lead)
            if a["status"][0, 0] != "ok": continue
            for nm, z in (("noise after cutoff", noisy), ("later frames missing", gone), ("control: cutoff frame moved", at)):
                b = one(meth, mk(z, s2), r, lead); rows.append(dict(match_id=m, method=meth, lead=lead, test=nm, max_change=max(np.nanmax(np.abs(a[k].astype(float) - b[k])) if b["status"][0, 0] == "ok" else np.inf for k in F)))
pd.DataFrame(rows).to_csv(f"{RES}/filter_future_{m}.csv", index=False)
# player-velocity error against a 3 Hz zero-phase reference (signal criterion, no labels), at the primary cutoffs
b_, a_ = sps.butter(3, 3, fs=FPS); err = {k: [0, 0.0] for k in ALL[:6]}
for h in HALVES:
    f = T[T.half == h].sync_frame.to_numpy(int); idx = np.unique(np.concatenate([f - l for l in PRIMARY])); idx = idx[idx > 50]
    for k in ("Home", "Away"):
        ref = PP.common.velocity(_per_segment(raw[h][k], lambda z: sps.filtfilt(b_, a_, z, axis=0), PP.MIN_SEG))[idx]
        for meth in err:
            e = np.linalg.norm(smooth(raw[h][k], meth)[1][idx] - ref, axis=2).ravel(); e = e[np.isfinite(e)]; err[meth][0] += len(e); err[meth][1] += (e ** 2).sum()
pd.DataFrame([dict(match_id=m, method=k, n=v[0], sse=v[1]) for k, v in err.items()]).to_csv(f"{RES}/filter_criterion_{m}.csv", index=False)
P = []
for anchor in ("sync_frame", "dbp_frame"):
    for meth in ("causal7", "causal9", "causal13", "raw_backward"):
        for h in HALVES:
            sp = np.linalg.norm(smooth(raw[h]["Ball"], meth)[1][:, 0], axis=1); f = T[(T.half == h) & T[anchor].notna()][anchor].to_numpy(int)
            for k in range(-30, 26): i = f + k; i = i[(i >= 0) & (i < len(sp))]; P.append(dict(match_id=m, anchor=anchor, method=meth, k=k, half=h, speed=";".join(f"{v:.3f}" for v in sp[i])))
pd.DataFrame(P).to_csv(f"{RES}/speed_profile_{m}.csv.gz", index=False); print(m, len(rows), round(time.time() - t0), "s")
