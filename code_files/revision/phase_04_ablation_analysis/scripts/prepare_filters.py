"""Tensors and pretraining windows for the four other filters. Usage: prepare_filters.py MATCH, then prepare_filters.py --index"""
from p4core import *
sys.path[:0] = [f"{P2}/scripts"]
import p2core as K2
PP, C = K2.PP, K2.C; FR = {o: round(o * 25) for o in OFFSETS}


def save(f, **a): b = io.BytesIO(); np.savez_compressed(b, **a); atomic(f, b.getvalue())
def smoothed(raw, h, filt): return {k: K2.smooth(raw[h][k], filt) for k in ("Home", "Away", "Ball")}
def cut_clean(raw, h, cut):
    """The cutoff-aware filter on raw data up to and including the cutoff. 500 earlier frames, as in Phase 1. Returns arrays and the position of the cutoff."""
    lo = max(0, cut - 36 - PP.PAD); d = {k: raw[h][k][lo:cut + 1] for k in ("Home", "Away", "Ball")}
    try: return PP.smooth(d, "cutoff_aware"), cut - lo
    except ValueError: return PP.smooth({k: without_12(v) for k, v in d.items()}, "cutoff_aware"), cut - lo
def without_12(a):
    """filtfilt refuses a stretch of exactly 12 frames. Such a stretch is shorter than the 37 frames of a window, so no eligible window can contain it; it is blanked. The line-up is compared with Phase 3 afterwards."""
    from audit_core import _segments
    a = a.copy()
    for i in range(a.shape[1]):
        for p, q in _segments(a[:, i, 0]):
            if q - p == PP.MIN_SEG: a[p:q, i] = np.nan
    return a


def tensors(raw, match, filt, offset):
    d = K3.match_arrays(match, offset); K3.match_arrays(match, offset); t = K3._seen["table"].loc[match].loc[d["pass_row"]]; sm = {} if filt == "cutoff_aware" else {h: smoothed(raw, h, filt) for h in PP.HALVES}; X = np.zeros_like(d["X"])
    for i, r in enumerate(t.to_dict("records")):
        h, mine = r["half"], r["team_slot"]; cut = int(r["sync_frame"]) - FR[offset]; sg = float(raw[h]["sign_past"][cut]) * (1 if mine == "Home" else -1); cl, at = cut_clean(raw, h, cut) if filt == "cutoff_aware" else (sm[h], cut); x, y, mates, st = PP.build_window(cl, sg, int(r["passer_slot"]), int(r["recipient_slot"]), mine, "Away" if mine == "Home" else "Home", at, at, PP.OFFSETS_CORRECTED)
        assert st == "ok" and y == d["y"][i] and (mates == d["mate_slots"][i][:len(mates)]).all(), (match, filt, offset, i, st); X[i] = x
    assert np.array_equal(X[..., 4:9], d["X"][..., 4:9]), "roles or line-up differ from Phase 3"
    return d, X


def windows(raw, match, filt):
    """The Phase 3 windows again (same frames, roles and players), with inputs from another filter. Targets stay the 9-frame displacement: they are labels, not inputs."""
    import types; C_ = K3.PR["pretraining"]; base = np.load(f"{P3}/cache/pretrain_windows_{match}.npz"); w = {k: base[k] for k in base.files}; keep = w["draw"][:, 1] < C_["windows_requested"] // 5 // 2; w = {k: v[keep] if v.ndim else v for k, v in w.items()}; ref = {h: PP.smooth(raw[h], "causal") for h in PP.HALVES}; sm = {} if filt == "cutoff_aware" else {h: smoothed(raw, h, filt) for h in PP.HALVES}; X, ok = np.zeros_like(w["X"]), np.zeros(len(w["X"]), bool)
    for i, (hi, _, t) in enumerate(w["draw"]):
        h = PP.HALVES[hi]; s = ref[h]; b = s["Ball"][0][t, 0]; dist = {k: np.linalg.norm(s[k][0][t] - b, axis=1) for k in ("Home", "Away")}; near = {k: np.nanmin(v) if np.isfinite(v).any() else np.inf for k, v in dist.items()}; mine = "Home" if near["Home"] <= near["Away"] else "Away"; theirs = "Away" if mine == "Home" else "Home"; on = int(np.nanargmin(dist[mine])); mates = np.where(~np.isnan(s[mine][0][t, :, 0]))[0]; mates = mates[mates != on]; sg = raw[h]["sign_past"][t] * (1 if mine == "Home" else -1)
        cl, at = cut_clean(raw, h, t) if filt == "cutoff_aware" else (sm[h], t); x, _, _, st = PP.build_window(cl, sg, on, mates[0], mine, theirs, at, at, PP.OFFSETS_CORRECTED)
        if st == "ok" and (x[-1, :, PRESENT] == w["X"][i][-1, :, PRESENT]).all(): X[i], ok[i] = x, True
    cfg = config_hash(dict(tag=TAG, match=match, filter=filt, base=str(w["config"]), version=1)); return dict(X=X[ok], Y=w["Y"][ok], draw=w["draw"][ok], config=np.array(cfg), dropped=np.array(int((~ok).sum()))), w["X"][ok]


if __name__ == "__main__":
    if sys.argv[1] == "--index":
        I = {f: {f"{o:.1f}": {m: dict(file=(p := f"cache/{f}/off{o:.1f}/{m}.npz"), sha256=sha(f"{ROOT}/{p}")) for m in MATCHES} for o in OFFSETS} for f in FILTERS}; dump(f"{CONF}/filter_tensors.json", I); dump(f"{CONF}/filter_windows.json", {f: {m: sha(f"{CACHE}/pretrain_windows_{f}_{m}.npz") for m in MATCHES} for f in FILTERS}); print("indexed"); sys.exit()
    m = sys.argv[1]; raw = PP.load_raw(m); raw.pop("_match"); t0 = time.time(); R = []
    for o in (0.0, 0.4): d, X = tensors(raw, m, "causal9", o); assert np.array_equal(X, d["X"]), "the builder does not reproduce the Phase 3 tensor"
    w, old = windows(raw, m, "causal9"); assert np.array_equal(w["X"], old) and w["dropped"] == 0, "the builder does not reproduce the Phase 3 windows"
    for f in FILTERS:
        for o in OFFSETS:
            d, X = tensors(raw, m, f, o); save(f"{CACHE}/{f}/off{o:.1f}/{m}.npz", X=X, y=d["y"], mate_slots=d["mate_slots"], pass_id=d["pass_id"].astype("U"), filter=np.array(f))
            if f == "cutoff_aware":                              # must be the tensor that Phase 1 saved
                q = [g for g in os.listdir(f"{P1}/cache") if g.startswith("cutoff_aware_") and load(f"{P1}/cache/{g}/config.json")["lead_s"] == o][0]
                with np.load(f"{P1}/cache/{q}/{m}.npz") as z: a = dict(zip(z["pass_row"].tolist(), z["X"])); assert max(np.abs(a[r] - x).max() for r, x in zip(d["pass_row"].tolist(), X)) < 1e-4
        w, old = windows(raw, m, f); save(f"{CACHE}/pretrain_windows_{f}_{m}.npz", **w); R.append(dict(match=m, filter=f, windows=len(w["X"]), dropped=int(w["dropped"]), mean_abs_input_change=float(np.abs(w["X"] - old).mean())))
    dump(f"{LOGS}/filters_{m}.json", R); print(m, round(time.time() - t0), "s", R)
