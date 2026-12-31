"""Configurable preprocessing for the revision.

    preprocessing_mode = "original"      what the submitted paper used
    preprocessing_mode = "causal"        corrected, RECOMMENDED for Phase 2
    preprocessing_mode = "cutoff_aware"  corrected, alternative kept for comparison

original
    1 Hz third-order Butterworth run forward and backward over the whole half,
    central-difference velocity, window step5 (-37..-1 frames from the cutoff),
    line-up read at the anchor frame, pitch side from the whole half.
causal
    Position and velocity at frame t are the value and the slope at t of a
    quadratic fitted by least squares to the last CAUSAL_WINDOW raw frames
    (t-8 ... t). Nothing after t is read, for any t.
cutoff_aware
    The original filter and velocity formula, but the raw data are cut at the
    prediction cutoff BEFORE filtering. Frames inside the window still use later
    frames inside the window; nothing after the cutoff is read.

Both corrected modes also (i) end the window exactly AT the cutoff (-36..0),
(ii) read the line-up at the cutoff, not at the anchor, and (iii) take the
attacking side from goalkeeper positions up to the cutoff only.

The model architecture and the 11 features are unchanged: the feature code
itself (step5_dataset.add_space_features) is the original function.
"""
import hashlib
import json

from audit_core import *

MODES = ("original", "causal", "cutoff_aware")
CAUSAL_WINDOW = 9                                    # frames, 0.36 s
CAUSAL_POLY = 2
OFFSETS_ORIGINAL = np.arange(-BACK, 1, C.STRIDE)     # -37 ... -1
OFFSETS_CORRECTED = np.arange(-(C.N_STEPS - 1) * C.STRIDE, 1, C.STRIDE)   # -36 ... 0


def mode_config(mode, lead_s):
    """Everything that defines a cached tensor. Its hash names the cache folder."""
    if mode not in MODES:
        raise ValueError(f"preprocessing_mode must be one of {MODES}, not {mode!r}")
    base = {"preprocessing_mode": mode, "lead_s": round(float(lead_s), 4),
            "anchor": "sync_frame", "stride": C.STRIDE, "fps": FPS, "version": 1}
    if mode == "causal":
        base.update(filter="trailing least-squares polynomial", window=CAUSAL_WINDOW,
                    poly=CAUSAL_POLY, velocity="slope of the same fit")
    else:
        base.update(filter="butterworth filtfilt", order=C.FILTER_ORDER,
                    cutoff_hz=C.FILTER_CUTOFF_HZ, velocity="central difference",
                    filter_input="whole half" if mode == "original" else "frames <= cutoff")
    base.update(offsets=(OFFSETS_ORIGINAL if mode == "original" else OFFSETS_CORRECTED).tolist(),
                lineup_at="anchor" if mode == "original" else "cutoff",
                side_from="whole half" if mode == "original" else "frames <= cutoff")
    return base


def config_id(mode, lead_s):
    s = json.dumps(mode_config(mode, lead_s), sort_keys=True)
    return f"{mode}_{hashlib.sha256(s.encode()).hexdigest()[:10]}"


def cache_path(mode, lead_s, match_id):
    return os.path.join(CACHE, config_id(mode, lead_s), f"{match_id}.npz")


def save_cache(mode, lead_s, match_id, **arrays):
    p = cache_path(mode, lead_s, match_id)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(os.path.join(os.path.dirname(p), "config.json"), "w") as fh:
        json.dump(mode_config(mode, lead_s), fh, indent=1)
    np.savez(p, config_id=np.array(config_id(mode, lead_s)), **arrays)


def load_cache(mode, lead_s, match_id):
    """Refuses a file whose stored id does not match the requested configuration."""
    with np.load(cache_path(mode, lead_s, match_id), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if str(d["config_id"]) != config_id(mode, lead_s):
        raise RuntimeError("cached tensor belongs to another preprocessing configuration")
    return d


# ------------------------------------------------------------------ smoothing
def smooth(raw, mode, keys=("Home", "Away", "Ball")):
    """{key: (position, velocity)} for whatever stretch of raw data is given.
    For cutoff_aware the CALLER must already have cut raw at the cutoff."""
    out = {}
    for k in keys:
        if mode == "causal":
            p, v = pos_vel_causal_poly(raw[k], CAUSAL_WINDOW, CAUSAL_POLY)
        else:
            p = filter_original(raw[k])
            v = velocity_original(p)
        out[k] = (p.astype(np.float32), v.astype(np.float32))
    return out


# ------------------------------------------------------------- window builder
def build_window(clean, sign, passer, recipient, mine, theirs, cutoff, lineup_frame, offsets):
    """One (13, 23, 11) sample. Returns (X, y, mates, status); X is None if skipped.

    Same object order, flags, rotation, exclusions and derived features as
    step5_dataset.build_arrays. With the original settings the output is
    bit-identical to step5 (tests/test_correction.py).
    """
    frames = cutoff + offsets
    if frames[0] < 0:
        return None, -1, None, "early"
    pm, vm = clean[mine]; po, vo = clean[theirs]; pb, vb = clean["Ball"]
    mates = np.where(~np.isnan(pm[lineup_frame, :, 0]))[0]
    opps = np.where(~np.isnan(po[lineup_frame, :, 0]))[0]
    mates = mates[mates != passer]
    if not (C.MIN_TEAMMATES <= len(mates) <= C.N_TEAMMATES and C.MIN_OPPONENTS <= len(opps) <= C.N_OPPONENTS):
        return None, -1, mates, "not_11v11"
    # the recipient is used here for the label and for eligibility only
    if recipient not in mates:
        return None, -1, mates, "recipient_off"
    X = np.zeros((len(offsets), C.N_OBJECTS, C.N_FEATURES), np.float32)

    def fill(idx, p, v, slot, flags):
        X[:, idx, 0:2] = p[frames, slot] * sign
        X[:, idx, 2:4] = v[frames, slot] * sign
        X[:, idx, 4:8] = flags
        X[:, idx, C.IDX_PRESENT] = 1.0
    fill(0, pm, vm, passer, [0, 0, 0, 1])
    for k, s in enumerate(mates):
        fill(1 + k, pm, vm, s, [1, 0, 0, 0])
    for k, s in enumerate(opps):
        fill(1 + C.N_TEAMMATES + k, po, vo, s, [0, 1, 0, 0])
    fill(C.N_OBJECTS - 1, pb, vb, 0, [0, 0, 1, 0])
    if C.USE_SPACE_FEATURES:
        S5.add_space_features(X)
    if np.isnan(X[:, X[0, :, C.IDX_PRESENT] > 0]).any():
        return None, -1, mates, "nan_window"
    return X, int(np.where(mates == recipient)[0][0]), mates, "ok"


def sample(ps, lead_s, mode, clean=None, raw=None, anchor=None):
    """Sample for one PassSlice. `raw` overrides the slice's raw data (perturbation
    tests); `clean` passes an already smoothed slice (causal and original only)."""
    raw = ps.raw if raw is None else raw
    f = ps.fl if anchor is None else anchor
    cut = f - lead_frames(lead_s)
    p, r = int(ps.row["passer_slot"]), int(ps.row["recipient_slot"])
    if mode == "original":
        clean = smooth(raw, mode) if clean is None else clean
        return build_window(clean, ps.sign[ps.mine], p, r, ps.mine, ps.theirs, cut, f, OFFSETS_ORIGINAL)
    if cut + OFFSETS_CORRECTED[0] < 0:
        return None, -1, None, "early"
    if mode == "cutoff_aware":
        clean = smooth({k: raw[k][:cut + 1] for k in raw}, mode)
    elif clean is None:
        clean = smooth(raw, mode)
    return build_window(clean, ps.sign_at(cut)[ps.mine], p, r, ps.mine, ps.theirs, cut, cut, OFFSETS_CORRECTED)
