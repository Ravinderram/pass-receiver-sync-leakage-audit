"""Shared machinery for the Phase 1 audit.

The ORIGINAL project modules (config, common, step3_sync, step5_dataset, probes,
experiment, provenance) are imported unmodified from the project root and called
as they are. Every function in them that writes a file is disabled below, so the
audit cannot overwrite an original output even by accident.

Raw data come from work/<match>_parsed.pkl, the parsed but UNFILTERED tracking
coordinates that the canonical run itself started from.
"""
import os
import pickle
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import scipy.signal as sps

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIT = os.path.dirname(HERE)
PROJECT = os.path.dirname(os.path.dirname(AUDIT))
if PROJECT not in sys.path:
    sys.path.append(PROJECT)

import config as C                                   # noqa: E402
C.WORK = os.path.join(PROJECT, "work")               # absolute, in memory only
import common                                        # noqa: E402


def _blocked(*a, **k):
    raise RuntimeError("the audit must not write original project outputs")


common.save_npz = _blocked
import step5_dataset as S5                           # noqa: E402
import step3_sync as S3                              # noqa: E402
import probes as PR                                  # noqa: E402
S5.save_npz = _blocked

DATA = os.path.join(AUDIT, "data")
CACHE = os.path.join(AUDIT, "cache")
FIGS = os.path.join(AUDIT, "figures")
LOGS = os.path.join(AUDIT, "logs")

FPS = C.FRAMERATE
LEADS = [0.0, 0.2, 0.4, 0.8, 1.2]
BACK = int(C.WINDOW_SECONDS * FPS)                   # 37, as in step5
# numerical tolerance: tensors are float32; at 52 m one ulp is 3.8e-6 m and the
# derived distances accumulate a few ulps, so 1e-4 (0.1 mm, 0.1 mm/s) is far above
# rounding and far below anything physical
TOL = 1e-4
PAD = 500                                            # frames; see test_slice_equivalence
HALVES = ("firstHalf", "secondHalf")
BA = sps.butter(C.FILTER_ORDER, C.FILTER_CUTOFF_HZ, btype="lowpass", output="ba", fs=FPS)
MIN_SEG = 3 * (C.FILTER_ORDER + 1)


def lead_frames(lead_s):
    return int(round(lead_s * FPS))                  # identical to step5


# ------------------------------------------------------------------ raw data
def load_raw(match_id):
    """{half: {Home, Away, Ball: (T, N, 2) float64, sign_home}} from the parsed pickle."""
    with open(os.path.join(C.WORK, f"{match_id}_parsed.pkl"), "rb") as fh:
        m = pickle.load(fh)
    out = {"_match": m}
    ts = m["teamsheets"]["Home"].teamsheet
    for h in HALVES:
        out[h] = {k: common.coords(m["xy"][h][k]).astype(np.float64)
                  for k in ("Home", "Away", "Ball")}
        s = common.attack_sign(m["xy"][h]["Home"], ts)
        out[h]["sign"] = {"Home": float(s), "Away": float(-s)}
        # the same rule applied to frames <= t only (0 where the keeper is not yet tracked)
        slot, _ = common.goalkeeper_slot(m["xy"][h]["Home"], ts)
        gx = out[h]["Home"][:, slot, 0]
        ok = ~np.isnan(gx)
        out[h]["sign_past"] = -np.sign(np.cumsum(np.where(ok, gx, 0.0)))
    return out


def load_passes(match_id=None):
    p = pd.read_csv(os.path.join(C.WORK, "passes_synced.csv"))
    return p if match_id is None else p[p.match_id == match_id]


# ------------------------------------------------------------------- filters
def _segments(col):
    ok = ~np.isnan(col)
    d = np.diff(np.r_[0, ok.astype(np.int8), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _per_segment(arr, fn, min_len):
    """Apply fn to every NaN-free stretch of every column of (T, N, 2)."""
    T = arr.shape[0]
    flat = arr.reshape(T, -1)
    out = np.full_like(flat, np.nan)
    nan = np.isnan(flat)
    full = ~nan.any(axis=0)
    if full.any() and T >= min_len:
        out[:, full] = fn(flat[:, full])
    elif full.any():
        out[:, full] = flat[:, full]
    for j in np.where(~full & ~nan.all(axis=0))[0]:
        for a, b in _segments(flat[:, j]):
            seg = flat[a:b, j:j + 1]
            out[a:b, j:j + 1] = fn(seg) if b - a >= min_len else seg
    return out.reshape(arr.shape)


def filter_original(arr):
    """What step4 does: floodlight butterworth_lowpass(order 3, 1 Hz), i.e.
    scipy butter + filtfilt per NaN-free stretch; short stretches unfiltered.
    Verified identical to floodlight in tests/test_original_equivalence.py."""
    return _per_segment(arr, lambda x: sps.filtfilt(BA[0], BA[1], x, axis=0), MIN_SEG)


def filter_causal_butter(arr, fc):
    """One-pass (causal) Butterworth of the same order, initialised at the first sample."""
    b, a = sps.butter(C.FILTER_ORDER, fc, btype="lowpass", output="ba", fs=FPS)
    zi = sps.lfilter_zi(b, a)

    def fn(x):
        return sps.lfilter(b, a, x, axis=0, zi=zi[:, None] * x[:1])[0]
    return _per_segment(arr, fn, 2)


def _sg_end(n, poly, deriv):
    """Weights (oldest..newest) of the least-squares polynomial through the last n
    samples, evaluated at the NEWEST sample. deriv=1 gives units per second."""
    t = (np.arange(n) - (n - 1)) / FPS
    A = np.vander(t, min(poly, n - 1) + 1, increasing=True)
    row = np.linalg.pinv(A)
    if deriv >= row.shape[0]:
        return np.zeros(n)
    return row[deriv]


def _one_sided(arr, win, poly, deriv):
    def fn(x):
        w = _sg_end(win, poly, deriv)
        y = sps.lfilter(w[::-1], [1.0], x, axis=0)
        for i in range(min(win - 1, len(x))):        # warm-up: use what exists
            y[i] = _sg_end(i + 1, poly, deriv) @ x[:i + 1]
            if deriv and i < poly:                   # slope not identified yet: undefined, not zero
                y[i] = np.nan
        return y
    return _per_segment(arr, fn, 1)


def pos_vel_causal_poly(arr, win, poly=2):
    """Trailing-window polynomial fit: position and velocity from frames <= t only."""
    return _one_sided(arr, win, poly, 0), _one_sided(arr, win, poly, 1)


def velocity_original(pos):
    return common.velocity(pos)


def velocity_backward(pos):
    v = np.full_like(pos, np.nan)
    v[1:] = (pos[1:] - pos[:-1]) * FPS
    return v


# ------------------------------------------------------- one-pass slices
class PassSlice:
    """Raw coordinates around one pass, enough to reproduce the full-half filter.

    The slice keeps PAD frames either side. The slowest pole of the filter decays
    as exp(-3.14 t), so 500 frames (20 s) leave a residual below 1e-27.
    """

    def __init__(self, raw, row, max_lead=1.2, pad=PAD):
        self.row = row
        self.half = row["half"]
        H = raw[self.half]
        self.T = H["Ball"].shape[0]
        self.f = int(row["sync_frame"])
        self.lo = max(0, self.f - BACK - lead_frames(max_lead) - pad)
        self.hi = min(self.T, self.f + pad + 1)
        self.fl = self.f - self.lo                   # anchor in slice coordinates
        self.raw = {k: H[k][self.lo:self.hi] for k in ("Home", "Away", "Ball")}
        self.sign = H["sign"]
        self.sign_past = H["sign_past"][self.lo:self.hi]
        self.mine = "Home" if row["team_slot"] == "Home" else "Away"
        self.theirs = "Away" if self.mine == "Home" else "Home"

    def sign_at(self, k):
        s = float(self.sign_past[k])
        return {"Home": s, "Away": -s}

    def cutoff(self, lead_s):
        """Intended prediction cutoff (slice coordinates): anchor minus lead."""
        return self.fl - lead_frames(lead_s)


def clean_original(raw):
    out = {}
    for k in ("Home", "Away", "Ball"):
        p = filter_original(raw[k])
        out[k] = (p.astype(np.float32), velocity_original(p).astype(np.float32))
    return out


def tensor_original(ps, clean, lead_s, anchor=None):
    """Call the ORIGINAL step5.build_arrays on a slice. Returns (X, y, mates) or None."""
    d = {}
    for h in HALVES:
        for s in ("home", "away"):
            d[f"{h}_sign_{s}"] = ps.sign[s.capitalize()]
        for k in ("Home", "Away", "Ball"):
            p, v = clean[k] if h == ps.half else (clean[k][0][:1], clean[k][1][:1])
            d[f"{h}_{k}_pos"], d[f"{h}_{k}_vel"] = p, v
    r = {"match_id": ps.row["match_id"], "half": ps.half, "team_slot": ps.row["team_slot"],
         "passer_slot": ps.row["passer_slot"], "recipient_slot": ps.row["recipient_slot"],
         "sync_frame": ps.fl if anchor is None else anchor}
    a = S5.build_arrays(r["match_id"], pd.DataFrame([r]), lead_s=lead_s, clean=d, verbose=False)
    if len(a["X"]) == 0:
        return None
    return a["X"][0], int(a["y"][0]), a["mate_slots"][0]


def truncated_clean(ps, lead_s):
    """Original filter and velocity run on raw data up to and including the cutoff
    ONLY. Frames after the cutoff repeat the cutoff row, solely so that step5 can
    look up the line-up at the anchor; no window frame ever reads them."""
    k = ps.cutoff(lead_s)
    if k < 1:
        return None
    raw = {n: ps.raw[n][:k + 1] for n in ps.raw}
    c = clean_original(raw)
    ext = max(0, ps.fl - k)
    return {n: tuple(np.concatenate([z, np.repeat(z[-1:], ext, axis=0)]) for z in c[n])
            for n in c}


# ------------------------------------------------------ comparison metrics
BALL = C.N_OBJECTS - 1
GROUPS = {
    "ball_position": (slice(BALL, BALL + 1), slice(0, 2)),
    "ball_velocity": (slice(BALL, BALL + 1), slice(2, 4)),
    "player_position": (slice(0, BALL), slice(0, 2)),
    "player_velocity": (slice(0, BALL), slice(2, 4)),
    "role_and_presence_flags": (slice(0, BALL + 1), slice(4, 9)),
    "nearest_opponent_distance": (slice(0, BALL + 1), slice(9, 10)),
    "distance_to_ball": (slice(0, BALL + 1), slice(10, 11)),
}


def compare(A, B):
    """Feature-level absolute differences between two (13, 23, 11) tensors."""
    D = np.abs(A.astype(np.float64) - B.astype(np.float64))
    r = {"max_abs": D.max(), "mean_abs": D.mean()}
    for g, (o, f) in GROUPS.items():
        r[f"max_{g}"] = D[:, o, f].max()
        r[f"last_{g}"] = D[-1, o, f].max()
    st = np.where(D.reshape(D.shape[0], -1).max(1) > TOL)[0]
    r["n_steps_affected"] = len(st)
    return r


def last_step_probes(X, y):
    """The paper's three parameter-free probes plus ball speed and gap, last step."""
    s = PR.snapshot_from_samples(X, y, t=-1)
    return pd.DataFrame({
        "nearest": PR.nearest_teammate(s)[0] == y,
        "ball_dir": PR.ball_direction(s)[0] == y,
        "passer_dir": PR.passer_direction(s)[0] == y,
        "ball_speed": np.linalg.norm(s.ball_v, axis=1),
        "ball_passer": np.linalg.norm(s.ball_xy - s.passer_xy, axis=1)})
