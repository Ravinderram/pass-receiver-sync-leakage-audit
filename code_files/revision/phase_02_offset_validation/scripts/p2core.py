"""Phase 2 core: samples at any offset, probes, selection rule, folds, statistics.
Uses the Phase 1 modules unchanged (raw loading, causal filter, original-output lock)."""
import hashlib, itertools, json, os, sys
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P1 = os.path.join(os.path.dirname(ROOT), "phase_01_audit")
sys.path.insert(0, os.path.join(P1, "code"))
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
import preprocessing as PP                            # noqa: E402
from preprocessing import C, FPS, HALVES              # noqa: E402

RES, FIGS, LOGS, CONF, CACHE = (os.path.join(ROOT, d) for d in ("results", "figures", "logs", "configurations", "cache"))
STEPS = PP.OFFSETS_CORRECTED                          # -36 ... 0
NONE = "NO QUALIFYING OFFSET"


def protocol():
    """The frozen protocol. Every experiment calls this, so a changed file stops the run."""
    b = open(os.path.join(ROOT, "phase_02_protocol.json"), "rb").read()
    want = open(os.path.join(CONF, "protocol.sha256")).read().split()[0]
    if hashlib.sha256(b).hexdigest() != want:
        raise RuntimeError("phase_02_protocol.json does not match its checksum")
    return json.loads(b)


PR_ = protocol()
MATCHES, PRIMARY, FINE, BACKG = (PR_[k] for k in ("matches", "primary_offsets_frames", "exploratory_offsets_frames", "background_offsets_frames"))
METHODS = tuple(PR_["methods"])
V_MIN = 0.01                                          # m/s, below this a direction is undefined


def frames_of(seconds):
    """Seconds to whole frames; anything that is not a multiple of 0.04 s is refused."""
    k = round(seconds * FPS)
    if abs(k - seconds * FPS) > 1e-6:
        raise ValueError(f"{seconds} s is not a whole number of frames")
    return int(k)


# ------------------------------------------------------------------- filters
def smooth(x, method):
    """(position, velocity) of a raw (T, N, 2) array; every method here is past-only."""
    if method.startswith("causal"):
        p, v = PP.pos_vel_causal_poly(x, int(method[6:]), 2)
    elif method == "raw_backward":
        p, v = x, PP.velocity_backward(x)
    else:
        raise ValueError(f"{method} cannot be applied to a whole half")
    return p.astype(np.float32), v.astype(np.float32)


# ------------------------------------------------------------------- samples
def _window(sm, side_past, mine, cut, passer, recipient):
    """Values at the cutoff for one pass, or the reason why it is not eligible.
    `recipient` is used for the label and for eligibility only."""
    if cut + STEPS[0] < 0: return "early", None
    if cut >= len(side_past): return "late", None
    theirs = "Away" if mine == "Home" else "Home"
    pm, vm = sm[mine]; po, vo = sm[theirs]; pb, vb = sm["Ball"]
    mates = np.where(~np.isnan(pm[cut, :, 0]))[0]; mates = mates[mates != passer]
    opps = np.where(~np.isnan(po[cut, :, 0]))[0]
    if not (C.MIN_TEAMMATES <= len(mates) <= C.N_TEAMMATES and C.MIN_OPPONENTS <= len(opps) <= C.N_OPPONENTS): return "not_11v11", None
    if recipient not in mates: return "recipient_off", None
    fr = cut + STEPS; own = np.r_[passer, mates]
    if any(np.isnan(a[np.ix_(fr, idx)]).any() for a, idx in ((pm, own), (vm, own), (po, opps), (vo, opps), (pb, [0]), (vb, [0]))): return "nan_window", None
    s = side_past[cut] * (1 if mine == "Home" else -1); M = np.full((10, 2), np.nan, np.float32); M[:len(mates)] = pm[cut, mates] * s
    slots = np.full(10, -1); slots[:len(mates)] = mates
    return "ok", dict(passer=pm[cut, passer] * s, passer_v=vm[cut, passer] * s, mates=M, slots=slots, ball=pb[cut, 0] * s, ball_v=vb[cut, 0] * s, y=int(np.where(mates == recipient)[0][0]))


FIELDS = dict(passer=(2,), passer_v=(2,), mates=(10, 2), slots=(10,), ball=(2,), ball_v=(2,), y=())


def snapshots(raw, passes, method, leads, anchor="sync_frame"):
    """{field: (n_pass, n_lead, ...)} plus status, for causal methods and raw_backward."""
    n, L = len(passes), len(leads); st = np.full((n, L), "", dtype="U13")
    out = {k: np.full((n, L) + s, -1 if k in ("slots", "y") else np.nan, dtype=np.int16 if k in ("slots", "y") else np.float32) for k, s in FIELDS.items()}
    sm = {h: {k: smooth(raw[h][k], method) for k in ("Home", "Away", "Ball")} for h in HALVES}
    for i, r in enumerate(passes.to_dict("records")):
        for j, l in enumerate(leads):
            h = r["half"]; st[i, j], w = _window(sm[h], raw[h]["sign_past"], r["team_slot"], int(r[anchor]) - l, int(r["passer_slot"]), int(r["recipient_slot"]))
            if w:
                for k in FIELDS: out[k][i, j] = w[k]
    return out | {"status": st}


def snapshots_cutoff_aware(raw, passes, leads, anchor="sync_frame"):
    """Same fields from the Phase 1 cutoff-aware mode (the filter is re-run for every cutoff)."""
    n, L = len(passes), len(leads); st = np.full((n, L), "", dtype="U13")
    out = {k: np.full((n, L) + s, -1 if k in ("slots", "y") else np.nan, dtype=np.int16 if k in ("slots", "y") else np.float32) for k, s in FIELDS.items()}
    for i, (_, r) in enumerate(passes.iterrows()):
        r = r.copy(); r["sync_frame"] = r[anchor]; ps = PP.PassSlice(raw, r)
        for j, l in enumerate(leads):
            X, y, mates, st[i, j] = PP.sample(ps, l / FPS, "cutoff_aware")
            if X is None: continue
            f = X[-1]; k = len(mates); out["passer"][i, j], out["passer_v"][i, j] = f[0, :2], f[0, 2:4]; out["mates"][i, j, :k] = f[1:1 + k, :2]
            out["slots"][i, j, :k] = mates; out["ball"][i, j], out["ball_v"][i, j], out["y"][i, j] = f[-1, :2], f[-1, 2:4], y
    return out | {"status": st}


# -------------------------------------------------------------------- caches
def method_config(method, lead, anchor):
    return {"method": method, "filter_window": int(method[6:]) if method.startswith("causal") else None, "lead_frames": int(lead), "anchor": anchor, "steps": STEPS.tolist(), "fps": FPS, "version": PR_["configuration_id"], "fitted_parameters": "none, match-local"}


def cache_file(method, lead, anchor, match):
    c = method_config(method, lead, anchor); h = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:10]
    return os.path.join(CACHE, f"{anchor}_{method}_lead{lead:03d}_{h}", f"{match}.npz"), h


def save_snap(s, method, leads, anchor, match, pass_ids):
    for j, l in enumerate(leads):
        f, h = cache_file(method, l, anchor, match); os.makedirs(os.path.dirname(f), exist_ok=True)
        np.savez_compressed(f, config=h, match=match, pass_id=np.asarray(pass_ids, "U24"), **{k: v[:, j] for k, v in s.items()})


def load_snap(method, lead, anchor, match):
    f, h = cache_file(method, lead, anchor, match)
    with np.load(f) as z: d = {k: z[k] for k in z.files}
    if str(d["config"]) != h or str(d["match"]) != match: raise RuntimeError("cached file belongs to another configuration or match")
    return d


# -------------------------------------------------------------------- probes
def _pick(score, present):
    return np.where(present, score, -np.inf).argmax(1)      # first maximum = lowest teamsheet slot


def _cos(origin, v, mates):
    d = mates - origin[:, None]; nd = np.linalg.norm(d, axis=2); nv = np.linalg.norm(v, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"): c = (d * v[:, None]).sum(2) / (nd * nv[:, None])
    return np.where(nd < 1e-6, 0.0, c)


def predict(s):
    """Predictions of the probes. The receiver index y is never read here."""
    s = {k: np.asarray(v, np.float64) if v.dtype.kind == "f" else v for k, v in s.items() if k != "y"}
    m, there = s["mates"], s["slots"] >= 0; near = _pick(-np.linalg.norm(m - s["passer"][:, None], axis=2), there); r = {"nearest_teammate": near}
    for name, o, v in (("ball_direction", s["ball"], s["ball_v"]), ("passer_direction", s["passer"], s["passer_v"])):
        ok = np.linalg.norm(v, axis=1) >= V_MIN; r[name] = np.where(ok, _pick(np.where(ok[:, None], _cos(o, v, m), 0), there), near); r[name + "_defined"] = ok
    r["most_advanced"] = _pick(m[:, :, 0], there); r["n_candidates"] = there.sum(1)
    return r


# ----------------------------------------------------------- selection, folds
def select_offset(excess, offsets, tol=0.0):
    """excess: (matches, offsets) array of D for the DEVELOPMENT matches. Smallest offset whose
    unweighted mean is <= tol there and at every larger offset; None if there is none."""
    e = np.asarray(excess, float)
    if np.isnan(e).any(): raise ValueError("missing excess value")
    if list(offsets) != sorted(offsets): raise ValueError("offsets must increase")
    ok = e.mean(0) <= tol + 1e-12; sel = None
    for t, good in zip(reversed(list(offsets)), reversed(list(ok))):
        if not good: break
        sel = t
    return sel


def excess_table(hits, leads=None):
    """matches x offsets table of D from per-pass rows (match_id, lead, ball_direction_hit, nearest_teammate_hit)."""
    g = hits.groupby(["match_id", "lead"])[["ball_direction_hit", "nearest_teammate_hit"]].mean(); D = (g.ball_direction_hit - g.nearest_teammate_hit).unstack()
    return D if leads is None else D[list(leads)]


def select_for(hits, development, offsets, tol=0.0):
    """Selection from per-pass rows. Rows of any match outside `development` are dropped first."""
    d = hits[hits.match_id.isin(development)]
    if set(d.match_id) != set(development): raise ValueError("a development match is missing")
    return select_offset(excess_table(d, offsets).loc[list(development)].to_numpy(), list(offsets), tol)


def outer_folds():
    return [dict(fold=i + 1, test=t, development=[m for m in MATCHES if m != t]) for i, t in enumerate(MATCHES)]


def inner_folds():
    return [dict(outer_fold=o["fold"], inner_fold=j + 1, outer_test=o["test"], validation=v, development=[m for m in o["development"] if m != v]) for o in outer_folds() for j, v in enumerate(o["development"])]


# ---------------------------------------------------------------- statistics
def bootstrap(d, weights=None, n=10000, seed=None):
    """Percentile 95% interval of the mean over matches (rows = matches; columns are resampled together)."""
    d = np.asarray(d, float); one = d.ndim == 1; d = d[:, None] if one else d; k = len(d)
    i = np.random.default_rng(PR_["random_seeds"]["bootstrap"] if seed is None else seed).integers(0, k, (n, k)); w = np.ones(k) if weights is None else np.asarray(weights, float)
    b = (d[i] * w[i][:, :, None]).sum(1) / w[i].sum(1)[:, None]; r = np.percentile(b, [2.5, 97.5], axis=0)
    return r[:, 0] if one else r


def sign_flip(d):
    """Exact two-sided sign-flip p-value for the mean of the match differences."""
    d = np.asarray(d, float); s = np.array(list(itertools.product((1, -1), repeat=len(d)))); t = np.abs(s @ d)
    return float((t >= abs(d.sum()) - 1e-12).mean())


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p, kind="stable"); m = len(p); a = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (m - r) * p[i])); a[i] = run
    return a


def t_interval(d):
    from scipy import stats
    d = np.asarray(d, float); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return d.mean() - h, d.mean() + h
