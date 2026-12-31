"""(1) How far into the future does the original filter reach? (2) Which past-only
replacement loses least? Candidates are compared on the FOUR FIT MATCHES only and
on signal criteria only. Receiver labels and receiver accuracy are not used."""
from audit_core import *

# ---------------------------------------------------------------- impulse response
n = 2001; mid = n // 2
imp = np.zeros((n, 1)); imp[mid] = 1
h = sps.filtfilt(BA[0], BA[1], imp, axis=0)[:, 0]            # weight of x[t+j] in y[t] (symmetric)
j = np.arange(n) - mid
v = np.zeros(n); v[1:-1] = (h[2:] - h[:-2]) * FPS / 2         # weight of each x in v[t]
v = v[::-1]
imp_df = pd.DataFrame({"future_offset_frames": j, "future_offset_s": j / FPS,
                       "position_weight": h[::-1], "velocity_weight": v})
imp_df[(j >= -60) & (j <= 60)].to_csv(f"{DATA}/filter_impulse_response.csv", index=False)
rows = []
for lead in LEADS:
    L = lead_frames(lead)
    # last window frame is t = f - L - 1, so intended cutoff is offset +1, anchor is offset L+1
    for ref, off in (("beyond last window frame", 0), ("beyond intended cutoff", 1), ("beyond emitted anchor frame", L + 1)):
        w = h[::-1][j > off]; vv = v[j > off]
        rows.append({"lead_s": lead, "reference": ref, "share_of_position_weight_signed": w.sum(),
                     "share_of_position_weight_abs": np.abs(w).sum() / np.abs(h).sum(),
                     "share_of_velocity_weight_abs": np.abs(vv).sum() / np.abs(v).sum(),
                     "velocity_response_to_1mps_step_after_ref": (vv * (j[j > off] - off) / FPS).sum()})
ana = pd.DataFrame(rows); ana.to_csv(f"{DATA}/filter_future_weight.csv", index=False)
print(ana.round(4).to_string())
for t in (1e-2, 1e-3, 1e-4):
    k = j[np.abs(h[::-1]) > t * np.abs(h).max()].max(); print("position weight >", t, "of peak up to +", k, "frames")
fr = sps.freqz(BA[0], BA[1], worN=[1.0, 0.7, 0.8, 0.9], fs=FPS)
print("two-pass gain at 1 Hz:", abs(fr[1][0]) ** 2)

# ---------------------------------------------------------------- candidates
CANDS = {f"butter{fc}": ("butter", fc) for fc in (1, 2, 3, 4, 5, 6)}
CANDS.update({f"poly{w}": ("poly", w) for w in (5, 7, 9, 13, 19, 25)})
CANDS["raw_backward"] = ("raw", 0)
err = {}
for m in C.FIT_MATCHES:
    raw = load_raw(m); ps = load_passes(m)
    for h_ in HALVES:
        fr_ = ps[ps.half == h_].sync_frame.to_numpy(int)
        idx = np.unique(np.concatenate([fr_ - lead_frames(l) for l in LEADS])); idx = idx[idx > 50]
        for typ, keys in (("ball", ["Ball"]), ("players", ["Home", "Away"])):
            for k in keys:
                x = raw[h_][k]
                refs = {}
                for fc in (1, 3, 5):
                    b, a = sps.butter(3, fc, fs=FPS)
                    p = _per = __import__("audit_core")._per_segment(x, lambda z: sps.filtfilt(b, a, z, axis=0), MIN_SEG)
                    refs[fc] = (p[idx], common.velocity(p)[idx])
                outs = {}
                for c, (kind, par) in CANDS.items():
                    if kind == "butter":
                        p = filter_causal_butter(x, par); vv = velocity_backward(p)
                    elif kind == "poly":
                        p, vv = pos_vel_causal_poly(x, par)
                    else:
                        p, vv = x, velocity_backward(x)
                    outs[c] = (p[idx], vv[idx])
                # original filter cut at the frame itself (window-level causal), 1 Hz
                for c, o in outs.items():
                    for fc, (rp, rv) in refs.items():
                        ep = np.linalg.norm(o[0] - rp, axis=2).ravel(); ev = np.linalg.norm(o[1] - rv, axis=2).ravel()
                        ep, ev = ep[np.isfinite(ep)], ev[np.isfinite(ev)]
                        e = err.setdefault((typ, c, fc), [0, 0, 0]); e[0] += len(ep); e[1] += (ep ** 2).sum(); e[2] += (ev ** 2).sum()
    del raw
r = pd.DataFrame([{"object": a, "candidate": b, "reference_cutoff_hz": c, "n": e[0],
                   "position_rmse_m": (e[1] / e[0]) ** .5, "velocity_rmse_mps": (e[2] / e[0]) ** .5} for (a, b, c), e in err.items()])
def props(c):
    kind, par = CANDS[c]
    if kind == "butter":
        b, a = sps.butter(3, par, fs=FPS); y = sps.lfilter(b, a, np.r_[1, np.zeros(400)]); wv = np.diff(np.r_[0, y]) * FPS; w = y
    elif kind == "poly":
        w = _pw(par, 0)[::-1]; wv = _pw(par, 1)[::-1]
    else:
        w = np.r_[1.0]; wv = np.r_[1, -1] * FPS
    k = np.arange(len(w))
    return pd.Series({"position_delay_ms": (w * k).sum() * 40, "velocity_delay_ms": -(wv * k ** 2).sum() / 2 / (wv * k).sum() * -40 if len(wv) > 1 else 20,
                      "velocity_noise_gain_per_cm": 0.01 * np.sqrt((wv ** 2).sum())})
from audit_core import _sg_end
_pw = lambda n_, d: _sg_end(n_, 2, d)
pr = pd.DataFrame({c: props(c) for c in CANDS}).T.rename_axis("candidate").reset_index()
r = r.merge(pr, on="candidate"); r.to_csv(f"{DATA}/causal_filter_candidates.csv", index=False)
for m_ in ("velocity_rmse_mps", "position_rmse_m"):
    print(m_); print(r.pivot_table(index="candidate", columns=["object", "reference_cutoff_hz"], values=m_).round(3).to_string())
print(pr.round(3).to_string())
