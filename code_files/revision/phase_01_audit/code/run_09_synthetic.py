"""Test D: synthetic controls with a known answer. A ball rests until frame K and is
then kicked at 15 m/s. Each method is run on the kicked and on the unkicked signal;
any difference at a frame t < K is information from the future."""
from preprocessing import *

T, K = 1200, 600
rest = np.zeros((T, 1, 2)); kick = rest.copy(); kick[K + 1:, 0, 0] = 15.0 * np.arange(1, T - K) / FPS   # still at 0 at frame K
noise = np.random.default_rng(1).normal(0, 0.02, rest.shape)
def central(x): return x, velocity_original(x)
def backward(x): return x, velocity_backward(x)
def oneway(x): p = filter_causal_butter(x, 1.0); return p, velocity_backward(p)
def zero(x): p = filter_original(x); return p, velocity_original(p)
def poly(x): return pos_vel_causal_poly(x, CAUSAL_WINDOW, CAUSAL_POLY)
def moving(x):
    p = np.stack([np.convolve(np.pad(x[:, 0, c], 2, mode="edge"), np.ones(5) / 5, "valid") for c in (0, 1)], 1)[:, None]; return p, velocity_backward(p)
M = {"backward difference on raw data": (backward, True), "central difference on raw data": (central, False),
     "one-pass Butterworth 1 Hz + backward difference": (oneway, True), "centred 5-frame moving average": (moving, False),
     "ORIGINAL: forward-backward Butterworth 1 Hz + central difference": (zero, False),
     "CORRECTED: trailing 9-frame quadratic": (poly, True)}
rows, curves = [], {"frame_minus_kick": np.arange(-60, 41)}
for nm, (fn, causal) in M.items():
    (p0, v0), (p1, v1) = fn(rest + noise), fn(kick + noise)
    dp = np.abs(p1 - p0).max((1, 2)); dv = np.abs(v1 - v0).max((1, 2))
    past = np.arange(T) <= K                         # the two signals are identical up to and including K
    lead = lambda d: int(K - np.where(d > TOL)[0].min()) if (d > TOL).any() else 0
    fp, fv = lead(dp), lead(dv)
    leak = bool((dp[past] > TOL).any() or (dv[past] > TOL).any())
    rows.append(dict(method=nm, expected="uses the past only" if causal else "uses future frames", first_position_change_frames_before_kick=max(fp, 0),
                     first_velocity_change_frames_before_kick=max(fv, 0), false_ball_speed_at_kick_frame=dv[K], false_speed_0p2s_before=dv[K - 5], false_speed_0p4s_before=dv[K - 10],
                     future_information_detected=leak, result="PASS" if leak == (not causal) else "FAIL"))
    curves[nm] = np.linalg.norm(fn(kick)[1][K - 60:K + 41, 0], axis=1)
# cutoff-aware: data end at K, so the signals it sees are identical
c0, c1 = (smooth({"Ball": (s + noise)[:K + 1]}, "cutoff_aware", keys=("Ball",))["Ball"] for s in (rest, kick))
leak = bool((np.abs(c0[0] - c1[0]) > TOL).any() or (np.abs(c0[1] - c1[1]) > TOL).any())
rows.append(dict(method="CORRECTED (alternative): original filter on data cut at the cutoff", expected="uses the past only", first_position_change_frames_before_kick=0, first_velocity_change_frames_before_kick=0,
                 false_ball_speed_at_kick_frame=0.0, false_speed_0p2s_before=0.0, false_speed_0p4s_before=0.0, future_information_detected=leak, result="FAIL" if leak else "PASS"))
d = pd.DataFrame(rows); d.to_csv(f"{DATA}/synthetic_controls.csv", index=False); pd.DataFrame(curves).to_csv(f"{DATA}/synthetic_curves.csv", index=False)
print(d.round(4).to_string())
