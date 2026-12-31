"""A2. The temporal-shape rule: thresholds, boundary cases, synthetic cases, and the corrected inputs at five offsets. Processor only.

pseudo_rule() below is written from the text of the report alone and must agree with probes.flatness_diagnostic, which is imported unchanged.
"""
from p5core import *
import pandas as pd, p3eval as V, probes as PR, config as C
import step26_flatness_validation as S26
T_ = 13; K2 = V.K2


def pseudo_rule(probe, yardstick, rise_tol=.03, margin=.04, share=.7, tail=.25):
    """The rule as pseudocode that runs. Accuracies are shares between 0 and 1, oldest step first."""
    T = len(probe); e = [p - y for p, y in zip(probe, yardstick)]; mean = lambda v: float(np.mean(v)); k = max(1, min(3, T // 4)); head = mean(e[:k]); end = float(e[T - 1]); s = int(round((1 - tail) * (T - 1))); before = mean(e[max(0, s - (k - 1)):s + 1]); rise = end - head
    if rise > rise_tol: return "localised_rise" if (end - before) / rise >= share else "gradual_rise"
    if rise < -rise_tol: return "falling"
    return "flat_above_yardstick" if mean(e) > margin else "flat_at_yardstick"
def label(e, **k): return PR.flatness_diagnostic(np.asarray(e, float), np.zeros(len(e)), **k)


def boundaries():
    """Profiles just below, at and just above every threshold. Values of the profile are given in the table."""
    R = []; d = 1e-6; add = lambda what, side, e, expected: R.append(dict(boundary=what, side=side, expected=expected, label=(r := label(e))["label"], legacy=r["legacy_verdict"], rise=r["rise"], share=r["localisation"], mean_excess=r["mean_excess"], profile=" ".join(f"{v:.6g}" for v in e)))
    step = lambda a, b, n=1: np.r_[np.full(T_ - n, a), np.full(n, b)]
    for side, v, x in (("below", .03 - d, "flat_at_yardstick"), ("at", .03, "flat_at_yardstick"), ("above", .03 + d, "localised_rise")): add("rise tolerance 0.03 (rise must be larger)", side, step(0., v), x)
    for side, v, x in (("below", -.03 - d, "falling"), ("at", -.03, "flat_at_yardstick"), ("above", -.03 + d, "flat_at_yardstick")): add("fall tolerance -0.03 (rise must be smaller)", side, step(0., v), x)
    for side, v, x in (("below", .04 - d, "flat_at_yardstick"), ("at", .04, "flat_at_yardstick"), ("above", .04 + d, "flat_above_yardstick")): add("margin 0.04 (mean excess must be larger)", side, np.full(T_, v), x)
    for side, v, x in (("below", .7 - d, "gradual_rise"), ("at", .7, "localised_rise"), ("above", .7 + d, "localised_rise")): e = np.zeros(T_); e[7:10] = 1 - v; e[10:12] = 1 - v; e[12] = 1.; add("share 0.70 (share must be at least)", side, e, x)
    for side, v, x in (("below", .10 - d, "ok"), ("at", .10, "ok"), ("above", .10 + d, "leak")): add("legacy: rise of the probe 0.10", side, step(0., v), x)
    for side, v, x in (("below", .12 - d, "ok"), ("at", .12, "ok"), ("above", .12 + d, "leak")): add("legacy: final excess 0.12", side, np.full(T_, v), x)
    add("rounding: 0.33 - 0.30 with tolerance 0.03", "at", np.zeros(T_), "flat_at_yardstick"); r = PR.flatness_diagnostic(step(.30, .33), np.full(T_, .30)); R[-1].update(label=r["label"], rise=r["rise"], share=r["localisation"], mean_excess=r["mean_excess"], profile="probe 0.30, last step 0.33; yardstick 0.30")
    add("denominator: rise exactly 0", "at", np.zeros(T_), "flat_at_yardstick"); add("denominator: negative rise", "below", step(.2, .0), "falling")
    h = np.zeros(T_); h[4:9] = .4; add("hump in the middle, no total rise", "other", h, "flat_above_yardstick"); h = np.zeros(T_); h[7:10] = .5; h[12] = .2; add("early peak, then fall, small total rise (share below 0)", "other", h, "gradual_rise"); h = np.full(T_, .1); h[7:10] = 0.; h[12] = .2; add("dip before the last quarter (share above 1)", "other", h, "localised_rise")
    D = pd.DataFrame(R); D["as_expected"] = np.where(D.boundary.str.startswith("legacy"), D.legacy == D.expected, D.label == D.expected); return D


def synthetic(repeats=200):
    """The original generator, sample size and profiles; fixed seeds instead of hash(text)."""
    ws = S26.w_for_accuracy; R, Q = [], []; P = {c: (np.zeros(T_) if v["profile"] == "none" else ws(S26.accuracy_profile(v["profile"]))) for c, v in S26.CASES.items()}
    for c, w in P.items():
        for s in range(repeats): X, y = S26._make(w, rng=s); a, b = S26.curves(X, y); r = PR.flatness_diagnostic(a, b); assert pseudo_rule(a, b) == r["label"]; R.append(dict(case=c, truth=S26.CASES[c]["truth"], seed=s) | r); Q.append(pd.DataFrame(dict(case=c, seed=s, step=range(T_), probe=a, yardstick=b)))
    return pd.DataFrame(R), pd.concat(Q)
def sweep(repeats=30):
    R = []
    for k in range(1, T_ + 1):
        t = np.full(T_, S26.LOW); t[T_ - k:] = np.linspace(S26.LOW, S26.HIGH, k + 1)[1:]; w = S26.w_for_accuracy(t)
        for s in [123, *range(repeats - 1)]: X, y = S26._make(w, rng=s); a, b = S26.curves(X, y); r = PR.flatness_diagnostic(a, b); assert pseudo_rule(a, b) == r["label"]; R.append(dict(final_frames=k, duration_s=k * .12, seed=s, original_seed=s == 123) | r)
    return pd.DataFrame(R)


def real():
    """Three rules at all 13 steps. Undefined directions follow the original rule: ball at rest counts as the first possible choice in probes.temporal_curve."""
    L, U = [], []
    for o in OFFSETS:
        for m in MATCHES:
            d = K4.match_arrays(m, o)
            for t in range(T_):
                s = PR.snapshot_from_samples(d["X"], d["y"], t)
                for n in ("ball_direction", "passer_direction", "nearest_teammate"): p, ok = PR.PROBES[n](s); L.append(dict(offset_s=o, match_id=m, step=t, seconds_before_cutoff=(12 - t) * .12, seconds_before_emitted_frame=round((12 - t) * .12 + o, 2), probe=n, passes=len(p), accuracy=float((p == s.y).mean()), undefined=int((~ok).sum())))
    D = pd.DataFrame(L)
    for o in OFFSETS:
        for n in ("ball_direction", "passer_direction"):
            q = D[D.offset_s == o].pivot_table(index="step", columns=["probe", "match_id"], values="accuracy")
            for m in ("mean of matches", *MATCHES): a, b = (q[x].mean(axis=1) if m == "mean of matches" else q[x][m] for x in (n, "nearest_teammate")); r = PR.flatness_diagnostic(a.to_numpy(), b.to_numpy()); assert pseudo_rule(a.to_numpy(), b.to_numpy()) == r["label"]; U.append(dict(offset_s=o, probe=n, match_id=m) | r)
    return D, pd.DataFrame(U)


if __name__ == "__main__":
    protocol(); part = sys.argv[1]
    if part == "real": B = boundaries(); write("diagnostic_boundary_cases.csv", B); D, U = real(); write("diagnostic_real_curves.csv", D); write("diagnostic_real_labels.csv", U); print(B[["boundary", "side", "expected", "label", "legacy", "rise", "share", "as_expected"]].to_string()); print(U[U.match_id == "mean of matches"].round(3).to_string()); print(U[U.match_id != "mean of matches"].groupby(["probe", "offset_s"]).label.value_counts().to_string())
    if part == "synthetic": R, Q = synthetic(); write("diagnostic_synthetic_cases.csv", R); write("results/diagnostic_synthetic_curves.csv", Q.groupby(["case", "step"])[["probe", "yardstick"]].agg(["mean", "std"]).pipe(lambda d: d.set_axis(["_".join(c) for c in d.columns], axis=1)).reset_index()); print(R.groupby("case").label.value_counts(), R.groupby("case").legacy_verdict.value_counts(), R.groupby("case")[["rise", "localisation", "mean_excess"]].agg(["min", "mean", "max"]).round(3).to_string())
    if part == "sweep": R = sweep(); write("diagnostic_sensitivity_sweep.csv", R); print(R.groupby("final_frames").label.value_counts().to_string(), R[R.original_seed][["final_frames", "label", "localisation"]].to_string())
