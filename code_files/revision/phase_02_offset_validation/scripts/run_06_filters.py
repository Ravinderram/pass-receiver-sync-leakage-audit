"""Filter sensitivity: accuracy, selection, stability, noise, overshoot, gaps, fold-local filter choice."""
from p2core import *
B = pd.read_pickle(f"{RES}/pred_methods.pkl"); B = B[B.status == "ok"]; TOL = [0.0] + [t / 100 for t in PR_["secondary_tolerances_pp"]]; fmt = lambda s: NONE if s is None else f"{s / FPS:.2f}"
fut = pd.concat([pd.read_csv(f"{RES}/filter_future_{m}.csv") for m in MATCHES]); fu = fut.groupby(["method", "test"]).max_change.agg(["size", "max", lambda v: (v > 1e-4).sum()]).set_axis(["runs", "largest_change", "runs_changed"], axis=1).reset_index(); fu.to_csv(f"{RES}/filter_future_summary.csv", index=False); print(fu.to_string())
assert fu[~fu.test.str.startswith("control")].runs_changed.sum() == 0 and (fu[fu.test.str.startswith("control")].runs_changed == fu[fu.test.str.startswith("control")].runs).all()
def kick(meth, v0, v1, T=400, K=200):                  # ball velocity v0 (m/s, 2-D) until frame K, then v1
    t = (np.arange(T) - K)[:, None] / FPS; x = np.where(t <= 0, t * np.array(v0, float), t * np.array(v1, float))[:, None]
    v = np.concatenate([np.zeros((13, 2))] + [[PP.velocity_original(PP.filter_original(x[:e + 1]))[-1, 0]] for e in range(13, T)]) if meth == "cutoff_aware" else smooth(x, meth)[1][:, 0]; return v, K
def props(meth):
    v, K = kick(meth, (0, 0), (15, 0)); s = np.linalg.norm(v[50:350], axis=1); K -= 50; bad = np.where(np.abs(s[K + 1:] - 15) > 1.5)[0]
    w, K2 = kick(meth, (6, 0), (0, 15)); ang = np.degrees(np.arctan2(w[:, 1], w[:, 0])); g = np.random.default_rng(1).normal(0, .01, (4000, 1, 2)); nz = smooth(g, meth)[1][50:, 0, 0].std() if meth != "cutoff_aware" else np.std([PP.velocity_original(PP.filter_original(g[e - 300:e + 1]))[-1, 0, 0] for e in range(300, 1500, 3)])
    x = np.zeros((60, 1, 2)); x[20] = np.nan; lost = int(np.isnan(smooth(x, meth)[1][20:, 0, 0]).sum()) if meth != "cutoff_aware" else 1
    return dict(velocity_noise_mps_per_cm=nz, kick15_peak_speed=s.max(), kick15_overshoot_pct=100 * (s.max() / 15 - 1), kick15_settled_within_10pct_ms=0 if not len(bad) else "not within 6 s" if bad.max() > 140 else (bad.max() + 2) * 40, steady_speed_error_pct=100 * (s[-1] / 15 - 1), speed_before_kick=s[:K + 1].max(), direction_error_deg_40ms=abs(90 - ang[K2 + 1]), direction_error_deg_120ms=abs(90 - ang[K2 + 3]), direction_error_deg_200ms=abs(90 - ang[K2 + 5]), frames_without_velocity_after_one_missing_frame=lost)
R, sel_all = [], []
for meth in METHODS + ("causal5", "causal11", "causal15"):
    q = B[(B.method == meth) & B.common_methods]; D = excess_table(q, PRIMARY); b, n = (q.groupby(["match_id", "lead"])[f"{k}_hit"].mean().unstack() for k in ("ball_direction", "nearest_teammate")); pr = props(meth)
    f0 = [fmt(select_for(q, o["development"], PRIMARY)) for o in outer_folds()]; i0 = [fmt(select_for(q, o["development"], PRIMARY)) for o in inner_folds()]
    base = dict(method=meth, role="primary" if meth == "causal9" else "sensitivity" if meth in METHODS else "only for the fold-local filter choice")
    for l in PRIMARY:
        lo, hi = bootstrap(D[l]); R.append(base | dict(offset_s=l / FPS, passes=int((q.lead == l).sum()), ball_direction_macro=b[l].mean(), nearest_macro=n[l].mean(), excess_macro=D[l].mean(), excess_ci_low=lo, excess_ci_high=hi, excess_sd_matches=D[l].std(), excess_min=D[l].min(), excess_max=D[l].max(), matches_above=int((D[l] > 0).sum()), undefined_ball_direction=int((~q[q.lead == l].ball_direction_defined).sum()),
            outer_folds_without_offset=f0.count(NONE), inner_folds_without_offset=i0.count(NONE), **{f"outer_selection_tol_{100 * t:.0f}pp": " | ".join(fmt(select_for(q, o["development"], PRIMARY, t)) for o in outer_folds()) for t in TOL}, **pr))
R = pd.DataFrame(R); R.to_csv(f"{ROOT}/preprocessing_sensitivity.csv", index=False, encoding="utf-8-sig")
print((100 * R.pivot(index="method", columns="offset_s", values="excess_macro")).round(1).to_string()); print((100 * R.pivot(index="method", columns="offset_s", values="ball_direction_macro")).round(1).to_string()); print(R.drop_duplicates("method").iloc[:, [0] + list(range(R.columns.get_loc("undefined_ball_direction"), R.shape[1]))].T.to_string())
c = pd.concat([pd.read_csv(f"{RES}/filter_criterion_{m}.csv") for m in MATCHES]); L = []
for o in outer_folds():
    g = c[c.match_id.isin(o["development"])].groupby("method")[["n", "sse"]].sum(); e = (g.sse / g.n) ** .5; w = e.idxmin(); q = B[(B.method == w) & B.common_methods]
    L.append(dict(fold=o["fold"], held_out=o["test"], chosen_filter=w, **{f"rmse_{k}": v for k, v in e.items()}, selected_offset=fmt(select_for(q, o["development"], PRIMARY))))
L = pd.DataFrame(L); L.to_csv(f"{RES}/fold_local_filter.csv", index=False); print(L.round(3).to_string())
