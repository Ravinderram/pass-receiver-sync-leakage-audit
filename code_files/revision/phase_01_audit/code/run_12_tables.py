"""Aggregate the per-pass results into numbers used by the CSVs and the report."""
from audit_core import *
T = f"{DATA}/tests"
rd = lambda n: pd.concat([pd.read_csv(f"{T}/{n}_{m}.csv.gz", low_memory=False) for m in C.MATCHES], ignore_index=True)
det, win, syn, prob, swp = rd("detail"), rd("window"), rd("sync"), rd("probes"), rd("sweep")
gcols = [c for c in det if c.startswith("max_") and c != "max_abs"]


def agg(q, keys):
    out = []
    for k, g in q.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        aff = g.max_abs > TOL
        fe = [c[4:] for c in gcols if (g[c] > TOL).any()]
        out.append(dict(zip(keys, k)) | dict(passes_tested=len(g), passes_affected=int(aff.sum()), percent_affected=round(100 * aff.mean(), 2), max_abs_difference=g.max_abs.max(),
                        median_of_max_abs_difference=g.max_abs.median(), mean_abs_difference=g.mean_abs.mean(), affected_features="; ".join(fe) or "none",
                        median_ball_velocity_change_last_step=g.last_ball_velocity.median(), median_player_velocity_change_last_step=g.last_player_velocity.median(), median_steps_affected_of_13=g.n_steps_affected.median(),
                        tolerance=TOL, status="FAIL" if aff.any() else "PASS"))
    return pd.DataFrame(out)


A, B = det[det.test.str.startswith("A")], det[det.test.str.startswith("B")]
for nm, q in (("perturb", A), ("trunc", B)):
    p = agg(q, ["mode", "test", "lead_s"]); p.insert(0, "match", "ALL")
    pd.concat([p, agg(q, ["match", "mode", "test", "lead_s"])], ignore_index=True).to_csv(f"{DATA}/agg_{nm}.csv", index=False)
    print(p[["mode", "test", "lead_s", "passes_tested", "passes_affected", "max_abs_difference", "median_of_max_abs_difference", "mean_abs_difference", "median_ball_velocity_change_last_step", "median_player_velocity_change_last_step", "status"]].round(4).to_string())
s = syn.assign(moved=syn.anchor_change_frames != 0, changed=syn.tensor_max_abs_window_shift_only > TOL)
sg = s.groupby(["test", "lead_s"]).agg(passes=("moved", "size"), anchor_moved=("moved", "sum"), pct=("moved", lambda v: 100 * v.mean()), med_abs_shift=("anchor_change_frames", lambda v: v[v != 0].abs().median()),
     max_abs_shift=("anchor_change_frames", lambda v: v.abs().max()), tensor_changed=("changed", "sum"), med_tensor=("tensor_max_abs_window_shift_only", lambda v: v[v > 0].median())).reset_index()
sg.to_csv(f"{DATA}/agg_sync.csv", index=False); print(sg.round(3).to_string())
syn["reach"] = syn.latest_raw_frame_read - syn.original_anchor; q = syn[syn.test.str.startswith("C3")]
print("frames after the anchor read by the anchor search:", q.reach.describe().round(1).to_dict())
pr = prob.groupby(["mode", "lead_s"]).agg(n=("nearest", "size"), nearest=("nearest", "mean"), ball_dir=("ball_dir", "mean"), passer_dir=("passer_dir", "mean"), ball_speed=("ball_speed", "median"), gap=("ball_passer", "median"), v_err_rmse=("ball_v_err_vs_3hz", lambda v: float(np.sqrt((v ** 2).mean()))), v_err_med=("ball_v_err_vs_3hz", "median")).reset_index()
pr.to_csv(f"{DATA}/agg_probes.csv", index=False); print(pr.round(3).to_string())
pt = prob[prob.match.isin(C.TEST_MATCHES)].groupby(["mode", "lead_s"]).agg(n=("nearest", "size"), nearest=("nearest", "mean"), ball_dir=("ball_dir", "mean"), passer_dir=("passer_dir", "mean")).reset_index()
pt.to_csv(f"{DATA}/agg_probes_test.csv", index=False); print(pt.round(3).to_string())
print(win.groupby("lead_s")[["status_original", "status_causal", "status_cutoff_aware"]].agg(lambda v: str(v.value_counts(dropna=False).to_dict())).to_string())
w = win.dropna(subset=["side_past_only"])
print("line-up differs between cutoff and anchor:", w.groupby("lead_s").lineup_same_at_cutoff_and_anchor.apply(lambda v: int((v == False).sum())).to_dict(), "| side differs:", int((w.side_past_only != w.side_whole_half).sum()), "of", len(w))
print("last frame relative to cutoff:", (win.original_last_frame - win.intended_cutoff).unique(), "cutoff to anchor:", (win.synchronised_frame - win.intended_cutoff).groupby(win.lead_s).unique().to_dict())
g = swp[(swp.kind == "single frame")]; print(g[g.max_abs > TOL].groupby(["mode", "lead_s"]).k.max(), swp.groupby("mode").max_abs.max())
print(swp[(swp["mode"] == "original") & (swp.lead_s == 0.4)].groupby(["kind", "k"]).last_ball_velocity.median().unstack(0).dropna(how="all").round(4).to_string())
