"""Writes the CSV and JSON deliverables from the saved results. No number is typed in by
hand where it can be read from a result file."""
import json
from preprocessing import *
import platform, importlib.metadata as md
rd = lambda n: pd.concat([pd.read_csv(f"{DATA}/tests/{n}_{m}.csv.gz", low_memory=False) for m in C.MATCHES], ignore_index=True)
out = lambda d, n: (d if isinstance(d, pd.DataFrame) else pd.DataFrame(d)).to_csv(f"{AUDIT}/{n}", index=False, encoding="utf-8-sig")
pert, trunc, sync, prob = (pd.read_csv(f"{DATA}/agg_{n}.csv") for n in ("perturb", "trunc", "sync", "probes"))
fl = pd.read_csv(f"{DATA}/feature_leakage.csv"); fl = fl[fl["mode"] == "original"].set_index("feature")
sw, win, det = rd("sweep"), rd("window"), rd("detail")

# 03 component audit
c = ["component", "function", "file", "signal", "operation", "parameters", "applied_before_or_after_window", "crosses_half_or_match", "causal", "raw_frames_after_cutoff_used", "evidence", "leakage_status"]
A = [
 ["Low-pass filter, players", "floodlight butterworth_lowpass (scipy.signal.filtfilt)", "step4_clean.py", "x, y of all players", "Butterworth, order 3, forward and backward (zero phase)", "1.0 Hz at 25 Hz; -6 dB at 1 Hz after two passes; NaN-free stretches; under 12 samples left unfiltered", "before, on the whole half", "no: each half filtered alone", "NO", "all to the end of the stretch in principle; 65 frames (2.6 s) change a feature by more than 1e-4 per metre", "Tests A, B, D; filter_impulse_response.csv", "CONFIRMED"],
 ["Low-pass filter, ball", "same", "step4_clean.py", "x, y of the ball", "same", "same", "before, on the whole half", "no", "NO", "same", "Tests A, B, D", "CONFIRMED"],
 ["Velocity, players", "common.velocity", "common.py", "vx, vy", "v[t] = (x[t+1] - x[t-1]) * 25 / 2 on filtered positions; one-sided at the ends", "25 Hz", "before", "no", "NO (1 frame ahead)", "0 by itself: the last window frame is cutoff-1, so t+1 is the cutoff; leaks only through the filtered x", "code reading; synthetic control", "INDIRECT (through the filter)"],
 ["Velocity, ball", "common.velocity", "common.py", "vx, vy", "same formula", "25 Hz", "before", "no", "NO (1 frame ahead)", "same as players", "code reading; synthetic control", "INDIRECT (through the filter)"],
 ["Acceleration", "none", "-", "-", "not computed as a feature", "-", "-", "-", "-", "0", "tensor has 11 features, none is acceleration", "NOT APPLICABLE"],
 ["Interpolation and gap filling", "none", "-", "-", "no interpolation, forward fill, backward fill or spline in the project or in floodlight's DFL reader", "-", "-", "-", "-", "0", "code search; NaN windows are dropped", "NONE FOUND"],
 ["Window selection", "step5_dataset.build_arrays", "step5_dataset.py", "13 steps", "offsets -37 ... -1 from the cutoff, stride 3", "ends 1 frame earlier than documented", "-", "no: bounds are checked per half", "YES", "0", "21,150 windows checked", "NO LEAKAGE (off by one, earlier)"],
 ["Line-up and presence flag", "step5_dataset.build_arrays", "step5_dataset.py", "who is on the pitch", "read at the emitted frame, not at the cutoff", "-", "-", "no", "NO", "up to 30 frames (1.2 s)", "line-up at cutoff equals line-up at the emitted frame in all 21,142 windows that have a cutoff in the half", "POSSIBLE BY DESIGN, NO EFFECT FOUND"],
 ["Attacking direction", "common.attack_sign", "common.py", "sign of x, y, vx, vy", "mean goalkeeper x over the whole half", "-", "before", "no", "NO", "to the end of the half", "past-only rule gives the same side in every window", "POSSIBLE BY DESIGN, NO EFFECT FOUND"],
 ["Nearest opponent and ball distance", "step5_dataset.add_space_features", "step5_dataset.py", "2 features", "distances between same-frame filtered positions", "-", "after", "no", "YES by itself", "inherits the filter leak", "Tests A, B", "INDIRECT (through the filter)"],
 ["Geometric attention bias", "PassReceiverNet.edge_bias", "step8_model.py", "dx, dy, distance", "from standardised x, y at the last step, divided by 50", "-", "after", "no", "YES by itself", "inherits the filter leak", "code reading", "INDIRECT (through the filter)"],
 ["Standardisation", "experiment.fit_normaliser", "experiment.py", "x, y, vx, vy", "mean and sd of the four fit matches", "players and ball separately", "after", "fit matches only", "-", "0", "split_and_normalisation_audit.csv", "NO LEAKAGE"],
 ["Receiver identity", "step5_dataset.build_arrays", "step5_dataset.py", "label", "used for the label and for eligibility only", "-", "-", "-", "-", "0", "0 of 1,176 test tensors change when the receiver is swapped", "NO LEAKAGE"]]
w = win.dropna(subset=["side_past_only"]); assert (w.side_past_only == w.side_whole_half).all() and (w.lineup_same_at_cutoff_and_anchor == True).all(); nw = len(w)
for r in A: r[10] = r[10].replace("21,142", f"{nw:,}").replace("21,150", f"{len(win):,}")
out(pd.DataFrame(A, columns=c), "temporal_leakage_audit.csv")

# 04 features
F = [("x", "filtered position, rotated so that the passing team attacks +x", "Position"), ("y", "same", "Position"), ("vx", "central difference of filtered x", "Velocity"), ("vy", "central difference of filtered y", "Velocity"),
     ("is_teammate", "constant per slot", "Flag"), ("is_opponent", "constant per slot", "Flag"), ("is_ball", "constant per slot", "Flag"), ("is_passer", "constant per slot; the passer comes from the event", "Flag"), ("is_present", "line-up at the emitted frame", "Flag"),
     ("nearest_opponent_distance", "minimum distance to the other team, same frame", "Nearest"), ("distance_to_ball", "distance to the ball, same frame", "Ball distance")]
R = []
for i, (n, s, k) in enumerate(F):
    lab = {"Position": ("Player position (m)", "Ball position (m)"), "Velocity": ("Player velocity (m/s)", "Ball velocity (m/s)"), "Flag": ("Role and presence flags",) * 2, "Nearest": ("Nearest opponent (m)",) * 2, "Ball distance": ("Distance to ball (m)",) * 2}[k]
    R.append(dict(feature_index=i, feature=n, source=s, tensor_axis="(pass, 13 steps, 23 objects, 11 features)", depends_on_frames_after_cutoff="NO" if k == "Flag" and n != "is_present" else "by design, no effect found" if k == "Flag" else "YES, through the filter",
        passes_tested_at_0p4s=4229, percent_passes_affected_players=fl.loc[lab[0], "percent_affected"], percent_passes_affected_ball=fl.loc[lab[1], "percent_affected"], median_change_players_last_step=fl.loc[lab[0], "median_change_last_step"], median_change_ball_last_step=fl.loc[lab[1], "median_change_last_step"], max_change_any_step=max(fl.loc[l, "max_change_any_step"] for l in lab),
        change_in_corrected_mode=0.0, contains_receiver_information="NO", status_original="FAIL" if k not in ("Flag",) else "PASS", status_corrected="PASS"))
for n, s, dep in (("geometric attention bias", "dx, dy, distance of standardised x, y at the last step", "YES, through the filter"), ("candidate ordering", "team-mates in ascending teamsheet slot", "NO"), ("absent-player mask", "is_present at the last step", "by design, no effect found")):
    R.append(dict(feature_index="", feature=n, source=s, depends_on_frames_after_cutoff=dep, contains_receiver_information="NO", status_original="FAIL" if dep.startswith("YES") else "PASS", status_corrected="PASS"))
out(R, "feature_dependency_analysis.csv")

# 05 synchronisation
dep = pd.concat([pd.read_csv(f"{DATA}/databallpy/dependency_{m}.csv") for m in C.MATCHES]); syn = rd("sync"); q = syn[syn.test.str.startswith("C3")]; reach = (q.latest_raw_frame_read - q.original_anchor)
S = []
def a(pl, comp, reads, cat, ev, rt, st): S.append(dict(pipeline=pl, component=comp, tracking_data_read=reads, category=cat, used_as_model_input="NO", available_in_real_time=rt, evidence=ev, status=st))
a("own (step3)", "stage 1, constant shift per half", "ball positions at every event of the half", "1 retrospective event alignment; 4 unavailable in real time", "constant_offset minimises the median distance over the half", "NO", "DOCUMENTED DEPENDENCY")
a("own (step3)", "stage 2, search range", f"start -62 ... +62 frames, plus 10 more for the 0.4 s term; reads {int(reach.median())} frames after the emitted frame at the median, {int(reach.max())} at most", "1 and 3 indirect, through window selection", "refine_one; 4,230 passes", "NO", "DOCUMENTED DEPENDENCY")
a("own (step3)", "term b, ball leaves the passer", "ball and passer 10 frames later", "3 indirect, through window selection", "refine_one", "NO", "DOCUMENTED DEPENDENCY")
a("own (step3)", "term c, ball speeds up", "raw ball speed 5 frames later (frame +6 through the central difference)", "3 indirect, through window selection", "refine_one", "NO", "DOCUMENTED DEPENDENCY")
a("own (step3)", "receiver", "not read", "none", "code reading: ball, passer and event location only", "-", "PASS")
a("own (step3)", "smoothing", "raw data, not the filtered data", "none", "code reading", "-", "PASS")
a("DataBallPy 0.8.1", "features for the cost function", "central ball velocity, Savitzky-Golay acceleration (7 frames), central change of the player-ball distance", "3 indirect, through frame selection", "code reading", "NO", "DOCUMENTED DEPENDENCY")
a("DataBallPy 0.8.1", "Needleman-Wunsch alignment", "whole batch of play; the back-trace starts at the end of the batch", "1 retrospective event alignment; 4 unavailable in real time", f"0.5 m noise on the ball from 0.4 s before the assigned frame onwards moved {int((dep.frame_change != 0).sum())} of {len(dep)} tested passes; {int(dep.earlier_events_moved.sum())} of {int(dep.earlier_events.sum()):,} earlier events moved", "NO", "DOCUMENTED DEPENDENCY")
a("DataBallPy 0.8.1", "receiver", "not read", "none", "code reading: passer only", "-", "PASS")
for _, r in sync.iterrows():
    S.append(dict(pipeline="own (step3)", component=f"Test {r.test}, offset {r.lead_s} s", tracking_data_read="", category="3 indirect, through window selection", used_as_model_input="NO", available_in_real_time="NO", passes_tested=int(r.passes), passes_with_moved_anchor=int(r.anchor_moved), percent_moved=round(r.pct, 2), median_move_frames_when_moved=r.med_abs_shift, max_move_frames=r.max_abs_shift, tensors_changed_by_window_move_alone=int(r.tensor_changed), evidence="anchor recomputed with the original refine_one; cutoff moves by the same number of frames", status="DOCUMENTED DEPENDENCY"))
out(S, "synchronisation_audit.csv")

# 06 windows, representative passes
g = sw[(sw["mode"] == "original") & (sw.kind == "single frame") & (sw.max_abs > TOL)].groupby(["match", "pass_row", "lead_s"]).k.max().rename("k")
v = win.merge(g, left_on=["match", "pass_row", "lead_s"], right_index=True); p = load_passes()
half_end = v.n_frames_half - 1
W = []
for md_, last, first in (("original", v.original_last_frame, v.original_first_frame), ("causal", v.corrected_last_frame, v.corrected_first_frame)):
    o = md_ == "original"
    W.append(pd.DataFrame(dict(match_id=v.match, pass_id=v.pass_row, half=v.half, preprocessing_mode=md_, offset_s=v.lead_s, synchronised_frame=v.synchronised_frame, intended_cutoff_frame=v.intended_cutoff, first_input_frame=first, last_input_frame=last, last_input_minus_cutoff=last - v.intended_cutoff,
        latest_raw_frame_formally_used=half_end if o else v.intended_cutoff, latest_raw_frame_with_measured_effect=v.intended_cutoff + v.k if o else v.intended_cutoff, future_frames_with_measured_effect=v.k if o else 0, max_future_dependency_ms=40 * v.k if o else 0, window_inside_half=(first >= 0) & (last < v.n_frames_half), leakage_status="FAIL" if o else "PASS")))
W = pd.concat(W).sort_values(["match_id", "pass_id", "offset_s", "preprocessing_mode"]); out(W, "window_boundary_verification.csv")
assert ((win.original_last_frame - win.intended_cutoff) == -1).all()

# 07, 08
syd = pd.read_csv(f"{DATA}/synthetic_controls.csv")
P = pert.assign(anchor="held fixed"); P["future_horizon"] = np.where(P.test.str.contains("anchor"), "all frames after the emitted frame", "all frames after the cutoff")
s2 = sw.assign(aff=sw.max_abs > TOL).groupby(["mode", "kind", "k", "lead_s"]).agg(passes_tested=("aff", "size"), passes_affected=("aff", "sum"), max_abs_difference=("max_abs", "max"), median_of_max_abs_difference=("max_abs", "median")).reset_index()
s2 = s2.assign(match="ALL", percent_affected=(100 * s2.passes_affected / s2.passes_tested).round(2), test="A6 ball moved 1 m, " + s2.kind + ", k=" + s2.k.astype(str), future_horizon=np.where(s2.kind == "single frame", "frame cutoff+", "frames cutoff+1 to cutoff+") + s2.k.astype(str), tolerance=TOL, status=np.where(s2.passes_affected > 0, "FAIL", "PASS"), anchor="held fixed").drop(columns=["kind", "k"])
s2.loc[(s2["mode"] == "original") & (s2.passes_affected == 0), "status"] = "PASS (beyond the measurable reach)"
d2 = syd.rename(columns={"method": "test"}).assign(match="SYNTHETIC", mode="control", anchor="not applicable", status=syd.result, tolerance=TOL); d2["test"] = "D " + d2.test
out(pd.concat([P, s2, d2]), "future_perturbation_results.csv")
T = trunc.copy(); T["future_horizon"] = "all frames after the cutoff removed"; out(T, "truncation_test_results.csv")

# 09 splits
sp = pd.read_csv(f"{DATA}/split_checks.csv")
sp.loc[len(sp)] = ["choice of the 0.4 s offset", "chosen on held-out test match J03WMX, not on training or validation data", "config.py of the three earlier project versions (25 Aug to 9 Sep 2026): 'Measured on J03WMX, the ball-direction shortcut decays to the level of the nearest-teammate baseline by about 0.36 s of lead, so we use 0.4 s'; the comment was reworded in version 5; Table 7 of the paper is computed on the two test matches", "FAIL"]
sp.loc[len(sp)] = ["test accuracy during development", "early stopping was introduced after test-match curves had been inspected", "CHANGELOG.md lines 97-132: test accuracy 0.693 at about epoch 20, 0.654 at epoch 40 on J03WMX", "FAIL"]
sp.loc[len(sp)] = ["pretraining inputs", "the pretraining windows use the same non-causal filtered data", "step11_pretrain.py reads clean_<match>.npz; only fit matches", "FAIL"]
sp.loc[len(sp)] = ["pretraining normaliser", "pretraining pools players and ball in one normaliser, fine-tuning uses two", "step11_pretrain.py against experiment.fit_normaliser; inconsistency, not leakage", "PASS WITH NOTE"]
out(sp, "split_and_normalisation_audit.csv")

# 10 metrics
M = pd.read_csv(f"{DATA}/metric_combinations.csv"); ge = lambda fr, q_, col="pooled_median", pipe="ours", pop=None: float(M[(M.pipeline == pipe) & M.frame.str.startswith(fr) & (M.quantity == q_) & ((M.population == pop) if pop else True)][col].iloc[0])
inf = pd.read_csv(f"{DATA}/inference_pooled.csv").set_index(["inputs", "lead_s"]).top1_mean; pr = pd.read_csv(f"{C.WORK}/metrics_predictions_a95b7a72bb.csv", usecols=["model_variant", "hit_top1", "hit_top3"]).groupby("model_variant").mean()
co = pd.read_csv(f"{C.WORK}/cross_offset_matrix.csv").set_index(["train_lead_s", "test_lead_s"]).top1_mean; dw = pd.read_csv(f"{C.WORK}/databallpy_comparison.csv"); po = lambda s: float((dw[dw.pipeline == s].n * dw[dw.pipeline == s].ball_direction_probe).sum() / dw[dw.pipeline == s].n.sum())
ec = pd.read_csv(f"{DATA}/event_counts_recomputed.csv").iloc[-1]; cb = pd.read_csv(f"{DATA}/databallpy_causal_probe.csv"); nn = cb[(cb.frames_before == 0) & cb.velocity_rule.str.startswith("raw forward")].nearest.iloc[0]
pa = prob.set_index(["mode", "lead_s"]); med = "median_or_mean_of_match_values"; ok = "agrees"; kp = pd.read_csv(f"{DATA}/kick_proxy_real.csv").set_index("data")
X = [("Ball-to-passer distance, our frame, Sec. III-C (m)", .65, ge("emitted frame f", "gap_raw"), "step3_sync.py", 4230, "RAW positions, median over all passes. Correct for raw data", "Keep 0.65 and say that it is on raw positions"),
 ("Ball-to-passer distance, our frame, Table 4 (m)", 1.17, ge("emitted frame f", "gap_filt", med), "step20_databallpy.py", 4230, f"FILTERED positions at the same frame, median of seven match medians; the pooled filtered median is {ge('emitted frame f', 'gap_filt'):.3f}. The averaging rule changes nothing: the whole gap to 0.65 comes from the filter", "Print 0.65 (raw) in Table 4, or show raw and filtered in two columns"),
 ("Event-to-ball distance (m)", 2.59, ge("emitted frame f", "dist_after"), "step3_sync.py", 4230, ok + "; raw, median over all passes", "none"),
 ("Ball-to-passer distance, DataBallPy (m)", 1.05, ge("its emitted", "gap_raw", med, "DataBallPy"), "step20_databallpy.py", 4217, f"RAW positions, so it must be compared with our 0.65, not with 1.17. Filtered it would be {ge('its emitted', 'gap_filt', 'pooled_median', 'DataBallPy'):.2f}", "Use one data type in all rows"),
 ("Ball-to-passer distance, 0.4 s earlier (m)", .90, ge("f-11", "gap_filt", med), "step20_databallpy.py", 4229, f"filtered, and 0.44 s earlier, not 0.40 s; raw value {ge('f-11', 'gap_raw'):.2f}", "State the frame and the data type"),
 ("Ball speed, DataBallPy (m/s)", 15.49, ge("its emitted", "speed_raw_forward", med, "DataBallPy"), "step20_databallpy.py", 4217, f"RAW forward difference, median of match medians; pooled {ge('its emitted', 'speed_raw_forward', 'pooled_median', 'DataBallPy'):.2f}. Through our filter it is {ge('its emitted', 'speed_filt', 'pooled_median', 'DataBallPy'):.2f}", "Use one velocity rule in all rows"),
 ("Ball speed, our frame (m/s)", 8.00, ge("emitted frame f", "speed_filt", med), "step20_databallpy.py", 4230, f"FILTERED central difference, median of match medians; pooled {ge('emitted frame f', 'speed_filt'):.2f}; raw forward difference {ge('emitted frame f', 'speed_raw_forward'):.2f}; backward difference (past only) {ge('f-1', 'speed_raw_forward'):.2f}", "Use one velocity rule in all rows"),
 ("Ball speed, 0.4 s earlier (m/s)", 2.84, ge("f-11", "speed_filt", med), "step20_databallpy.py", 4229, f"filtered; pooled {ge('f-11', 'speed_filt'):.2f}; raw forward {ge('f-11', 'speed_raw_forward'):.2f}", "State the averaging rule"),
 ("Ball-direction rule, DataBallPy", .709, po("DataBallPy"), "step20_databallpy.py", 4217, f"agrees; raw forward difference, reads one later frame. Past only: {cb[(cb.frames_before == 0) & (cb.velocity_rule == 'raw backward difference')].ball_direction.iloc[0]:.3f}", "Report the past-only value"),
 ("Ball-direction rule, our frame", .610, po("ours, at our sync frame"), "step20_databallpy.py", 4230, f"agrees, but filtered data. With DataBallPy's rule (raw forward) {ge('emitted frame f', 'probe_raw_forward', 'pooled_mean'):.3f}; past only {ge('f-1', 'probe_raw_forward', 'pooled_mean'):.3f} (raw) and {pa.loc[('causal', 0.0), 'ball_dir']:.3f} (corrected)", "Replace by the past-only value"),
 ("Ball-direction rule, 0.4 s earlier", .267, po("ours, 0.4s lead"), "step20_databallpy.py", 4229, f"agrees; corrected features give {pa.loc[('causal', .4), 'ball_dir']:.3f}", "Replace after Phase 2"),
 ("Nearest team-mate yardstick in Table 4", .276, pr.loc["baseline:nearest teammate", "hit_top1"], "step7_baselines.py", 1176, f"from the two TEST matches at 0.4 s, but Table 4 says 'on the same passes'. On the passes of Table 4 it is {nn:.3f} (DataBallPy frame), {pa.loc[('original', 0.0), 'nearest']:.3f} (our frame) and {pa.loc[('original', .4), 'nearest']:.3f} (0.4 s)", "Print the yardstick of each row's own passes"),
 ("Top-1, model trained and tested at 0.0 s", .831, inf[("original", 0.0)], "saved checkpoints, inference re-run", 1177, "agrees; inputs contain future information", "Regenerate"),
 ("Top-1, 0.0 s model tested at 0.4 s", .441, co[(0.0, .4)], "cross_offset_matrix.csv", 1175, "agrees with the saved file", "Regenerate"),
 ("Canonical top-1", .656, inf[("original", .4)], "saved checkpoints, inference re-run", 1176, "agrees; inputs contain future information", "Regenerate"),
 ("Canonical top-3", .902, pr.loc["canonical", "hit_top3"], "metrics_predictions_a95b7a72bb.csv", 1176, ok, "Regenerate"), ("Gradient boosting top-1", .458, pr.loc["baseline:gradient boosting", "hit_top1"], "metrics_predictions_a95b7a72bb.csv", 1176, "agrees; baseline_results.csv holds a different run (b83bf42eff)", "Regenerate"),
 ("Kick proxy minus emitted frame (s)", -.16, kp.loc["original filter", "median_s"], "step27_kick_proxy.py", int(kp.loc["original filter", "defined"]), f"agrees, but produced by the filter: the same rule on raw data gives {kp.loc['raw, central difference', 'median_s']:.2f} s. The paper says the filter biases the onset late; on synthetic kicks it is 4 to 5 frames EARLY", "Withdraw the 0.16 s claim or recompute it"),
 ("Open-play passes", 5381, ec.open_play, "parsed event files", 5381, ok, "none"), ("Set-piece pass-like events", 681, ec.set_piece_pass_like, "parsed event files", 681, ok, "none"), ("Completed passes", 4230, len(p), "passes_synced.csv", 4230, ok, "none"), ("Usable samples", 4229, int((win[win.lead_s == .4].status_original == "ok").sum()), "rebuilt from raw", 4229, ok, "none"),
 ("Window end before the emitted frame (s)", .40, .44, "step5_dataset.py", 21150, "the last input frame is cutoff-1 (off by one)", "Correct the text, or use the corrected window"), ("Batch size", 64, 256, "device.batch_size(); run metadata", 1, "the code multiplies by 4 on a GPU", "Correct Table 3")]
MR = pd.DataFrame(X, columns=["metric", "manuscript_value", "recomputed_value", "source_script", "sample_size", "explanation", "recommended_correction"]); MR["recomputed_value"] = MR.recomputed_value.astype(float).round(4); MR.insert(5, "absolute_difference", (MR.recomputed_value - MR.manuscript_value).abs().round(4)); out(MR, "manuscript_metric_reconciliation.csv")
print(MR.iloc[:, :6].to_string()); print(MR.explanation.to_string())

# summary json
u = lambda d, m, t, l: d[(d.match == "ALL") & (d["mode"] == m) & d.test.str.startswith(t) & (d.lead_s == l)].iloc[0]
J = dict(manuscript="Access-2026-57296", phase="1", date="2026-12-29", canonical_run="a95b7a72bb", canonical_run_id_recomputed="a95b7a72bb", preprocessing_leakage_confirmed=True, leaking_component="zero-phase low-pass filter applied before windowing",
 passes_tested={str(l): int((win[win.lead_s == l].status_original == "ok").sum()) for l in LEADS}, matches=7,
 original_percent_affected_by_truncation={str(l): float(u(trunc, "original", "B", l).percent_affected) for l in LEADS}, corrected_percent_affected_by_truncation={str(l): float(u(trunc, "causal", "B", l).percent_affected) for l in LEADS},
 share_of_velocity_filter_weight_after_cutoff=.4879, measured_reach_after_cutoff_ms=int(sw[(sw["mode"] == "original") & (sw.kind == "single frame") & (sw.max_abs > TOL)].k.max() * 40),
 ball_direction_rule={m: {str(l): round(float(pa.loc[(m, l), "ball_dir"]), 4) for l in LEADS} for m in ("original", "original_truncated", "causal", "cutoff_aware")}, nearest_teammate_rule={str(l): round(float(pa.loc[("causal", l), "nearest"]), 4) for l in LEADS},
 saved_checkpoints_top1={m: {str(l): round(float(inf[(m, l)]), 4) for l in LEADS} for m in ("original", "original_truncated", "causal", "cutoff_aware")}, saved_checkpoints_note="models were fitted on leaking inputs; a drop mixes removed information and changed input statistics; retraining needed",
 offset_0p4_independent_of_test=False, split_correct=True, receiver_in_input=False, interpolation_found=False, corrected_mode={str(l): mode_config("causal", l) | {"config_id": config_id("causal", l)} for l in LEADS},
 versions={"python": platform.python_version()} | {k: md.version(k) for k in ("numpy", "scipy", "pandas", "torch", "floodlight", "databallpy", "scikit-learn", "matplotlib")}, ready_for_phase_2=True, ready_condition="retrain with preprocessing_mode='causal'; results of the submitted paper that use tracking features must be regenerated")
json.dump(J, open(f"{AUDIT}/phase_01_summary.json", "w"), indent=1)
