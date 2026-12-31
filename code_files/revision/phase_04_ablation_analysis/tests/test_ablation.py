"""Inputs, model, training and masking. CPU, small runs, no result of a held-out match."""
import json, os, numpy as np, pytest, torch
import p4core as K, p4train as Q
T = Q.T; RULES = ("none", "R1", "R2", "R3", "R4", "R5", "token", "token_mean")


@pytest.fixture(scope="module")
def dev(): return K.development(1, 0.4)
@pytest.fixture(scope="module")
def X(dev): return dev[1]["X"][:200]
@pytest.fixture(scope="module")
def Z(dev, X): return {r: Q.prepare(X, Q.fit(dev[0]["X"], r), r, 14.0) for r in RULES}
@pytest.fixture(scope="module")
def small():
    mp = pytest.MonkeyPatch(); seen = []; real, rw = K.K3.match_arrays, Q.T_windows
    def f(m, o, population="common"): seen.append(m); return {k: v[:100] for k, v in real(m, o, population).items()}
    mp.setattr(K.K3, "match_arrays", f); mp.setattr(Q, "T_windows", lambda m: (seen.append(m), {k: v[:200] if v.ndim else v for k, v in rw(m).items()})[1]); mp.setattr(K, "_mem", {}); Q._pw.clear(); yield seen; mp.undo(); Q._pw.clear()
def job(e, kind="main", **k): j = dict(exp=e, kind=kind, fold=1, offset=0.4, seed=0) | (dict(encoder_seed=0) if kind == "main" else {}) | k; return j | dict(id=K.job_id(**j))
def net(seed=0): torch.manual_seed(seed); return T.PassReceiverNet().eval()
same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)


# 1, 2, 9, 10, 11, 12: features kept and removed
def test_full_input_is_the_phase_3_input(dev, X): assert np.array_equal(Q.prepare(X, Q.fit(dev[0]["X"]), "none"), Q._norm(X, Q._fit(dev[0]["X"])))
@pytest.mark.parametrize("rule,zero", [("R1", [(22, f) for f in range(11)] + [(o, 10) for o in range(23)]), ("R2", [(22, 2), (22, 3)]), ("R3", [(o, f) for o in range(22) for f in (2, 3)]), ("R4", [(o, f) for o in range(23) for f in (2, 3)]), ("R5", [(22, 2), (22, 3)]), ("token", [(22, f) for f in range(11)]), ("token_mean", [(22, f) for f in range(11)])])
def test_exactly_the_planned_channels_change(Z, rule, zero):
    z, a = Z[rule], Z["none"]; hit = np.zeros((23, 11), bool)
    for o, f in zero: hit[o, f] = True; assert (z[:, :, o, f] == 0).all()
    free = hit.copy()
    if rule == "R5": free[22, :2] = True; free[:22, 10] = True
    if rule == "token_mean": free[:22, 10] = True
    d = np.abs(z - a).max((0, 1)) > 0; assert not d[~free].any()
def test_position_history_is_kept(Z):
    for r in RULES: assert np.array_equal(Z[r][:, :, :22, :2], Z["none"][:, :, :22, :2])
    for r in ("R2", "R3", "R4"): assert np.array_equal(Z[r][:, :, 22, :2], Z["none"][:, :, 22, :2]) and np.abs(np.diff(Z[r][:, :, 22, :2], axis=1)).max() > 0
def test_static_ball_has_no_movement_in_any_channel(X, Z):
    z = Z["R5"]; assert np.ptp(z[:, :, 22], axis=1).max() == 0; b = X[:, -1:, 22:23, :2]; d = np.linalg.norm(X[:, :, :22, :2] - b, axis=3) * (X[:, :, :22, 8] > .5); assert np.abs(z[:, :, :22, 10] - d).max() < 1e-4 and np.allclose(z[:, -1, :, 10], Z["none"][:, -1, :, 10], atol=1e-4)
def test_rules_do_not_change_the_given_array(X):
    a = X.copy()
    for r in RULES: Q.K_ = K.before(X, r, 14.0)
    assert np.array_equal(a, X)
def test_mean_mask_uses_the_given_training_value(X, Z): p = X[..., 8] > .5; p[:, :, 22] = False; assert (Z["token_mean"][..., 10][p] == 14).all() and (Z["token_mean"][..., 10][~p] == 0).all()


# 3, 4, 5, 6, 7: ball independence of the network
def test_ball_free_prediction_does_not_depend_on_the_ball(dev, X):
    s = Q.fit(dev[0]["X"], "R1"); Y = X.copy(); g = np.random.default_rng(0); Y[:, :, 22, :4] = g.normal(0, 40, (200, 13, 4)); Y[..., 10] = g.uniform(0, 99, Y.shape[:3]); m = net(); assert np.array_equal(Q.predict(m, s, X, "R1"), Q.predict(m, s, Y, "R1")) and not np.array_equal(Q.predict(m, s, X), Q.predict(m, s, Y))
def test_absent_ball_has_attention_weight_zero(Z):
    m = net(); x = torch.tensor(Z["R1"][:20]); h = m.gru(x.permute(0, 2, 1, 3).reshape(-1, 13, 11))[1].squeeze(0).reshape(20, 23, -1); pad = torch.zeros(20, 1, 23).masked_fill(~(x[:, -1, :, 8] > .5)[:, None], -1e9).expand(20, 23, 23).repeat_interleave(4, 0); w = m.attn(h, h, h, attn_mask=pad + m.edge_bias(x))[1]; assert (w[:, :, 22] == 0).all() and torch.allclose(w.sum(2), torch.ones(20, 23), atol=1e-5)
def test_ball_state_cannot_reach_the_scores(Z):
    m = net(); x = torch.tensor(Z["R1"][:50]); y = x.clone(); y[:, :, 22, :8] = 7.0; assert torch.equal(m(x), m(y)); y[:, :, 22, 8] = 1; assert not torch.equal(m(x), m(y))
def test_ball_free_pretraining_input_and_loss():
    w = {k: v[:60] if v.ndim else v for k, v in Q.T_windows("J03WN1").items()}; s = Q.fit(w["X"], "R1"); V = w["X"].copy(); V[:, :, 22] = 5.; V[..., 10] = 5.; a, b = Q.prepare(w["X"], s, "R1"), Q.prepare(V, s, "R1"); assert np.array_equal(a, b); H = T.TrajectoryHead(); p, pres = H(torch.tensor(a)); assert not pres[:, 22].any() and pres[:, 0].all()
def test_ball_numbers_are_not_in_the_ball_free_standardisation(dev):
    a, b = Q.fit(dev[0]["X"], "R1"), Q.fit(dev[0]["X"]); assert a["mu_b"] == [0.] * 4 and a["sd_b"] == [1.] * 4 and a["mu_p"] == b["mu_p"] and a["sd_p"] == b["sd_p"]
@pytest.mark.parametrize("rule,o,f", [("R2", 22, [2, 3]), ("R3", slice(0, 22), [2, 3]), ("R4", slice(0, 23), [2, 3])])
def test_removed_velocity_cannot_change_a_prediction(dev, X, rule, o, f):
    s = Q.fit(dev[0]["X"]); Y = X.copy(); Y[:, :, o, 2:4] += np.random.default_rng(1).normal(0, 9, Y[:, :, o, 2:4].shape).astype(np.float32) * Y[:, :, o, 8:9]; m = net(); assert np.array_equal(Q.predict(m, s, X, rule), Q.predict(m, s, Y, rule)) and np.abs(Q.predict(m, s, X) - Q.predict(m, s, Y))[X[:, -1, 1:11, 8] > .5].max() > 1e-3


# 13, 14, 37: filters
def test_other_filters_have_the_same_passes_labels_and_players():
    for f in K.FILTERS:
        for m in ("J03WMX", "J03WN1"):
            a, b = K.match_data(m, 0.0), K.match_data(m, 0.0, f); assert (a["pass_id"] == b["pass_id"]).all() and (a["y"] == b["y"]).all() and np.array_equal(a["X"][..., 4:9], b["X"][..., 4:9]) and not np.array_equal(a["X"], b["X"]) and np.abs(a["X"][..., :2] - b["X"][..., :2]).max() < 25
@pytest.mark.parametrize("filt", K.FILTERS)
def test_filters_ignore_frames_after_the_cutoff(filt):
    import prepare_filters as F; PP = Q.PP; raw = PP.load_raw("J03WN1"); d = K.match_data("J03WN1", 0.4, filt); t = K.K3._seen["table"].loc["J03WN1"].loc[d["pass_row"]].to_dict("records"); n = 0
    for i in (3, 50, 200, 400):
        r = t[i]; h = r["half"]; cut = int(r["sync_frame"]) - 10; lo = max(0, cut - 600); g = np.random.default_rng(i); z = {h: {k: raw[h][k][lo:cut + 60].copy() for k in ("Home", "Away", "Ball")}}
        for k in z[h]: z[h][k][cut - lo + 1:] = g.normal(0, 30, z[h][k][cut - lo + 1:].shape)
        cl, at = F.cut_clean(z, h, cut - lo) if filt == "cutoff_aware" else (F.smoothed(z, h, filt), cut - lo); sg = raw[h]["sign_past"][cut] * (1 if r["team_slot"] == "Home" else -1); x = PP.build_window(cl, sg, int(r["passer_slot"]), int(r["recipient_slot"]), r["team_slot"], "Away" if r["team_slot"] == "Home" else "Home", at, at, PP.OFFSETS_CORRECTED)[0]; assert np.abs(x - d["X"][i]).max() < (1e-2 if filt == "cutoff_aware" else 1e-4); n += 1
    assert n == 4
def test_filter_tensors_are_checked(monkeypatch):
    monkeypatch.setattr(K, "_ok", {}); t = K.tensor_table(); t["causal7"]["0.0"]["J03WN1"]["sha256"] = "x"; monkeypatch.setattr(K, "tensor_table", lambda: t)
    with pytest.raises(RuntimeError): K.match_data("J03WN1", 0.0, "causal7")
def test_filter_windows_have_the_same_frames_and_targets():
    a = Q.windows("J03WN1"); k = a["draw"][:, 1] < 2000
    for f in K.FILTERS: b = Q.windows("J03WN1", f); assert np.array_equal(a["draw"][k], b["draw"]) and np.array_equal(a["Y"][k], b["Y"]) and not np.array_equal(a["X"][k], b["X"])


# 15 to 22, 27, 28: isolation and training
@pytest.fixture(scope="module")
def run(small, tmp_path_factory):
    d = str(tmp_path_factory.mktemp("r1")); e = Q.run_pretrain(job("R1", "pretrain"), epochs=1, out=d + "/e"); return d, e, Q.run_main(job("R1"), epochs=3, encoder=T.load_pt(d + "/e/encoder.pt"), out=d + "/m")
def test_folds_are_isolated(run, small): assert K.split(1)[2][0] not in small and set(run[1]["matches_read"]) == set(K.split(1)[0]) and K.split(1)[1] not in run[1]["matches_read"] and set(run[2]["matches_read"]) == {*K.split(1)[0], K.split(1)[1]}
def test_standardisation_comes_from_the_training_matches(run, small): assert run[2]["standardisation"] == Q.fit(K.development(1, 0.4)[0]["X"], "R1") == run[1]["standardisation"] and run[2]["standardisation"] != Q.fit(K.development(1, 0.4)[1]["X"], "R1")
def test_held_out_data_need_a_finished_model(tmp_path):
    with pytest.raises(RuntimeError): K.held_out(1, 0.4, str(tmp_path))
def test_receiver_and_later_information_are_not_in_the_input(dev):
    t = set(dev[0]); assert dev[0]["X"].shape[1:] == (13, 23, 11); i = [k for k in range(200) if (dev[1]["y"][k] > 0)][:5]; s = Q.fit(dev[0]["X"]); a = Q.prepare(dev[1]["X"][i], s, "none"); assert set(np.unique(a[..., 4:9])) <= {0., 1.} and (a[:, :, 1:11, 4] == a[:, :, 1:11, 8]).all()
def test_masked_players_and_valid_probabilities(Z, X):
    pr = X[:, -1, 1:11, 8] > .5
    for r in RULES: p = net()(torch.tensor(Z[r])).softmax(1).detach().numpy(); assert (p[~pr] == 0).all() and np.allclose(p.sum(1), 1, atol=1e-5) and np.isfinite(p).all()
def test_gradients_change_the_weights(dev, X, Z):
    for r in ("R1", "R4"): m = net().train(); b = {k: v.clone() for k, v in m.state_dict().items()}; o = torch.optim.Adam(m.parameters(), lr=1e-3); torch.nn.functional.cross_entropy(m(torch.tensor(Z[r])), torch.tensor(dev[1]["y"][:200])).backward(); assert m.gru.weight_ih_l0.grad.abs().sum() > 0; o.step(); assert not same(b, m.state_dict())
def test_removed_inputs_get_no_gradient(dev, Z): m = net(); x = torch.tensor(Z["R1"][:50]).requires_grad_(); m(x).masked_fill(~(x[:, -1, 1:11, 8] > .5), 0).sum().backward(); assert (x.grad[:, :, 22] == 0).all() and x.grad[:, :, 1:11].abs().sum() > 0
def test_no_pretraining_means_random_weights(small, tmp_path):
    with pytest.raises(RuntimeError): Q.run_main(job("R6"), encoder={"a": 1}, out=str(tmp_path / "x"))
    Q.run_main(job("R6"), epochs=1, out=str(tmp_path / "y")); r = K.load(str(tmp_path / "y/done.json")); assert r["encoder_file_sha256"] is None and r["config"]["encoder"] == "none"; a = Q.run_main(job("R1"), epochs=1, encoder=T.TrajectoryHead().net.state_dict(), out=str(tmp_path / "z")); assert a["config"]["encoder"].startswith("R1_pretrain")
def test_an_encoder_of_another_experiment_is_refused(small, tmp_path, monkeypatch):
    monkeypatch.setattr(K, "ENC", str(tmp_path)); 
    with pytest.raises(RuntimeError): Q.run_main(job("R2"), out=str(tmp_path / "x"))
def test_checkpoint_can_be_read_and_repeats_its_accuracy(run, small): m, s, i = T.load_model(run[0] + "/m"); v = K.development(1, 0.4)[1]; assert (Q.predict(m, s, v["X"], "R1").argmax(1) == v["y"]).mean() == pytest.approx(i["best_val_top1"], abs=1e-6) and i["ablation"] == "R1"
def test_stop_and_resume_is_exact(run, small, tmp_path): e = T.load_pt(run[0] + "/e/encoder.pt"); d = str(tmp_path); assert Q.run_main(job("R1"), epochs=3, encoder=e, out=d, stop_after=1) is None; r = Q.run_main(job("R1"), epochs=3, encoder=e, out=d); assert r["resumed"] == 1 and same(T.load_pt(run[0] + "/m/best.pt"), T.load_pt(d + "/best.pt"))
def test_same_seed_gives_the_same_model(run, small, tmp_path): Q.run_pretrain(job("R1", "pretrain"), epochs=1, out=str(tmp_path / "e")); assert same(T.load_pt(run[0] + "/e/encoder.pt"), T.load_pt(str(tmp_path / "e/encoder.pt")))
def test_the_rule_is_reset_after_a_run(run): assert Q.ACT["rule"] == "none" and Q.ACT["filter"] == "causal9" and Q.ACT["extra"] == {}
def test_reference_runs_equal_phase_3(): r = K.load(f"{K.CONF}/reference_retraining.json"); assert len(r) == 3 and all(x["model_identical"] and x["encoder_identical"] for x in r)


# 23, 24, 26: masks on frozen models
def test_masking_does_not_change_the_frozen_model(X):
    d = f"{K.P3}/checkpoints/main_fold1_off0.4_seed0"; h = K.sha(d + "/best.pt"); m, s, i = T.load_model(d); b = {k: v.clone() for k, v in m.state_dict().items()}; [Q.predict(m, s, X, r, 14.) for r in RULES]; assert same(b, m.state_dict()) and K.sha(d + "/best.pt") == h == i["sha256"] and not any(p.grad is not None for p in m.parameters())
def test_masks_and_retrained_models_use_the_same_rule(): assert all(e is None or K.EXPS[e]["ablation"] == r for r, e in K.MASKS.values()) and K.MASKS["I4"] == ("token", None) and {K.MASKS[k][1] for k in ("I1", "I2", "I3")} == {"R1", "R2", "R4"}
def test_mask_and_retrained_input_are_equal(dev, X):
    a, b = Q.fit(dev[0]["X"]), Q.fit(dev[0]["X"], "R1"); assert np.array_equal(Q.prepare(X, a, "R1"), Q.prepare(X, b, "R1"))
def test_token_mask_equals_the_submitted_code(X):
    Y = X.copy(); Y[:, :, 22, :] = 0.0; assert np.array_equal(K.before(X, "token"), Y); Y[..., 10] = np.where(Y[..., 8] > .5, np.float32(14.), 0.); assert np.array_equal(K.before(X, "token_mean", 14.), Y)
def test_all_phase_3_models_are_unchanged(): f = K.load(f"{K.P3}/phase_04_experiment_manifest.json")["frozen_models"]; assert len(f) == 350 and all(K.sha(f"{K.P3}/checkpoints/{i}/best.pt") == h for i, h in f.items())


# 36: boosting
def test_boosting_features_by_hand(dev):
    X = dev[1]["X"][:30]; F = Q.boosting_features(X, "GB2"); import step7_baselines as B; n = Q.GB1_NAMES + Q.PV_NAMES + Q.BALL_NAMES; assert F.shape == (30, 10, len(n)) == (30, 10, 32) and np.allclose(F[..., :8], B.candidate_features(X)); z = X[7, -1].astype(float); c, b, p = z[3], z[22], z[0]; g = lambda k: F[7, 2, n.index(k)]; r = c[:2] - b[:2]
    assert g("candidate distance to ball") == pytest.approx(z[3, 10], abs=1e-3) and g("passer distance to ball") == pytest.approx(z[0, 10], abs=1e-3) and g("ball speed") == pytest.approx(np.hypot(*b[2:4]), abs=1e-4) and g("cosine of ball movement and direction to candidate") == pytest.approx(r @ b[2:4] / np.linalg.norm(r) / np.linalg.norm(b[2:4]), abs=1e-4) and g("vx relative to passer") == pytest.approx(c[2] - p[2], abs=1e-4) and g("ball moved x in the window") == pytest.approx(b[0] - X[7, 0, 22, 0], abs=1e-4)
def test_boosting_without_ball_does_not_depend_on_the_ball(X):
    Y = X.copy(); Y[:, :, 22, :4] = 3.; Y[..., 10] = 3.; assert np.array_equal(Q.boosting_features(X, "GB1V"), Q.boosting_features(Y, "GB1V")) and not np.array_equal(Q.boosting_features(X, "GB2"), Q.boosting_features(Y, "GB2")); a, b = Q.boosting_features(X, "GB1V"), Q.boosting_features(X, "GB2"); assert np.array_equal(a, b[..., :a.shape[2]])
