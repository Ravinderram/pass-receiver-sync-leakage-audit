"""Settings, mirroring, fold isolation, training code and past-only inputs."""
import types
import numpy as np, pytest, torch
from p5train import *
import p4train as Q
TR, VA = development(1, .4)


# ---------------------------------------------------------------- settings
def test_settings_equal_the_original_definitions():
    import ast; src = ast.parse(open(f"{PROJECT}/step12_ablation.py", encoding="utf-8").read()); S = next(ast.unparse(n.value) for n in src.body if isinstance(n, ast.Assign) and n.targets[0].id == "SETTINGS"); S = eval(S, dict(FACTORS=list(FACTORS), list=list)); N = {"plain": "plain", "+ train mirror": "mirror", "+ test-time avg": "tta", "+ both mirror": "both", "+ space": "space", "+ edge": "edge", "+ pretrain": "pretrain", "+ per-type norm": "pertype", "everything": "everything"}
    assert len(S) == len(SETTINGS) == 9
    for name, kind, on in S: assert {f for f, v in SETTINGS[N[name]].items() if v} == set(on) and KIND[N[name]] == kind
def test_individual_settings_change_one_factor(): assert all(sum(v.values()) == 1 for k, v in SETTINGS.items() if KIND[k] == "individual")
def test_shared_runs_differ_only_in_averaging():
    for r, S in RUNS.items(): assert all({f: v for f, v in SETTINGS[s].items() if f != "tta"} == {f: v for f, v in SETTINGS[r].items() if f != "tta"} for s in S)
def test_space_features_are_removed_and_nothing_else():
    a = without_space(TR["X"]); assert (a[..., 9:] == 0).all() and np.array_equal(a[..., :9], TR["X"][..., :9]) and TR["X"][..., 9:].any()
def test_job_numbers():
    n = {s: [j["kind"] for j in jobs(s)] for s in STAGES}; assert (n["T10"].count("main"), n["T10"].count("pretrain"), n["T11"].count("main"), n["T11"].count("pretrain"), len(n["GB"])) == (2100, 350, 7000, 2800, 140) and len({folder(j) for j in jobs()}) == 12390


# --------------------------------------------------------------- mirroring
def test_mirror_changes_only_y_and_vy():
    a = torch.tensor(TR["X"][:200]); b = mirror(a); k = [i for i in range(11) if i not in (1, 3)]; assert torch.equal(a[..., k], b[..., k]) and torch.equal(b[..., [1, 3]], -a[..., [1, 3]]) and torch.equal(mirror(b), a)
def test_mirrored_distances_are_still_right():
    import step5_dataset as S5
    x = TR["X"][:50].copy(); x[..., [1, 3]] *= -1
    for w, o in zip(x, TR["X"][:50]): v = w.copy(); v[..., 9:] = 0; S5.add_space_features(v); assert np.abs(v[..., 9:] - o[..., 9:]).max() < 1e-4
def test_mirror_after_standardisation_is_not_a_pitch_mirror_unless_the_mean_is_zero():
    """The project mirrors standardised values. The y mean is small, so both orders are close, but they are not identical."""
    s = statistics(TR["X"], "plain"); assert abs(s["mu_p"][1] / s["sd_p"][1]) < .1 and abs(s["mu_p"][3] / s["sd_p"][3]) < .1
def test_missing_players_stay_missing_and_labels_stay_in_place():
    k = TR["X"][:, -1, 1:11, 8] < .5; assert k.any(); m = mirror(torch.tensor(prepare(TR["X"], "plain", statistics(TR["X"], "plain")))); assert (m[:, -1, 1:11][torch.tensor(k)] == 0).all()
def test_averaging_uses_the_same_player_order():
    torch.manual_seed(0); m = PassReceiverNet(edge_attention=False).to(DEV).eval(); st = statistics(TR["X"], "plain"); X = gpu(prepare(TR["X"][:64], "plain", st))
    with torch.no_grad(): a = scores(m, X, True); b = (m(X) + m(mirror(X))) / 2; c = scores(m, mirror(X), True)
    assert torch.allclose(a, b) and torch.allclose(a, c, atol=1e-5)


# --------------------------------------------------------------- isolation
@pytest.mark.parametrize("f", list(FOLDS))
def test_folds_are_isolated(f):
    tr, va, te = split(f); assert len({*tr, va, *te}) == 7 and len(tr) == 5
    for n in SIZES: s = subset(f, n); assert s == tr[:n] and va not in s and te[0] not in s
def test_common_passes(): d = [K4.match_arrays(m, o) for m in MATCHES for o in OFFSETS]; assert sum(len(x["y"]) for x in d) == 5 * 4226 and len({p for x in d for p in x["pass_id"]}) == 4226
def test_receiver_index_belongs_to_the_receiver():
    for m in MATCHES: d = K4.match_arrays(m, 1.2); assert (d["mate_slots"][np.arange(len(d["y"])), d["y"]] == d["receiver_slot"]).all()
def test_small_subsets_use_only_their_own_matches():
    a, _ = development(2, 0., 2); assert set(a["match"]) == set(split(2)[0][:2]); assert statistics(a["X"], "plain") != statistics(development(2, 0., 5)[0]["X"], "plain")
def test_windows_of_a_subset():
    a = windows(3, 1)[0]; w = T.windows(split(3)[0][0]); q = w["draw"][:, 1] < 2500; assert np.array_equal(a, w["X"][q])
    b = windows(3, 5)[0]; T._pw.clear(); assert np.array_equal(b, T.pretrain_data(3)[0])
def test_held_out_needs_a_finished_model(tmp_path):
    with pytest.raises(RuntimeError): held_out(1, 0., str(tmp_path))
def test_no_validation_or_test_match_in_a_configuration():
    for j in jobs("T11")[::97]: c = job_config(j); assert not {c["validation_match"], *c["test_matches"]} & set(c["training_matches"]) and len(c["training_matches"]) == j["n"]


# ---------------------------------------------------------------- training
def test_plain_setting_equals_the_original_training_function(tmp_path, monkeypatch):
    """Two epochs with experiment.fit_model and with run_main give the same validation accuracy."""
    monkeypatch.setattr(E, "DEVICE", DEV); monkeypatch.setattr(E, "batch_size", lambda *a: T_["batch_size"]); a, b = development(1, .4, 1); st = statistics(a["X"], "plain"); monkeypatch.setattr(C, "USE_EDGE_ATTENTION", False)
    m, i = E.fit_model(prepare(a["X"], "plain", st), a["y"], prepare(b["X"], "plain", st), b["y"], 3, epochs=2, augment=False, tta=False, use_pretrain=False); o = run_main(dict(stage="T11", run="plain", n=1, fold=1, offset=.4, seed=3, kind="main"), epochs=2, out=str(tmp_path)); W = load_pt(f"{tmp_path}/best.pt")["plain"]; assert all(torch.allclose(W[k], v.cpu(), atol=1e-6) for k, v in m.state_dict().items()) and o["selections"]["plain"]["best_epoch"] == i["selected_epoch"]
def test_shared_run_gives_the_same_plain_model_as_a_single_run(tmp_path):
    j = dict(stage="T10", run="plain", n=5, fold=1, offset=.4, seed=2, kind="main"); a = run_main(j, epochs=2, out=f"{tmp_path}/a"); old = RUNS["plain"]
    try: RUNS["plain"] = ("tta",); b = run_main(j, epochs=2, out=f"{tmp_path}/b")
    finally: RUNS["plain"] = old
    x, y = load_pt(f"{tmp_path}/a/best.pt")["tta"], load_pt(f"{tmp_path}/b/best.pt")["tta"]; assert all(torch.equal(x[k], y[k]) for k in x) and a["selections"]["tta"] == b["selections"]["tta"]
def test_edge_layer_is_unused_when_off():
    m = PassReceiverNet(edge_attention=False).eval(); X = torch.tensor(prepare(TR["X"][:16], "plain", statistics(TR["X"], "plain")))
    with torch.no_grad(): a = m(X); [p.add_(1) for p in m.edge.parameters()]; assert torch.equal(a, m(X))
def test_probabilities_and_absent_players():
    import p3eval as V; j = K4.match_arrays("J03WN1", .4); pr = j["mate_slots"] >= 0; assert (~pr).any(); m = PassReceiverNet(edge_attention=False).to(DEV).eval(); p = V.softmax_present(predict(m, j["X"], "tta", statistics(TR["X"], "plain")), pr); assert np.allclose(p.sum(1), 1) and (p[~pr] == 0).all()


# --------------------------------------------------- nothing after the cutoff
FILT = ("causal9", *FILTERS)
def rebuilt(raw, match, filt, o, rows, noise=None):
    """Tensors of some passes, built again from raw frames. With noise, every frame after the cutoff is replaced first."""
    import prepare_filters as PF
    d = K4.match_arrays(match, o, filt); t = K3._seen["table"].loc[match].loc[d["pass_row"][rows]]; X = []
    for r in t.to_dict("records"):
        h, mine = r["half"], r["team_slot"]; cut = int(r["sync_frame"]) - PF.FR[o]; lo = max(0, cut - 600); at = cut - lo; q = {k: raw[h][k][lo:cut + 60].copy() for k in ("Home", "Away", "Ball")}
        if noise is not None:
            for v in q.values(): v[at + 1:] = noise.uniform(-500, 500, v[at + 1:].shape)
        c, a = PF.cut_clean({h: q}, h, at) if filt == "cutoff_aware" else ({k: PF.K2.smooth(v, filt) for k, v in q.items()}, at); x, y, _, st = PF.PP.build_window(c, float(raw[h]["sign_past"][cut]) * (1 if mine == "Home" else -1), int(r["passer_slot"]), int(r["recipient_slot"]), mine, "Away" if mine == "Home" else "Home", a, a, PF.PP.OFFSETS_CORRECTED); assert st == "ok"; X.append(x)
    return d, np.stack(X)
@pytest.fixture(scope="module")
def raw():
    import prepare_filters as PF
    return {m: PF.PP.load_raw(m) for m in ("J03WN1",)}
@pytest.mark.parametrize("filt", FILT)
@pytest.mark.parametrize("o", OFFSETS)
def test_later_frames_change_nothing(raw, filt, o):
    import p3eval as V
    m = "J03WN1"; rng = np.random.default_rng(5); n = len(K4.match_arrays(m, o)["y"]); rows = np.sort(rng.choice(n, 25, replace=False)); d, a = rebuilt(raw[m], m, filt, o, rows); _, b = rebuilt(raw[m], m, filt, o, rows, rng); assert np.abs(a - d["X"][rows]).max() < 1e-3 and np.array_equal(a, b)
    assert np.array_equal(Q.boosting_features(a, "GB2"), Q.boosting_features(b, "GB2")); s = lambda x: V.rules(dict(X=x, mate_slots=d["mate_slots"][rows], y=d["y"][rows])); assert all(np.array_equal(s(a)[k], s(b)[k]) for k in V.RULES)
    torch.manual_seed(1); net = PassReceiverNet().to(DEV).eval(); st = statistics(TR["X"], "everything"); assert np.array_equal(predict(net, a, "everything", st), predict(net, b, "everything", st))
def test_side_of_attack_uses_past_frames_only(raw):
    h = raw["J03WN1"]["firstHalf"]; import common; slot, _ = common.goalkeeper_slot(raw["J03WN1"]["_match"]["xy"]["firstHalf"]["Home"], raw["J03WN1"]["_match"]["teamsheets"]["Home"].teamsheet); g = h["Home"][:, slot, 0].copy(); g[5001:] = 999.; ok = ~np.isnan(g); assert np.array_equal(-np.sign(np.cumsum(np.where(ok, g, 0.)))[:5001], h["sign_past"][:5001])


# ------------------------------------------------------------------- queue
def test_configuration_hash_separates_jobs(): H = [config_hash(job_config(j)) for j in jobs()[::41]]; assert len(set(H)) == len(H)
def test_a_changed_configuration_is_not_accepted(tmp_path, monkeypatch):
    import p5core as K; monkeypatch.setattr(K, "CKPT", str(tmp_path)); j = next(j for j in jobs("T10") if j["kind"] == "main"); d = K.folder(j); os.makedirs(d); dump(f"{d}/done.json", dict(config_hash="x", file="best.pt")); assert not K.is_done(j); dump(f"{d}/done.json", dict(config_hash=config_hash(job_config(j)), file="best.pt", sha256="0")); assert K.is_done(j) and not K.is_done(j, deep=True)
def test_phase_3_and_4_reference_models_are_unchanged():
    A = load(f"{P3}/phase_04_experiment_manifest.json")["frozen_models"]; assert len(A) >= 350
    for i in list(A)[::50]: assert sha(f"{P3}/checkpoints/{i}/best.pt") == A[i]
def test_protocol_has_its_checksum(): assert protocol()["statistics"]["unit"].startswith("match")
