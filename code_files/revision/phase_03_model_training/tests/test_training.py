"""Model, training, checkpoints, isolation of matches. CPU, small runs, no result of a held-out match."""
import json, os, numpy as np, pytest, torch
import p3core as K, p3train as T
J = dict(kind="main", fold=1, offset=0.4, seed=0, encoder_seed=0); J["id"] = K.job_id(**J); Q = dict(kind="pretrain", fold=1, offset=0.4, seed=0); Q["id"] = K.job_id(**Q)


@pytest.fixture(scope="module")
def small():
    """Fold 1 with 500 training and 200 validation passes; every match that is read is written down."""
    mp = pytest.MonkeyPatch(); seen = []; real = K.match_arrays
    def f(m, o, population="common"): seen.append(m); d = real(m, o, population); n = 100 if m != K.split(1)[1] else 200; return {k: v[:n] for k, v in d.items()}
    mp.setattr(K, "match_arrays", f); yield seen; mp.undo()


@pytest.fixture(scope="module")
def run(small, tmp_path_factory): d = str(tmp_path_factory.mktemp("run")); return d, T.run_main(J, epochs=3, encoder=None, out=d)
@pytest.fixture(scope="module")
def data(): return K.development(1, 0.4)


def test_model_size_and_output_shape(): m = T.PassReceiverNet(); assert T.count_params(m) == 35909 and m(torch.zeros(2, 13, 23, 11)).shape == (2, 10)
def test_tensor_shape_and_flags(data):
    X = data[0]["X"]; assert X.shape[1:] == (13, 23, 11) and np.isfinite(X).all() and (X[:, :, 0, 7] == 1).all() and (X[:, :, 1:, 7] == 0).all() and (X[:, :, 22, 6] == 1).all() and (X[:, :, 12:, 4] == 0).all()
def test_derived_features(data):
    f = data[1]["X"][:, -1].astype(float); p = f[..., 8] > .5; b = np.linalg.norm(f[..., :2] - f[:, 22:23, :2], axis=2); assert np.abs(b - f[..., 10])[p].max() < 1e-3; o = f[:, 11:22]; op = o[..., 8] > .5; d = np.linalg.norm(f[:, 1:11, None, :2] - o[:, None, :, :2], axis=3); d[~np.broadcast_to(op[:, None], d.shape)] = np.inf; k = p[:, 1:11]; assert np.abs(d.min(2) - f[:, 1:11, 9])[k].max() < 1e-3
def test_absent_players_get_zero_probability(data):
    X = torch.tensor(data[1]["X"][:200]); pr = X[:, -1, 1:11, 8] > .5; p = T.PassReceiverNet()(X).softmax(1); assert (p[~pr] == 0).all() and torch.allclose(p.sum(1), torch.ones(200), atol=1e-5)
def test_absent_players_do_not_influence_the_others():
    torch.manual_seed(0); X = torch.randn(4, 13, 23, 11); X[..., 8] = 1; X[:, :, 5] = 0; Z = X.clone(); Z[:, :, 5, :8] = 9.; m = T.PassReceiverNet().eval(); a, b = m(X), m(Z); k = [i for i in range(10) if i != 4]; assert torch.allclose(a[:, k], b[:, k], atol=1e-5)
def test_receiver_name_does_not_change_the_input():
    PP = T.PP; raw = PP.load_raw("J03WN1"); s = PP.smooth(raw["firstHalf"], "causal"); t = 5000; h = np.where(~np.isnan(s["Home"][0][t, :, 0]))[0]; a, b = (PP.build_window(s, 1., h[0], h[i], "Home", "Away", t, t, PP.OFFSETS_CORRECTED) for i in (1, 4)); assert np.array_equal(a[0], b[0]) and a[1] != b[1]; T.raw = raw
def test_future_frames_do_not_change_a_pretraining_window():
    import copy; PP = T.PP; raw = T.raw["firstHalf"]; t = 5000; cut = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in raw.items()}
    for k in ("Home", "Away", "Ball"): cut[k][t + 1:] = 77.
    a, b = (PP.smooth(r, "causal") for r in (raw, cut)); h = np.where(~np.isnan(a["Home"][0][t, :, 0]))[0]; w = [PP.build_window(s, 1., h[0], h[1], "Home", "Away", t, t, PP.OFFSETS_CORRECTED)[0] for s in (a, b)]; assert np.array_equal(*w)
def test_pretraining_target_is_separate_and_in_the_future(): w = T.windows("J03WN1"); assert w["X"].shape[1:] == (13, 23, 11) and w["Y"].shape[1:] == (23, 2) and np.linalg.norm(w["Y"][:, 0], axis=1).max() < 15
def test_pretraining_reads_only_training_matches(monkeypatch):
    seen = []; r = T.windows; monkeypatch.setattr(T, "windows", lambda m: (seen.append(m), {k: v[:300] if v.ndim else v for k, v in r(m).items()})[1]); T._pw.clear(); T.pretrain_data(3); T._pw.clear(); assert seen == K.split(3)[0]
def test_standardisation_uses_training_matches_only(data):
    s = T.E.fit_normaliser(data[0]["X"]); assert s == T.statistics_for(1, 0.4); X = data[0]["X"]; b = X[:, :, 22, 0].astype(float); assert abs(b.mean() - s["mu_b"][0]) < 1e-3 and abs(b.std() - s["sd_b"][0]) < 1e-3; assert s != T.E.fit_normaliser(data[1]["X"])
def test_mirror_keeps_labels_and_flips_the_width(): X = torch.randn(3, 13, 23, 11); M = T.mirror(X); assert torch.equal(M[..., 1], -X[..., 1]) and torch.equal(M[..., 3], -X[..., 3]) and torch.equal(M[..., [0, 2, 4, 5, 6, 7, 8, 9, 10]], X[..., [0, 2, 4, 5, 6, 7, 8, 9, 10]]) and torch.equal(T.mirror(M), X)
def test_cross_entropy_by_hand(): z = torch.tensor([[2., 1., -1e9]]); assert abs(float(torch.nn.functional.cross_entropy(z, torch.tensor([1]))) - np.log(1 + np.e)) < 1e-6
def test_gradients_reach_every_parameter_and_weights_move(data):
    m = T.PassReceiverNet(); o = torch.optim.Adam(m.parameters(), lr=1e-3); b = [p.detach().clone() for p in m.parameters()]; s = T.E.fit_normaliser(data[0]["X"]); X = torch.tensor(T.E.apply_normaliser(data[0]["X"][:64], s)); torch.nn.functional.cross_entropy(m(X), torch.tensor(data[0]["y"][:64])).backward(); free = ('head.2.bias', 'edge.2.bias'); g = {k: float(p.grad.abs().sum()) for k, p in m.named_parameters()}; assert all(g.pop(k) < 1e-5 for k in free) and g.pop('edge.0.bias') >= 0 and min(g.values()) > 1e-6; o.step(); assert all(not torch.equal(x, p) for x, (k, p) in zip(b, m.named_parameters()) if k not in free)          # these two add the same number to every score, so a softmax removes them; edge.0.bias: see model_architecture_summary.md
def test_batch_order_equals_the_original_data_loader():
    from torch.utils.data import DataLoader, TensorDataset; torch.manual_seed(5); a = [torch.cat([b[0] for b in DataLoader(TensorDataset(torch.arange(50)), batch_size=7, shuffle=True)]) for _ in range(3)]; torch.manual_seed(5); assert all(torch.equal(x, T.epoch_order(50)) for x in a)
def test_training_equals_the_original_function(run, small):
    tr, va = K.development(1, 0.4); s = T.E.fit_normaliser(tr["X"]); a, b = (T.E.apply_normaliser(d["X"], s) for d in (tr, va)); C = T.C; old = C.EPOCHS; m, i = T.E.fit_model(a, tr["y"], b, va["y"], 0, epochs=3, use_pretrain=False); h = run[1]["history"]
    if T.E.fit_model.__globals__["DEVICE"].type == "cpu": assert np.allclose([x["val_loss"] for x in i["history"]], [x["val_loss"] for x in h], atol=1e-5)
    assert [x["val_top1"] for x in i["history"]] == pytest.approx([x["val_top1"] for x in h], abs=.06)
def test_held_out_match_is_never_read_in_training(run, small): assert K.split(1)[2][0] not in small and set(small) == set(K.split(1)[0] + [K.split(1)[1]]) and "test" not in json.dumps(run[1]["history"])
def test_held_out_data_need_a_frozen_checkpoint(tmp_path):
    with pytest.raises(RuntimeError): K.held_out(1, 0.4, str(tmp_path))
def test_same_seed_same_result_other_seed_other_result(run, small, tmp_path):
    a = T.load_pt(run[0] + "/best.pt"); T.run_main(J, epochs=3, encoder=None, out=str(tmp_path / "a")); b = T.load_pt(str(tmp_path / "a/best.pt")); assert all(torch.equal(a[k], b[k]) for k in a); T.run_main(J | dict(seed=1), epochs=1, encoder=None, out=str(tmp_path / "c")); c = T.load_pt(str(tmp_path / "c/best.pt")); assert any(not torch.equal(a[k], c[k]) for k in a)
def test_resume_is_exact(run, small, tmp_path):
    d = str(tmp_path); assert T.run_main(J, epochs=3, encoder=None, out=d, stop_after=2) is None; r = T.run_main(J, epochs=3, encoder=None, out=d); a, b = T.load_pt(run[0] + "/best.pt"), T.load_pt(d + "/best.pt"); assert r["resumed"] == 1 and all(torch.equal(a[k], b[k]) for k in a) and [h["train_loss"] for h in r["history"]] == [h["train_loss"] for h in run[1]["history"]]
def test_best_checkpoint_is_the_first_best_epoch(run, small): h = [x["val_top1"] for x in run[1]["history"]]; assert run[1]["best_epoch"] == int(np.argmax(h)); m, s, i = T.load_model(run[0]); va = K.development(1, 0.4)[1]; assert (T.logits(m, s, va["X"]).argmax(1) == va["y"]).mean() == pytest.approx(max(h), abs=1e-6)
def test_early_stopping_after_eight_epochs_without_gain(small, tmp_path, monkeypatch):
    monkeypatch.setattr(T.torch.optim, "Adam", lambda p, lr: torch.optim.SGD(p, lr=0.)); r = T.run_main(J, encoder=None, out=str(tmp_path)); assert r["stopped_early"] and r["best_epoch"] == 0 and r["epochs_run"] == 9
def test_damaged_checkpoint_is_found(run, tmp_path):
    f = str(tmp_path / "x.pt"); T.save_pt(f, dict(a=torch.ones(3))); assert T.load_pt(f) is not None; b = bytearray(open(f, "rb").read()); b[len(b) // 2] ^= 255; open(f, "wb").write(b); assert T.load_pt(f) is None and T.load_pt(str(tmp_path / "none.pt")) is None
def test_invalid_numbers_stop_the_run():
    with pytest.raises(FloatingPointError): T.checks(None, torch.tensor([[float("nan"), 1.]]), torch.tensor([[True, True]]))
def test_original_weights_and_caches_are_blocked():
    for f in (T.E._pretrained_state, T.E.load_split, T.E.get_or_train):
        with pytest.raises(RuntimeError): f()
    s = "".join(open(os.path.join(os.path.dirname(K.__file__), n), encoding="utf-8").read() for n in ("p3core.py", "p3train.py")); assert "pretrained_encoder.pt" not in s and "work/checkpoints" not in s
