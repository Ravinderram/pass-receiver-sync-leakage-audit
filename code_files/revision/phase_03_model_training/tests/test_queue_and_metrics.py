"""Folds, queue bookkeeping, metrics, agreement with Phase 2, statistics."""
import json, os, numpy as np, pandas as pd, pytest
import p3core as K, p3eval as V


def test_protocol_and_manifest_checksums(): assert K.PR["seeds"] == list(range(10)) and K.MAN["candidate_offsets_s"] is not None and K.sha(f"{K.ROOT}/phase_03_experimental_protocol.json") == open(f"{K.CONF}/protocol.sha256").read()
def test_changed_tensor_is_refused(monkeypatch):
    monkeypatch.setattr(K, "_seen", {}); monkeypatch.setattr(K, "sha", lambda f: "0")
    with pytest.raises(RuntimeError): K.match_arrays("J03WN1", 0.4)
def test_folds_are_separate_and_every_match_is_held_out_once():
    for f in K.FOLDS: tr, va, te = K.split(f); assert len(tr) == 5 and len({*tr, va, *te}) == 7
    assert sorted(K.split(f)[2][0] for f in K.FOLDS) == sorted(K.MATCHES)
def test_job_list(): n = pd.DataFrame(K.jobs()); m = n[n.kind == "main"]; assert len(n) == 745 and n.id.is_unique and (m.fold != "original").sum() == 350 and (m.fold == "original").sum() == 6 and len({K.config_hash(K.job_config(j)) for j in K.jobs()}) == 745
def test_encoder_comes_before_its_model(): p = {j["id"]: i for i, j in enumerate(K.jobs())}; assert all(p[K.job_config(j)["encoder"]] < p[j["id"]] for j in K.jobs() if j["kind"] == "main")
def test_encoder_has_the_same_training_matches(): c = {j["id"]: K.job_config(j) for j in K.jobs()}; assert all(c[v["encoder"]]["training_matches"] == v["training_matches"] and c[v["encoder"]]["offset"] == v["offset"] for v in c.values() if v["kind"] == "main")
def test_registry_recovers_finished_and_interrupted_jobs(tmp_path, monkeypatch):
    for n in ("ROOT", "RES", "CKPT", "ENC"): monkeypatch.setattr(K, n, str(tmp_path / n))
    monkeypatch.setattr(K, "REG", str(tmp_path / "r.json")); a, b, c = K.jobs()[:3]; r = K.Registry(); r.set(a["id"], "RUNNING"); K.atomic(f"{K.folder(b)}/x", b"1"); d = dict(file="x", sha256=K.sha(f"{K.folder(b)}/x"), config_hash=K.config_hash(K.job_config(b)), seconds=1); K.dump(f"{K.folder(b)}/done.json", d); r.set(c["id"], "COMPLETED"); r = K.Registry().reconcile(); assert (r.d[a["id"]]["status"], r.d[b["id"]]["status"], r.d[c["id"]]["status"]) == ("INTERRUPTED", "COMPLETED", "PENDING")
    K.atomic(f"{K.folder(b)}/x", b"2"); assert K.is_done(b) and not K.is_done(b, deep=True); K.dump(f"{K.folder(b)}/done.json", d | dict(config_hash="other")); assert not K.is_done(b)
def test_only_one_queue(tmp_path, monkeypatch): monkeypatch.setattr(K, "ROOT", str(tmp_path)); a, b = K.Lock(), K.Lock(); assert a.acquire() and not b.acquire() and b.held(); a.release(); assert not b.held()
def test_metrics_by_hand():
    p = np.array([[.6, .3, .1], [.2, .5, .3]]); y = np.array([0, 2]); m = V.metrics(p, y, np.ones((2, 3), bool)); assert m["top1"] == .5 and m["top2"] == 1 and m["mrr"] == .75 and m["mean_rank"] == 1.5 and m["nll"] == pytest.approx(-(np.log(.6) + np.log(.3)) / 2) and m["brier"] == pytest.approx(((.16 + .09 + .01) + (.04 + .25 + .49)) / 2) and m["ece"] == pytest.approx(.5 * .4 + .5 * .5)
def test_probabilities_are_normalised(): p = V.softmax_present(np.array([[1., 2., -1e9]]), np.array([[True, True, False]])); assert p.sum() == pytest.approx(1) and p[0, 2] == 0
def test_rules_equal_phase_2():
    d = K.match_arrays("J03WN1", 0.2); P = pd.read_csv(f"{K.P2}/per_pass_probe_predictions.csv", encoding="utf-8-sig"); P = P[(P.lead == 5)].set_index("pass_id").loc[d["pass_id"]]; R = V.rules(d)
    for k in V.RULES: assert (d["mate_slots"][np.arange(len(P)), R[k]] == P[f"{k}_slot"].to_numpy()).all()
def test_same_passes_at_every_offset(): a = [K.match_arrays("J03WOH", o)["pass_id"] for o in K.OFFSETS]; assert all((x == a[0]).all() for x in a)
def test_boosting_is_a_probability_and_ignores_the_ball(small=300):
    from sklearn.ensemble import HistGradientBoostingClassifier as H; import step7_baselines as B; d = K.match_arrays("J03WN1", 0.4); X, y = d["X"][:small], d["y"][:small]; F = B.candidate_features(X); t = np.zeros((small, 10), int); t[np.arange(small), y] = 1; k = B.present_mask(X); m = {0: H(max_iter=20, random_state=0).fit(F[k], t[k])}; p = V.boosting_prob(m, X, 0); assert np.allclose(p.sum(1), 1) and (p[~k] == 0).all(); Z = X.copy(); Z[:, :, 22] = 0; assert np.array_equal(p, V.boosting_prob(m, Z, 0))
def test_seeds_are_averaged_before_matches(): d = pd.DataFrame(dict(offset_s=0., match_id=["a", "a", "b"], top1=[.2, .4, .9])); assert V.by_match(d, ["top1"]).top1.mean() == pytest.approx(.6)
def test_statistics(): assert V.K2.sign_flip(np.ones(7)) == pytest.approx(2 / 128) and list(V.K2.holm([.01, .04, .03])) == pytest.approx([.03, .06, .06]); lo, hi = V.K2.bootstrap(np.full(7, 2.)); assert lo == hi == 2
def test_training_code_does_not_open_held_out_matches(): s = open(os.path.join(os.path.dirname(K.__file__), "p3train.py"), encoding="utf-8").read(); r = open(os.path.join(os.path.dirname(K.__file__), "run_phase_03.py"), encoding="utf-8").read(); assert "held_out(" not in s and "held_out(" not in r and "[2]" not in s.split("def run_main")[1].split("def load_model")[0]
RES = f"{K.ROOT}/out_of_fold_predictions.parquet"; done = pytest.mark.skipif(not os.path.exists(RES), reason="the training is not finished")
@done
def test_every_pass_offset_seed_exactly_once(): d = pd.read_parquet(RES, columns=["pass_id", "offset_s", "seed", "receiver_rank", "top1", "predicted_id", "receiver_id"]); assert len(d) == 211300 and not d.duplicated(["pass_id", "offset_s", "seed"]).any() and ((d.predicted_id.astype(str) == d.receiver_id.astype(str)) == d.top1).all()
@done
def test_summary_tables_follow_from_the_predictions(): d = pd.read_parquet(RES, columns=["match_id", "offset_s", "seed", "top1"]); a = d.groupby(["offset_s", "match_id", "seed"], observed=True).top1.mean().groupby(level=[0, 1], observed=True).mean().groupby(level=0).mean(); b = pd.read_csv(f"{K.ROOT}/per_offset_results.csv", encoding="utf-8-sig").set_index("offset_s").model_top1; assert np.allclose(a, b)
@done
def test_all_jobs_completed_with_correct_checksums(): assert all(K.is_done(j, deep=True) for j in K.jobs())
@done
def test_cross_offset_diagonal_equals_main_results(): c = pd.read_csv(f"{K.ROOT}/cross_offset_top1_matrix.csv", encoding="utf-8-sig").set_index("train_offset_s").to_numpy(); b = pd.read_csv(f"{K.ROOT}/per_offset_results.csv", encoding="utf-8-sig").model_top1; assert np.allclose(np.diag(c), b)
