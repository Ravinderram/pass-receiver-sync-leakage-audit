"""Jobs, protocol, queue, metrics and statistics. No training."""
import collections, itertools, json, os, subprocess, sys, numpy as np, pandas as pd, pytest
import p4core as K, run_phase_04 as R, p3eval as V


def test_protocol_and_amendment_have_their_checksum(monkeypatch):
    K.protocol(); K.amendment(); monkeypatch.setattr(K, "sha", lambda f: "0")
    with pytest.raises(RuntimeError): K.protocol()
def test_job_numbers():
    J = K.jobs(); n = collections.Counter((j["exp"], j["kind"]) for j in J); assert len(J) == len({j["id"] for j in J}) == 5201 and all(n[e, "main"] == 350 for e in ("R1", "R2", "R3", "R4", "R5", "R6")) and sum(n[e, "pretrain"] for e in ("R1", "R2", "R3", "R4", "R5")) == 1750 and n["R6", "pretrain"] == 0 and sum(n[f"S1_{f}", "main"] for f in K.FILTERS) == 420
def test_every_experiment_has_all_folds_offsets_and_seeds():
    for e in ("R1", "R2", "R3", "R4", "R5", "R6"): assert {(j["fold"], j["offset"], j["seed"]) for j in K.jobs() if j["exp"] == e and j["kind"] == "main"} == set(itertools.product(range(1, 8), K.OFFSETS, range(10)))
def test_order_of_sub_phases(): s = [K.spec(j)["sub"] for j in K.jobs()]; assert s == sorted(s)
def test_configuration_hash_separates_experiments():
    b = dict(kind="main", fold=1, offset=0.0, seed=0, encoder_seed=0); h = [K.config_hash(K.job_config(b | dict(exp=e))) for e in K.EXPS]; assert len(set(h)) == len(h); c = K.job_config(b | dict(exp="R1")); assert c["ablation"] == "R1" and c["protocol"] == K.sha(f"{K._H}/phase_04_experimental_protocol.json")[:16]
def test_extra_keys_do_not_change_the_hash(): j = K.jobs()[0]; assert K.config_hash(K.job_config(j)) == K.config_hash(K.job_config(j | dict(sub="4A", enc=None)))


@pytest.fixture
def mini(tmp_path, monkeypatch):
    """A queue with seven small jobs in its own folder; training is replaced by a function that writes a result."""
    import types; ex = {"R1": K.E_("4A", "R1", off=(0.0,), seeds=(0,))}; monkeypatch.setattr(K, "EXPS", ex); monkeypatch.setattr(K, "GBS", {})
    for m in (K, R):
        for k in ("CKPT", "ENC", "RES", "LOGS"): monkeypatch.setattr(m, k, str(tmp_path / k))
        monkeypatch.setattr(m, "ROOT", str(tmp_path)); monkeypatch.setattr(m, "EXPS", ex); monkeypatch.setattr(m, "GBS", {})
    monkeypatch.setattr(R, "PROG", str(tmp_path / "p.json")); os.makedirs(tmp_path / "LOGS"); ran = []; bad = set()
    def run(j, report=None):
        ran.append(j["id"])
        if j["id"] in bad: raise ValueError("planned failure")
        K.atomic(f"{K.folder(j)}/x.pt", "x"); d = dict(file="x.pt", sha256=K.sha(f"{K.folder(j)}/x.pt"), config_hash=K.config_hash(K.job_config(j)), seconds=1.0); K.dump(f"{K.folder(j)}/done.json", d); return d
    monkeypatch.setitem(sys.modules, "p4train", types.SimpleNamespace(run=run)); monkeypatch.setenv("P4_MIN_RAM", "0"); q = R.Lock(); assert q.acquire(); yield ran, bad; q.release()
def test_queue_runs_every_job_once_and_skips_finished_jobs(mini):
    assert R.worker("gpu", "4A") == 0 and len(mini[0]) == 14 == len(set(mini[0])); assert R.worker("gpu", "4A") == 0 and len(mini[0]) == 14; s = R.State(); assert not s.open("4A") and not s.bad() and len(s.r) == 14; s.progress("TRAINING", "4A"); p = K.load(R.PROG); assert p["completed"] == 14 and p["percent"] == 100
def test_result_of_another_configuration_is_not_accepted(mini):
    R.worker("gpu", "4A"); j = K.jobs()[0]; f = f"{K.folder(j)}/done.json"; d = K.load(f); K.dump(f, d | dict(config_hash="x")); assert not K.is_done(j) and R.State().open("4A") == [j["id"]]; K.dump(f, d); K.atomic(f"{K.folder(j)}/x.pt", "damaged"); assert K.is_done(j) and not K.is_done(j, deep=True)
def test_failures_are_logged_and_repeated_three_times(mini, tmp_path):
    j = K.jobs()[0]; mini[1].add(j["id"]); assert [R.worker("gpu", "4A") for _ in range(4)] == [1, 1, 1, 0]; s = R.State(); assert s.status(j["id"]) == "FAILED" and s.status(j["id"].replace("pretrain", "main")) == "BLOCKED" and len(s.bad("4A")) == 2 and not s.open("4A"); assert open(tmp_path / "failed_experiments.log").read().count("planned failure") >= 3; s.export(); g = pd.read_csv(tmp_path / "experiment_registry.csv", encoding="utf-8-sig"); assert (g.status == "FAILED").sum() == 1 and g.error.str.contains("planned failure").sum() == 1
def test_low_memory_stops_the_worker(mini, monkeypatch): monkeypatch.setenv("P4_MIN_RAM", "99999999"); assert R.worker("gpu", "4A") == 75 and not mini[0]
def test_second_queue_and_second_worker_are_refused(mini):
    c = f"import os,sys; sys.path.insert(0, {K.HERE!r}); import p4core as K; K.ROOT={K.ROOT!r}; print(K.Lock().acquire())"; assert subprocess.run([sys.executable, "-B", "-c", c], capture_output=True, text=True).stdout.strip() == "False"
def test_worker_stops_without_a_queue(mini, monkeypatch): monkeypatch.setattr(R, "Lock", lambda n="queue.lock": type("L", (), dict(acquire=lambda s: True, held=lambda s: n != "queue.lock"))()); assert R.worker("gpu", "4A") == 4 and not mini[0]


# metrics and statistics
def test_metrics_by_hand():
    p = np.array([[.5, .3, .2], [.1, .2, .7]]); y = np.array([1, 2]); m = V.metrics(p, y, p > 0); assert m["top1"] == .5 and m["top2"] == 1 and m["mrr"] == .75 and m["mean_rank"] == 1.5 and m["nll"] == pytest.approx(-(np.log(.3) + np.log(.7)) / 2)
@pytest.fixture(scope="module")
def AN(): import analyse; return analyse
def test_pairs_need_the_same_passes_folds_and_seeds(AN):
    a = pd.DataFrame([dict(match_id=m, offset_s=0.0, seed=s, passes=10, top1=.5 + s / 10) for m in K.MATCHES for s in range(3)]); b = a.assign(top1=a.top1 - .1); d = AN.paired(a, b, 0.0); assert len(d) == 7 and np.allclose(d, 10); assert np.allclose(AN.paired(a, b[b.seed < 2].copy(), 0.0, seeds=(0, 1)), 10)
    with pytest.raises(AssertionError): AN.paired(a, b[b.seed < 2], 0.0)
    with pytest.raises(AssertionError): AN.paired(a, b.assign(passes=9), 0.0)
def test_seeds_are_averaged_inside_a_match_first(AN):
    g = np.random.default_rng(0); a = pd.DataFrame([dict(match_id=m, offset_s=0.0, seed=s, passes=10 + i, top1=g.random()) for i, m in enumerate(K.MATCHES) for s in range(10)]); b = a.assign(top1=g.random(70)); d = AN.paired(a, b, 0.0); assert d.loc[K.MATCHES[2]] == pytest.approx(100 * (a.top1 - b.top1)[a.match_id == K.MATCHES[2]].mean()) and AN.describe(d)["mean_points"] == pytest.approx(d.mean())
def test_statistics_by_hand(AN):
    d = pd.Series([1., 2, 3, 4, 5, 6, 7], index=K.MATCHES); s = AN.describe(d); assert s["p_sign_flip"] == 2 / 128 and s["matches_positive"] == 7 and s["matches_negative"] == 0 and s["bootstrap_low"] < 4 < s["bootstrap_high"] and AN.describe(-d)["matches_negative"] == 7; assert AN.K2.holm([.01, .04, .03]).tolist() == pytest.approx([.03, .06, .06])
def test_consistency_wording_follows_the_protocol(AN): assert AN.describe(pd.Series([1., 2, 3, 4, 5, 6, 7]))["reading"] == "consistent" and AN.describe(pd.Series([-1., 2, 3, 4, 5, 6, 7]))["reading"] == "uncertain"
def test_families_are_those_of_the_protocol(AN): assert {k: len(v) for k, v in AN.FAMILIES().items()} == dict(A=5, B=5, C=5, D=5, E=5, F=3)
@pytest.mark.parametrize("e", ["R1", "R2", "R3", "R4", "R5", "R6"])
def test_predictions_are_complete_and_aligned(e):
    f = f"{K.PRED}/{e}.parquet"
    if not os.path.exists(f): pytest.skip("not evaluated yet")
    d = pd.read_parquet(f, columns=["pass_id", "offset_s", "seed", "receiver_index", "fold"]); r = pd.read_parquet(f"{K.P3}/out_of_fold_predictions.parquet", columns=["pass_id", "offset_s", "seed", "receiver_index", "fold"]); k = ["pass_id", "offset_s", "seed"]; d, r = (x.astype({"pass_id": str}).sort_values(k).reset_index(drop=True) for x in (d, r)); assert len(d) == 211300 and (d[k + ["receiver_index", "fold"]].to_numpy() == r[k + ["receiver_index", "fold"]].to_numpy()).all()
@pytest.mark.parametrize("e", ["R1", "R2", "R3", "R4", "R5", "R6"])
def test_cross_offset_tables_are_complete(e):
    f = f"{K.PRED}/cross_{e}.parquet"
    if not os.path.exists(f): pytest.skip("not evaluated yet")
    d = pd.read_parquet(f, columns=["pass_id", "train_offset_s", "test_offset_s", "seed"]); g = d.groupby(["train_offset_s", "test_offset_s", "seed"], observed=True).pass_id.nunique(); assert len(g) == 250 and (g == 4226).all() and len(d) == 4226 * 250
