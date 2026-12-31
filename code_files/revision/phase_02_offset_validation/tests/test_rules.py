"""Selection rule, probes, statistics, folds, protocol: synthetic cases with known answers."""
import hashlib, itertools, json, os
import numpy as np, pandas as pd, pytest
import p2core as K
G = [0, 5, 10, 20, 30]


def rows(tab, offsets=G, n=100):
    """Per-pass rows whose excess per match and offset is exactly `tab` (multiples of 0.01)."""
    R = []
    for m, e in tab.items():
        for l, d in zip(offsets, e):
            b, a = np.zeros(n), np.zeros(n); a[:30] = 1; b[:30 + round(100 * d)] = 1; R.append(pd.DataFrame(dict(match_id=m, lead=l, ball_direction_hit=b, nearest_teammate_hit=a)))
    return pd.concat(R, ignore_index=True)


# ---- 1 offset to frame
def test_offset_to_frame():
    assert [K.frames_of(s) for s in (0, .2, .4, .8, 1.2, .04, .28, 1.16)] == [0, 5, 10, 20, 30, 1, 7, 29] and K.PRIMARY == G and K.FINE == list(range(31))
    with pytest.raises(ValueError): K.frames_of(.41)


# ---- 17, 18 selection rule
@pytest.mark.parametrize("e,want", [([.2, 0, 0, -.1, 0], 5), ([.3, .1, -.01, 0, -.02], 10), ([.3, .2, .1, 0, -.1], 20), ([.3, .2, .1, .05, .01], None), ([.2, -.05, -.05, .03, .01], None), ([.2, -.05, .03, -.01, 0], 20), ([0] * 5, 0)],
                         ids=["ends at 0.2", "ends at 0.4", "ends at 0.8", "never ends", "falls then rises again", "rises once, then stays", "never there"])
def test_selection_rule(e, want):
    assert K.select_offset(np.tile(e, (6, 1)), G) == want


def test_conflicting_matches_use_the_equal_weight_mean():
    assert K.select_offset([[.3, .2, .2, .2, .2], [.3, -.3, -.3, -.3, -.3]], G) == 5
    r = pd.concat([rows({"A": [.3, .2, .2, .2, .2]}, n=1000), rows({"B": [.3, -.3, -.3, -.3, -.3]})]); r.loc[(r.match_id == "A"), "ball_direction_hit"] = 1.0    # the larger match must not dominate
    assert K.select_for(r, ["A", "B"], G) is None
    assert K.select_for(rows({"A": [.3, .1, .1, .1, .1], "B": [.3, -.1, -.1, -.1, -.1]}), ["A", "B"], G) == 5


def test_tolerance_and_missing_values():
    e = np.tile([.12, .045, .048, .039, .027], (6, 1)); assert [K.select_offset(e, G, t) for t in (0, .01, .02, .03, .05)] == [None, None, None, 30, 5]
    with pytest.raises(ValueError): K.select_offset([[.1, np.nan]], [0, 5])
    with pytest.raises(ValueError): K.select_offset([[.1, .1]], [5, 0])


# ---- 5-8 folds and label independence
def test_folds():
    o, i = K.outer_folds(), K.inner_folds(); assert len(o) == 7 and len(i) == 42 and sorted(f["test"] for f in o) == sorted(K.MATCHES)
    assert all(f["test"] not in f["development"] and len(f["development"]) == 6 for f in o)
    assert all(len({f["outer_test"], f["validation"], *f["development"]}) == 7 and len(f["development"]) == 5 for f in i)
    for f in o: assert sorted(x["validation"] for x in i if x["outer_fold"] == f["fold"]) == sorted(f["development"])


@pytest.fixture(scope="module")
def real():
    a = pd.read_pickle(f"{K.RES}/pred_main.pkl"); return a[(a.status == "ok") & a.common_primary & a.lead.isin(G)][["pass_id", "match_id", "lead", "ball_direction_hit", "nearest_teammate_hit"]]


def test_outer_test_labels_cannot_change_the_selection(real):
    rng = np.random.default_rng(0)
    for f in K.outer_folds():
        for t in (0, .02, .03, .05):
            want = K.select_for(real, f["development"], G, t)
            for kind in range(3):
                q = real.copy(); k = (q.match_id == f["test"]).to_numpy()
                for c in ("ball_direction_hit", "nearest_teammate_hit"): q.loc[k, c] = rng.permutation(q.loc[k, c]) if kind == 0 else float(kind - 1)
                assert K.select_for(q, f["development"], G, t) == want
            assert K.select_for(real[real.match_id != f["test"]], f["development"], G, t) == want


def test_inner_validation_cannot_change_the_selection(real):
    for f in K.inner_folds(): assert K.select_for(real[real.match_id.isin(f["development"])], f["development"], G, .03) == K.select_for(real, f["development"], G, .03)


def test_development_labels_do_change_it(real):
    q = real.copy(); q["ball_direction_hit"] = q.ball_direction_hit.where(q.lead < 10, 0.0); f = K.outer_folds()[0]; assert K.select_for(q, f["development"], G) == 10
    with pytest.raises(ValueError): K.select_for(real[real.match_id != f["development"][0]], f["development"], G)


# ---- 9, 10, 12-15 probes
def snap(**k):
    d = dict(passer=[[0, 0]], passer_v=[[1, 0]], ball=[[0, 0]], ball_v=[[0, 5]], mates=[[[3, 0], [0, 10], [-2, 0]] + [[np.nan] * 2] * 7], slots=[[2, 5, 9] + [-1] * 7], y=[0]) | k
    return {a: np.array(v, dtype=np.int16 if a in ("slots", "y") else np.float32) for a, v in d.items()}


def test_probes_known_answers():
    p = K.predict(snap()); assert (p["nearest_teammate"][0], p["ball_direction"][0], p["passer_direction"][0], p["most_advanced"][0], p["n_candidates"][0]) == (2, 1, 0, 0, 3)


def test_zero_velocity_falls_back_to_nearest():
    p = K.predict(snap(ball_v=[[0, 0]], passer_v=[[.005, 0]])); assert p["ball_direction"][0] == p["passer_direction"][0] == p["nearest_teammate"][0] == 2 and not p["ball_direction_defined"][0] and not p["passer_direction_defined"][0]


def test_zero_length_vector_and_ties():
    m = [[[0, 0], [0, -4], [0, 4]] + [[np.nan] * 2] * 7]; assert K.predict(snap(mates=m))["ball_direction"][0] == 2                  # a player standing on the ball gets cosine 0
    m = [[[0, 6], [0, 6], [6, 0]] + [[np.nan] * 2] * 7]; p = K.predict(snap(mates=m)); assert p["ball_direction"][0] == 0 and p["nearest_teammate"][0] == 0


def test_absent_players_are_never_chosen():
    rng = np.random.default_rng(1)
    for _ in range(50):
        n = int(rng.integers(1, 10)); m = rng.normal(0, 20, (1, 10, 2)); m[0, n:] = np.nan; p = K.predict(snap(mates=m, slots=[list(range(n)) + [-1] * (10 - n)], ball_v=rng.normal(0, 5, (1, 2)))); assert all(p[k][0] < n for k in ("nearest_teammate", "ball_direction", "passer_direction", "most_advanced"))


def test_prediction_never_reads_the_receiver():
    s = snap(); a = K.predict(s); s2 = dict(s, y=np.array([2])); b = K.predict(s2); del s2["y"]; c = K.predict(s2); assert all(np.array_equal(a[k], b[k]) and np.array_equal(a[k], c[k]) for k in a)


# ---- 19 statistics
def test_sign_flip():
    assert K.sign_flip([1] * 7) == 2 / 128 and K.sign_flip([1, -1]) == 1.0; d = np.random.default_rng(0).normal(.3, 1, 7)
    assert K.sign_flip(d) == np.mean([abs(np.dot(s, d)) >= abs(d.sum()) - 1e-12 for s in itertools.product((1, -1), repeat=7)])


def test_holm():
    assert np.allclose(K.holm([.01, .04, .03, .005]), [.03, .06, .06, .02]) and np.allclose(K.holm([.5, .9]), [1, 1])


def test_bootstrap():
    assert np.allclose(K.bootstrap([.1] * 7), .1); d = np.array([.1, .02, .05, -.03, .08, .04, .06]); a = K.bootstrap(d); assert np.array_equal(a, K.bootstrap(d)) and a[0] < d.mean() < a[1]
    ex = np.array([d[list(i)].mean() for i in itertools.product(range(7), repeat=4)]).std() * (4 / 7) ** .5; b = np.random.default_rng(1); assert abs((a[1] - a[0]) / 3.92 - ex) < .003     # width close to theory
    p = K.bootstrap(np.stack([d, d + .01], 1)); assert np.allclose(p[:, 1] - p[:, 0], .01)                                                                            # paired resampling


def test_t_interval():
    from scipy import stats
    d = np.array([.1, .02, .05, -.03, .08, .04, .06]); r = stats.ttest_1samp(d, 0).confidence_interval(.95); assert np.allclose(K.t_interval(d), r)


# ---- 22 protocol
def test_protocol_checksum(tmp_path, monkeypatch):
    assert K.protocol()["primary_offsets_frames"] == G; os.makedirs(tmp_path / "configurations"); b = open(f"{K.ROOT}/phase_02_protocol.json", "rb").read()
    (tmp_path / "phase_02_protocol.json").write_bytes(b.replace(b"0.01 m/s", b"0.02 m/s")); (tmp_path / "configurations" / "protocol.sha256").write_text(open(f"{K.CONF}/protocol.sha256").read()); monkeypatch.setattr(K, "ROOT", str(tmp_path)); monkeypatch.setattr(K, "CONF", str(tmp_path / "configurations"))
    with pytest.raises(RuntimeError): K.protocol()
