"""Regression tests for the Phase 1 audit. Tests named *_original_* document a defect of
the submitted pipeline and assert that it is STILL detected, so that the detector
itself is known to work. All other tests must hold for the corrected pipeline."""
import json
import numpy as np
import pandas as pd
import pytest
import preprocessing as PP
from preprocessing import C, S3, S5, FPS, LEADS, TOL, BACK

CORRECTED = ["causal", "cutoff_aware"]


def altered(ps, cut, rng):
    return {k: np.concatenate([ps.raw[k][:cut + 1], ps.raw[k][cut + 1:] + rng.normal(0, 3, ps.raw[k][cut + 1:].shape)]) for k in ps.raw}


# ------------------------------------------------------------------ the audited code
def test_slice_equivalence(match, slices):
    """A 20 s slice reproduces the whole-half filter, and the saved canonical tensor."""
    m = match[0]; z = np.load(f"{C.WORK}/dataset_{m}.npz", allow_pickle=True); pos = {r: i for i, r in enumerate(z["pass_row"])}
    for ps in slices:
        X, y, *_ = PP.sample(ps, 0.4, "original"); i = pos[ps.row.name]
        assert np.abs(X - z["X"][i]).max() < 1e-5 and y == z["y"][i]


def test_own_builder_equals_step5(slices):
    for ps in slices:
        for lead in LEADS:
            X, y, m, st = PP.sample(ps, lead, "original"); o = PP.tensor_original(ps, PP.clean_original(ps.raw), lead)
            assert (o is None) == (X is None)
            if o is not None:
                assert np.array_equal(X, o[0]) and y == o[1]


def test_original_filter_is_not_causal():
    x = np.zeros((400, 1, 2)); x[200] = 1.0
    y = PP.filter_original(x)
    assert np.abs(y[:200]).max() > 1e-3


def test_original_tensor_reads_the_future(slices):
    rng = np.random.default_rng(0)
    for ps in slices:
        for lead in LEADS:
            a = PP.sample(ps, lead, "original")[0]
            if a is not None:
                assert np.abs(a - PP.sample(ps, lead, "original", raw=altered(ps, ps.cutoff(lead), rng))[0]).max() > TOL


# ------------------------------------------------------------ future-frame independence
@pytest.mark.parametrize("mode", CORRECTED)
def test_corrected_ignores_the_future(slices, mode):
    rng = np.random.default_rng(0)
    for ps in slices:
        for lead in LEADS:
            a = PP.sample(ps, lead, mode)[0]
            if a is not None:
                assert np.array_equal(a, PP.sample(ps, lead, mode, raw=altered(ps, ps.cutoff(lead), rng))[0])


@pytest.mark.parametrize("mode", CORRECTED)
def test_corrected_ignores_missing_future(slices, mode):
    """Removing every later frame (NaN) must not change the tensor either."""
    for ps in slices:
        cut = ps.cutoff(0.4); raw = {k: ps.raw[k].copy() for k in ps.raw}
        for k in raw: raw[k][cut + 1:] = np.nan
        a = PP.sample(ps, 0.4, mode)[0]
        if a is not None:
            assert np.array_equal(a, PP.sample(ps, 0.4, mode, raw=raw)[0])


@pytest.mark.parametrize("mode", CORRECTED)
def test_corrected_does_read_the_cutoff_frame(slices, mode):
    """Positive control: a change AT the cutoff must be visible."""
    for ps in slices:
        cut = ps.cutoff(0.4); raw = {k: ps.raw[k].copy() for k in ps.raw}; raw["Ball"][cut] += 1.0
        a = PP.sample(ps, 0.4, mode)[0]
        if a is not None:
            assert np.abs(a - PP.sample(ps, 0.4, mode, raw=raw)[0])[-1].max() > 0.1


# ------------------------------------------------------------------ filter and velocity
def test_causal_filter_every_frame():
    x = np.cumsum(np.random.default_rng(1).normal(0, .1, (300, 2, 2)), 0)
    p, v = PP.smooth({"Ball": x}, "causal", keys=("Ball",))["Ball"]
    for t in (0, 1, 5, 8, 9, 50, 150, 298):
        z = x.copy(); z[t + 1:] = 99.0
        p2, v2 = PP.smooth({"Ball": z}, "causal", keys=("Ball",))["Ball"]
        assert np.array_equal(p[:t + 1], p2[:t + 1]) and np.array_equal(v[:t + 1], v2[:t + 1], equal_nan=True)


def test_velocity_is_exact_on_known_motion():
    t = np.arange(200) / FPS
    x = np.stack([3 + 4 * t + 1.5 * t ** 2, -2 * t], 1)[:, None]
    p, v = PP.smooth({"Ball": x}, "causal", keys=("Ball",))["Ball"]
    assert np.allclose(p[8:], x[8:], atol=1e-4)
    assert np.allclose(v[8:, 0, 0], (4 + 3 * t)[8:], atol=1e-3) and np.allclose(v[8:, 0, 1], -2, atol=1e-3)


def test_original_velocity_is_central_difference():
    x = np.random.default_rng(0).normal(size=(50, 1, 2)); v = PP.velocity_original(x)
    assert np.allclose(v[10], (x[11] - x[9]) * FPS / 2)


# --------------------------------------------------------------------- window boundary
def test_window_boundaries():
    assert PP.OFFSETS_ORIGINAL[-1] == -1 and PP.OFFSETS_ORIGINAL[0] == -37            # the off-by-one of the paper
    assert PP.OFFSETS_CORRECTED[-1] == 0 and PP.OFFSETS_CORRECTED[0] == -36
    assert len(PP.OFFSETS_ORIGINAL) == len(PP.OFFSETS_CORRECTED) == 13
    assert [PP.lead_frames(l) for l in LEADS] == [0, 5, 10, 20, 30]


def test_window_never_leaves_the_half(match):
    m, raw, p = match
    for h in PP.HALVES:
        q = p[p.half == h]; T = len(raw[h]["Ball"])
        for lead in LEADS:
            c = q.sync_frame - PP.lead_frames(lead)
            k = c - 36 >= 0
            assert ((c[k] - 36 >= 0) & (c[k] < T)).all()


def test_early_window_is_skipped(match):
    m, raw, p = match; r = p.iloc[0].copy(); r["sync_frame"] = 20
    assert PP.sample(PP.PassSlice(raw, r), 0.4, "causal")[3] == "early"


# ------------------------------------------------------------- shapes, labels, missing
@pytest.mark.parametrize("mode", PP.MODES)
def test_shape_flags_and_finite(slices, mode):
    for ps in slices:
        X, y, mates, st = PP.sample(ps, 0.4, mode)
        if X is None: continue
        assert X.shape == (13, 23, 11) and X.dtype == np.float32 and np.isfinite(X).all() and 0 <= y < len(mates)
        assert X[0, 0, 7] == 1 and X[0, 1:len(mates) + 1, 4].all() and X[0, 22, 6] == 1


@pytest.mark.parametrize("mode", PP.MODES)
def test_receiver_label_is_not_in_the_input(slices, mode):
    for ps in slices:
        X, y, mates, _ = PP.sample(ps, 0.4, mode)
        if X is None: continue
        old = ps.row; new = old.copy(); new["recipient_slot"] = next(s for s in mates if s != old["recipient_slot"]); ps.row = new
        X2, y2, *_ = PP.sample(ps, 0.4, mode); ps.row = old
        assert np.array_equal(X, X2) and y2 != y


@pytest.mark.parametrize("gap", [9, 10])
def test_missing_ball_gives_a_skip_not_a_guess(slices, gap):
    """gap 9 is a sampled frame; gap 10 is the unsampled frame just before it, after
    which too few samples exist to define a velocity. Both must skip the window."""
    ps = slices[0]; cut = ps.cutoff(0.4); raw = {k: ps.raw[k].copy() for k in ps.raw}; raw["Ball"][cut - gap] = np.nan
    assert PP.sample(ps, 0.4, "causal", raw=raw)[3] == "nan_window"


# ---------------------------------------------------------------- splits, normalisation
def test_split_isolation():
    a, b, c = set(C.FIT_MATCHES), {C.VAL_MATCH}, set(C.TEST_MATCHES)
    assert not (a & b or a & c or b & c) and len(a | b | c) == 7
    assert set(C.PRETRAIN_MATCHES) == a


def test_normaliser_from_fit_matches_only():
    torch = pytest.importorskip("torch"); import experiment as E
    st = E.fit_normaliser(np.concatenate([np.load(f"{C.WORK}/dataset_{m}.npz", allow_pickle=True)["X"] for m in C.FIT_MATCHES]))
    meta = json.load(open(f"{C.WORK}/run_metadata_a95b7a72bb.json"))
    for s in meta["per_seed"]:
        b = torch.load(f"{PP.PROJECT}/{s['checkpoint']}", map_location="cpu", weights_only=True)["normaliser"]
        for k in ("mu_p", "sd_p", "mu_b", "sd_b"):
            assert np.allclose(b[k], st[k], atol=1e-6)


# ------------------------------------------------------------------------------- cache
def test_cache_isolation(tmp_path, monkeypatch):
    ids = {PP.config_id(m, l) for m in PP.MODES for l in LEADS}
    assert len(ids) == 15
    monkeypatch.setattr(PP, "CACHE", str(tmp_path))
    PP.save_cache("causal", 0.4, "M", X=np.zeros(1))
    PP.load_cache("causal", 0.4, "M")
    with pytest.raises(FileNotFoundError): PP.load_cache("original", 0.4, "M")
    import os, shutil                                 # a file moved into the wrong folder must be refused
    os.makedirs(os.path.dirname(PP.cache_path("original", 0.4, "M"))); shutil.copy(PP.cache_path("causal", 0.4, "M"), PP.cache_path("original", 0.4, "M"))
    with pytest.raises(RuntimeError): PP.load_cache("original", 0.4, "M")
    with pytest.raises(ValueError): PP.config_id("something", 0.4)


def test_original_outputs_cannot_be_written():
    with pytest.raises(RuntimeError): S5.save_npz("x", a=1)


# --------------------------------------------------------------------- synchronisation
def test_anchor_search_reads_later_frames(match):
    """refine_one looks beyond the frame it returns. A documented retrospective
    dependency, NOT a feature leak: the anchor only places the window."""
    m, raw, p = match; moved = 0
    for _, r in p.iloc[50:80].iterrows():
        b = raw[r.half]["Ball"]; P = raw[r.half][r.team_slot][:, int(r.passer_slot)]
        z = b.copy(); z[int(r.sync_frame) + 1:] = z[int(r.sync_frame)]
        moved += S3.refine_one(z[:, 0], PP.common.velocity(z)[:, 0], int(r.sync_frame), P, r.ev_x, r.ev_y) != S3.refine_one(b[:, 0], PP.common.velocity(b)[:, 0], int(r.sync_frame), P, r.ev_x, r.ev_y)
    assert moved > 0


# ---------------------------------------------------------------------------- numbers
def test_reported_numbers():
    p = pd.read_csv(f"{C.WORK}/passes_synced.csv")
    assert len(p) == 4230 and round(p.ball_to_passer.median(), 2) == 0.65 and round(p.dist_after.median(), 2) == 2.59
    w = pd.read_csv(f"{C.WORK}/databallpy_comparison.csv").groupby("pipeline").median_ball_to_passer.median()
    assert round(w["ours, at our sync frame"], 2) == 1.17 and round(w["DataBallPy"], 2) == 1.05
    q = pd.read_csv(f"{C.WORK}/metrics_predictions_a95b7a72bb.csv", usecols=["model_variant", "hit_top1", "hit_top3"])
    q = q[q.model_variant == "canonical"]
    assert round(q.hit_top1.mean(), 3) == 0.656 and round(q.hit_top3.mean(), 3) == 0.902


def test_pass_distances_recomputed_from_raw(match):
    m, raw, p = match
    d = [np.linalg.norm(raw[r.half]["Ball"][int(r.sync_frame), 0] - raw[r.half][r.team_slot][int(r.sync_frame), int(r.passer_slot)]) for _, r in p.iterrows()]
    assert np.allclose(d, p.ball_to_passer, atol=1e-9)
