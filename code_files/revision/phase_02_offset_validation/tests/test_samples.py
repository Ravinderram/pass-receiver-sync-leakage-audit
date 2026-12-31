"""Samples built from the real matches, and consistency of the saved results."""
import json
import numpy as np, pandas as pd, pytest
import p2core as K
PP = K.PP
PAST = ["causal7", "causal9", "causal13", "raw_backward"]


@pytest.fixture(scope="module", params=["J03WN1", "J03WPY"])
def match(request):
    m = request.param; raw = PP.load_raw(m); raw.pop("_match"); t = pd.read_csv(f"{K.RES}/pass_table.csv"); return m, raw, t[t.match_id == m]


def cut_out(raw, r, pad=150):
    """A short stretch of raw data around one pass, so that a test does not filter a whole half."""
    f = int(r["sync_frame"]); H = raw[r["half"]]; lo = max(0, f - 200); r = dict(r, sync_frame=f - lo); o = [h for h in K.HALVES if h != r["half"]][0]; s = {k: H[k][lo:f + pad].copy() for k in ("Home", "Away", "Ball")} | {"sign_past": H["sign_past"][lo:f + pad].copy(), "sign": H["sign"]}
    return {r["half"]: s, o: {k: (v[:1] if k != "sign" else v) for k, v in s.items()}}, r


def build(z, r, meth, lead):
    d = pd.DataFrame([r]); return K.snapshots_cutoff_aware(z, d, [lead]) if meth == "cutoff_aware" else K.snapshots(z, d, meth, [lead])


def same(a, b): return a["status"][0, 0] == b["status"][0, 0] and all(np.array_equal(a[k], b[k], equal_nan=True) for k in K.FIELDS)


# ---- 3, 4 past-only
@pytest.mark.parametrize("meth", PAST + ["cutoff_aware"])
def test_future_frames_have_no_effect(match, meth):
    m, raw, t = match; rng = np.random.default_rng(5)
    for _, r in t.sample(5, random_state=2).iterrows():
        z, q = cut_out(raw, r)
        for lead in (0, 10, 30):
            a = build(z, q, meth, lead); c = q["sync_frame"] - lead; w = {h: {k: (v.copy() if hasattr(v, "copy") else v) for k, v in d.items()} for h, d in z.items()}
            for k in ("Home", "Away", "Ball"): w[q["half"]][k][c + 1:] = rng.normal(0, 30, w[q["half"]][k][c + 1:].shape)
            w[q["half"]]["sign_past"][c + 1:] *= -1; assert same(a, build(w, q, meth, lead))
            w[q["half"]]["Ball"][c] += 1; assert not same(a, build(w, q, meth, lead))                       # positive control


def test_quadratic_motion_is_exact():
    t = np.arange(100) / 25; x = np.stack([1 + 2 * t + 3 * t ** 2, -t], 1)[:, None]
    for w in (7, 9, 13): p, v = K.smooth(x, f"causal{w}"); assert np.allclose(p[20:], x[20:], atol=1e-3) and np.allclose(v[20:, 0, 0], (2 + 6 * t)[20:], atol=1e-3)


# ---- 2, 24, 25 boundaries
def test_window_ends_at_the_cutoff():
    assert K.STEPS[-1] == 0 and K.STEPS[0] == -36 and len(K.STEPS) == 13 and set(np.diff(K.STEPS)) == {3}


def test_early_and_missing(match):
    m, raw, t = match; z, q = cut_out(raw, t.iloc[40]); f = q["sync_frame"]
    assert build(z, dict(q, sync_frame=35), "causal9", 0)["status"][0, 0] == "early" and build(z, dict(q, sync_frame=40), "causal9", 10)["status"][0, 0] == "early"
    for back in (0, 3, 36): w, _ = cut_out(raw, t.iloc[40]); w[q["half"]]["Ball"][f - back] = np.nan; assert build(w, q, "causal9", 0)["status"][0, 0] == "nan_window"
    w, _ = cut_out(raw, t.iloc[40]); w[q["half"]]["Ball"][f - 60] = np.nan; assert build(w, q, "causal9", 0)["status"][0, 0] == "ok"


def test_other_half_and_other_matches_are_not_read(match):
    m, raw, t = match; r = t[t.half == "secondHalf"].iloc[0]; z, q = cut_out(raw, r); a = build(z, q, "causal9", 0); z["firstHalf"] = {k: (np.full_like(v, 77.0) if k != "sign" else v) for k, v in z["firstHalf"].items()}; assert same(a, build(z, q, "causal9", 0))
    T = pd.read_csv(f"{K.RES}/pass_table.csv"); assert T.pass_id.is_unique and T.pass_id.str[:6].eq(T.match_id).all() and T.groupby("pass_id").match_id.nunique().max() == 1


# ---- 10 receiver
def test_receiver_changes_only_the_label(match):
    m, raw, t = match
    for _, r in t.sample(5, random_state=3).iterrows():
        z, q = cut_out(raw, r); a = build(z, q, "causal9", 10); other = next(s for s in a["slots"][0, 0] if s not in (q["recipient_slot"], -1)); b = build(z, dict(q, recipient_slot=int(other)), "causal9", 10)
        assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in K.FIELDS if k != "y") and a["y"] != b["y"]


# ---- 9 candidates, 11 populations, 16 duplicates, 20 cache, 21 reproducibility
def test_candidates(match):
    m, raw, t = match; s = K.load_snap("causal9", 0, "sync_frame", m); ok = s["status"] == "ok"; assert ((s["slots"][ok] >= 0).sum(1) >= K.C.MIN_TEAMMATES).all()
    assert all(p not in sl for p, sl in zip(t.passer_slot[ok], s["slots"][ok])) and all((np.diff(x[x >= 0]) > 0).all() for x in s["slots"][ok])


def test_populations():
    a = pd.read_pickle(f"{K.RES}/pred_main.pkl"); p = a[a.common_primary & a.lead.isin(K.PRIMARY)]; assert (p.status == "ok").all() and p.groupby("lead").pass_id.agg(frozenset).nunique() == 1 and not p.duplicated(["pass_id", "lead"]).any()
    h = [c for c in p if c.endswith("_hit")]; assert p[h].notna().all().all(); b = pd.read_pickle(f"{K.RES}/pred_methods.pkl"); q = b[b.common_methods & b.method.isin(K.METHODS)]; assert q.groupby(["method", "lead"]).pass_id.agg(frozenset).nunique() == 1


def test_duplicates():
    d = pd.read_csv(f"{K.ROOT}/duplicate_event_investigation.csv", encoding="utf-8-sig"); T = pd.read_csv(f"{K.RES}/pass_table.csv"); assert len(d) == 8 and d.receivers_differ.sum() == 6 and (d.pass_id_1 != d.pass_id_2).all() and T.collision_same_passer.sum() == 16 and T.collision_any.sum() == 108 and len(T) == 4230


def test_cache_isolation(tmp_path, monkeypatch):
    import os, shutil
    f = {K.cache_file(m, l, a, "J03WMX")[0] for m in K.METHODS for l in range(31) for a in ("sync_frame", "dbp_frame")}; assert len(f) == 5 * 31 * 2 and all("phase_02" in x for x in f)
    src = K.cache_file("causal9", 10, "sync_frame", "J03WN1")[0]; monkeypatch.setattr(K, "CACHE", str(tmp_path))
    for tgt in (("causal7", 10, "sync_frame", "J03WN1"), ("causal9", 5, "sync_frame", "J03WN1"), ("causal9", 10, "sync_frame", "J03WPY")):
        p = K.cache_file(*tgt)[0]; os.makedirs(os.path.dirname(p), exist_ok=True); shutil.copy(src, p)
        with pytest.raises(RuntimeError): K.load_snap(*tgt)


def test_rebuild_is_identical(match):
    m, raw, t = match; s = K.load_snap("causal9", 10, "sync_frame", m)
    for i in (3, 77, 200): z, q = cut_out(raw, t.iloc[i]); b = build(z, q, "causal9", 10); assert all(np.array_equal(s[k][i], b[k][0, 0], equal_nan=True) for k in K.FIELDS)


def test_saved_selection_is_reproduced():
    a = pd.read_pickle(f"{K.RES}/pred_main.pkl"); p = a[(a.status == "ok") & a.common_primary & a.lead.isin(K.PRIMARY)]; s = pd.read_csv(f"{K.RES}/selections_frozen.csv")
    for r in s.itertuples(): got = K.select_for(p, r.development.split(), K.PRIMARY, r.tolerance_pp / 100); assert (got is None and np.isnan(r.selected_frames)) or got == r.selected_frames
    assert len(s) == 49 * 5 and s[s.tolerance_pp == 0].selected_frames.isna().all()


def test_event_ids_and_databallpy_frames():
    T = pd.read_csv(f"{K.RES}/pass_table.csv"); assert T.event_id.notna().all() and T.event_id.is_unique and T.dbp_frame.notna().sum() == 4215
