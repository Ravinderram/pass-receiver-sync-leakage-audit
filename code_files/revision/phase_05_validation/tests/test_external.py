"""5B tools. All labels and the exported match below are test material, not evidence."""
import numpy as np, pandas as pd, pytest
from p5core import *
import external_validation as X, contact_timing as Y


def export(folder, rate=25, minutes=8, spoil=None, name="TEST"):
    """Writes the first minutes of an IDSSE half in the import format. At other rates the frames are interpolated."""
    m = "J03WN1"; raw = X.PP.load_raw(m)["firstHalf"]; T = minutes * 60 * 25; os.makedirs(folder, exist_ok=True); L = []; grid = np.arange(0, T - 1, 25 / rate); lo = np.floor(grid + 1e-9).astype(int); w = (grid - lo)[:, None, None]
    for s, k in (("home", "Home"), ("away", "Away"), ("ball", "Ball")):
        a = raw[k]; v = np.where(w < 1e-9, a[lo], a[lo] * (1 - w) + a[lo + 1] * w); f, j = np.where(~np.isnan(v[..., 0])); L.append(pd.DataFrame(dict(period=1, frame=f, side=s, player_id=["ball" if s == "ball" else f"{s}{i:02d}" for i in j], x=v[f, j, 0], y=v[f, j, 1])))
    t = pd.concat(L); p = K3.match_arrays(m, 0.0); q = K3._seen["table"].loc[m].loc[p["pass_row"]]; q = q[(q.half == "firstHalf") & (q.sync_frame < T - 5)]; P = pd.DataFrame(dict(pass_id=q.pass_id, period=1, frame=np.floor(q.sync_frame * rate / 25).astype(int), side=q.team_slot.str.lower(), passer_id=[f"{s.lower()}{i:02d}" for s, i in zip(q.team_slot, q.passer_slot)], receiver_id=[f"{s.lower()}{i:02d}" for s, i in zip(q.team_slot, q.recipient_slot)], completed=True, open_play=True))
    import common; M = X.PP.load_raw(m)["_match"]; gk, _ = common.goalkeeper_slot(M["xy"]["firstHalf"]["Home"], M["teamsheets"]["Home"].teamsheet); U = pd.DataFrame([dict(side=s, player_id=f"{s}{i:02d}", goalkeeper=s == "home" and i == gk) for s, k in (("home", "Home"), ("away", "Away")) for i in range(raw[k].shape[1])]); J = dict(match_id=name, provider="test", competition="test", date="2000-01-01", home_team="a", away_team="b", frame_rate_hz=rate, units="m", origin="centre", pitch_length_m=105, pitch_width_m=68, synchronisation="test", permission="test")
    if spoil: spoil(t, P, U, J)
    t.to_csv(f"{folder}/tracking.csv", index=False); P.to_csv(f"{folder}/passes.csv", index=False); U.to_csv(f"{folder}/players.csv", index=False); dump(f"{folder}/match.json", J); return P
@pytest.fixture(scope="module")
def folder(tmp_path_factory): d = str(tmp_path_factory.mktemp("m")); export(d); return d


@pytest.mark.parametrize("o", OFFSETS)
def test_round_trip_gives_the_phase_3_inputs(folder, o):
    a, _ = X.tensors(folder, o); b = K4.match_arrays("J03WN1", o); k = {p: i for i, p in enumerate(b["pass_id"])}; i = [k[p] for p in a["pass_id"]]; assert len(i) > 25 and np.abs(a["X"] - b["X"][i]).max() < 1e-3 and np.array_equal(a["y"], b["y"][i]) and np.array_equal(a["mate_slots"], b["mate_slots"][i])
def test_other_frame_rate_uses_no_later_frame(tmp_path):
    a = str(tmp_path / "a"); export(a, rate=30); m, D = X.read(a); R, _ = X.arrays(D["tracking"], D["players"]); r = R[1]; e = 5000; g = X.past_grid(r, e, 30.); s = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in r.items()}
    for k in ("Home", "Away", "Ball"): s[k][e + 1:] = 999.
    h = X.past_grid(s, e, 30.); assert all(np.array_equal(g[k], h[k], equal_nan=True) for k in g) and np.array_equal(g["Ball"][-1], r["Ball"][e], equal_nan=True); d, _ = X.tensors(a, .4); b = K4.match_arrays("J03WN1", .4); k = {p: i for i, p in enumerate(b["pass_id"])}; i = [k[p] for p in d["pass_id"]]; assert np.median(np.abs(d["X"][:, -1, :, :2] - b["X"][i][:, -1, :, :2])) < .1
@pytest.mark.parametrize("what", ["units", "idsse", "twice", "receiver", "permission", "column"])
def test_bad_data_are_refused(tmp_path, what):
    def spoil(t, P, U, J):
        if what == "units": t[["x", "y"]] = t[["x", "y"]] / 105
        if what == "idsse": J["match_id"] = "J03WN1"
        if what == "twice": t.loc[len(t) * 3] = t.iloc[0].tolist()
        if what == "receiver": P["receiver_id"] = P["passer_id"]
        if what == "permission": J["permission"] = ""
        if what == "column": P.drop(columns="completed", inplace=True)
    export(str(tmp_path), minutes=2, spoil=spoil)
    with pytest.raises(X.NotUsable): X.check(str(tmp_path))
def test_copy_of_an_idsse_match_is_found(folder):
    if os.path.exists(f"{ROOT}/external/idsse_ball_fingerprints.json"):
        with pytest.raises(X.NotUsable, match="identical"): X.check(folder)
def test_frozen_models_are_checked_and_scores_are_those_of_phase_3(folder, monkeypatch):
    """Fold 7 holds out J03WN1, so the exported passes must get the Phase 3 result."""
    if not os.path.exists(X.FROZEN): pytest.skip("not frozen yet")
    monkeypatch.setattr(X, "check", lambda f: dict(match=load(f"{f}/match.json"))); f = next(k for k in FOLDS if split(k)[2] == ["J03WN1"]); R, L = X.evaluate(folder, offsets=[.4], seeds=[0], folds=[f]); D = pd.read_parquet(f"{PRED}/../../phase_04_ablation_analysis/predictions/R1.parquet"); D = D[(D.offset_s == .4) & (D.seed == 0)].set_index("pass_id"); a = L[L.model == "R1"].set_index("pass_id"); assert np.abs(a.p_receiver - D.p_receiver.loc[a.index].to_numpy()).max() < 2e-3   # saved on the graphics card, repeated on the processor
    q = load(X.FROZEN); q["models"] = {k: "0" for k in q["models"]}; monkeypatch.setattr(X, "load", lambda p, *a: q if p == X.FROZEN else load(p, *a))
    with pytest.raises(RuntimeError, match="frozen"): X.evaluate(folder, offsets=[.4], seeds=[0], folds=[f])


# ----------------------------------------------------------- contact timing
def material(shift=2, n=60):
    rng = np.random.default_rng(1); K = pd.DataFrame(dict(label_id=[f"L{i}" for i in range(n)], match_id="M", half="firstHalf", sync_frame=1000 + 100 * np.arange(n), dbp_frame=1000 + 100 * np.arange(n) + 5.)); c = K.sync_frame - shift; L = pd.concat([pd.DataFrame(dict(label_id=K.label_id, match_id="M", half="firstHalf", annotator=a, contact_video_time_s=(c + e) / 25 + 10, uncertainty_s=.04, ambiguous="no", note="")) for a, e in ((1, 0), (2, rng.integers(-1, 2, n)))]); C_ = pd.DataFrame(dict(match_id="M", half="firstHalf", video_time_s=[10., 110., 210.], tracking_frame=[0, 2500, 5000])); return L, C_, K
def test_known_errors_are_found():
    L, C_, K = material(); R, g, _ = Y.evaluate(L[L.annotator == 1], C_, K); r = R.set_index("synchroniser"); assert np.isclose(r.signed_median_frames["own"], 2) and np.isclose(r.signed_median_ms["own"], 80) and np.isclose(r.signed_median_frames["DataBallPy"], 7) and r.share_late["own"] == 1 and r["cutoff_after_contact_0.0"]["own"] == 1 and r["cutoff_after_contact_0.2"]["own"] == 0 and r["cutoff_after_contact_0.2"]["DataBallPy"] == 1 and r["cutoff_after_contact_0.4"].max() == 0
def test_early_frames_have_a_negative_error(): L, C_, K = material(-3); R, *_ = Y.evaluate(L[L.annotator == 1], C_, K); assert R.signed_median_frames[0] < 0 and R.share_early[0] == 1
def test_agreement_and_ambiguous_passes(): L, C_, K = material(); L.loc[(L.label_id == "L3") & (L.annotator == 2), "ambiguous"] = "yes"; R, g, _ = Y.evaluate(L, C_, K); assert g["ambiguous"] == 1 and g["labelled_twice"] == 59 and g["within_one_frame"] == 1 and R.passes[0] == 59
def test_unverified_clock_is_refused():
    L, C_, K = material(); C_.loc[1, "tracking_frame"] = 2520
    with pytest.raises(RuntimeError, match="not verified"): Y.evaluate(L, C_, K)
    with pytest.raises(RuntimeError, match="three"): Y.evaluate(L, C_[:2], K)
def test_annotation_sheet_is_blind():
    f = f"{Y.A_}/annotation_sheet.csv"
    if not os.path.exists(f): pytest.skip("no sheet yet")
    s = pd.read_csv(f, encoding="utf-8-sig"); assert not [c for c in s if "frame" in c or "sync" in c or "speed" in c or "pass_id" in c] and s[s.annotator == 1].groupby(["match_id", "half"]).size().eq(15).all() and s[Y.COLS].isna().all().all()
