"""Checks of the Metrica conversion and of the ELASTIC matching. The two public data sets must be present."""
import numpy as np, pandas as pd, pytest
from p5core import *
import external_validation as X, metrica_eval as ME, metrica_convert as MC, elastic_match as EL, elastic_models as EM, elastic_timing as ET
has_m, has_e = os.path.exists(f"{ME.D_}/game_1/audit.json"), os.path.exists(f"{RES}/elastic/matched_passes.csv")


def test_plan_is_unchanged(): assert sha(f"{ROOT}/phase_05b_plan.md") == open(f"{CONF}/phase_05b_plan.sha256").read().split()[0]
@pytest.mark.skipif(not has_m, reason="Metrica is not converted")
class TestMetrica:
    @pytest.mark.parametrize("g", [1, 2, 3])
    def test_format_check(self, g): assert X.check(f"{ME.D_}/game_{g}")["frame_rate"] == 25
    def test_known_position(self):
        """First row of game 1 by hand: goalkeeper Player11 at (0.00082, 0.48238)."""
        t = X.read(f"{ME.D_}/game_1")[1]["tracking"]; r = t[(t.frame == 1) & (t.player_id == "Player11")].iloc[0]; assert abs(r.x - (.00082 - .5) * 105) < 1e-4 and abs(r.y - (.5 - .48238) * 68) < 1e-4
    @pytest.mark.parametrize("g", [1, 2])
    def test_kloppy_reads_the_same_positions(self, g):
        sys.path.append(f"{ROOT}/external/vendor"); from kloppy import metrica as km; from kloppy.domain import Provider
        d = f"{MC.SRC}/Sample_Game_{g}/Sample_Game_{g}_RawTrackingData_"; D = km.load_tracking_csv(home_data=f"{d}Home_Team.csv", away_data=f"{d}Away_Team.csv", coordinates="metrica", limit=200); T, _, _ = MC.read_csv_game(g); n = T["Home"][2]
        for f in D.records[::20]:
            i = int(np.where(T["Home"][1] == f.frame_id)[0][0])
            for p, c in f.players_coordinates.items():
                s = "Home" if p.team == D.metadata.teams[0] else "Away"; j = [k for k, q in enumerate(T[s][2]) if q == f"Player{p.jersey_no}"][0]; x, y = T[s][3][i, j]; assert np.allclose([c.x, 1 - c.y], [x, y], atol=1e-6)   # the CSV reader of kloppy turns y round; the README of the data puts the origin at the top left, as we do
    def test_no_set_piece_and_no_silent_loss(self):
        for g in (1, 2, 3): a = pd.read_csv(f"{ME.D_}/game_{g}/all_pass_events.csv", keep_default_na=False); p = pd.read_csv(f"{ME.D_}/game_{g}/passes.csv"); assert (a.reason == "").sum() == len(p) and not p.subtype.fillna("").str.contains("GOAL KICK").any()
    def test_later_frames_do_not_change_an_input(self, monkeypatch):
        """All frames after the last cutoff of every offset are replaced; the inputs of the first passes stay the same."""
        m, D = X.read(f"{ME.D_}/game_1"); D["passes"] = D["passes"][D["passes"].period == 1].head(25).reset_index(drop=True); monkeypatch.setattr(ME.X, "read", lambda f: (m, D)); a, _, _ = ME.all_tensors(1); p = D["passes"].iloc[-1]; q = D["passes"].copy()
        for o in (0.0, .4):
            c = int(p.frame) - round(o * 25); E = {k: v.copy() for k, v in D.items()}; t = E["tracking"]; z = t.frame > c; t.loc[z, "x"] = 40.; t.loc[z, "y"] = -30.; E["passes"] = q; monkeypatch.setattr(ME.X, "read", lambda f, E=E: (m, E)); b, _, _ = ME.all_tensors(1); i, j = (list(d["provider", o]["pass_id"]).index(p.pass_id) if p.pass_id in d["provider", o]["pass_id"] else -1 for d in (a, b))
            if i >= 0 and j >= 0: assert np.array_equal(a["provider", o]["X"][i], b["provider", o]["X"][j])
@pytest.mark.skipif(not has_e, reason="ELASTIC is not matched")
class TestElastic:
    D = property(lambda s: pd.read_csv(f"{RES}/elastic/matched_passes.csv"))
    def test_each_reference_is_used_once(self): D = self.D; q = D[D.elastic_row >= 0]; assert not q.duplicated(["match_id", "elastic_row"]).any() and len(D) == 1836
    def test_players_agree_and_frames_are_inside(self): q = self.D; q = q[q.status == "matched"]; assert (q.passer == q.elastic_player).all() and (q.ref_frame >= 0).all() and q.elastic_type.isin(EL.OPEN).all()
    def test_emitted_frames_are_those_of_phase_2(self): D = self.D.set_index("pass_id"); p = pd.read_csv(f"{P2}/results/pass_table.csv").set_index("pass_id").loc[D.index]; assert (D.sync_frame == p.sync_frame).all() and np.allclose(D.dbp_frame, p.dbp_frame, equal_nan=True)
    def test_reference_changes_only_through_the_anchor(self): src = open(f"{HERE}/elastic_match.py", encoding="utf-8").read(); assert "step3" not in src and "refine" not in src
    def test_windows_before_our_frame_are_the_phase_3_inputs(self):
        T, _, _ = EM.tensors("J03WN1")
        for o in (0.0, .4, 1.2): a, b = T["own", o], K4.match_arrays("J03WN1", o); k = {p: i for i, p in enumerate(b["pass_id"])}; i = [k[p] for p in a["pass_id"]]; assert np.array_equal(a["X"], b["X"][i]) and np.array_equal(a["y"], b["y"][i])
    def test_summary_on_a_small_example(self): s = ET.summary([-3, 0, 1, 2, 10]); assert s["signed_mean_frames"] == 2 and s["mean_absolute_frames"] == 3.2 and s["median_absolute_ms"] == 80 and s["within_2"] == .6 and s["early"] == .2 and s["late_over_2"] == .2 and np.isclose(s["rmse_frames"], np.sqrt(114 / 5))
