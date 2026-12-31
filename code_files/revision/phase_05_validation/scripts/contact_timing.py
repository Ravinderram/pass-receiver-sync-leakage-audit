"""B2. Ball-contact labels made by people, and the comparison of both synchronisers with them. No labels exist yet.

  contact_timing.py sample                       writes the blind annotation sheet and the separate key
  contact_timing.py evaluate LABELS.csv CLOCK.csv     needs filled labels; writes contact_timing_results.csv
"""
from p5core import *
import pandas as pd
A_ = f"{ROOT}/external/annotation"; COLS = ["contact_video_time_s", "uncertainty_s", "ambiguous", "note"]; SEED = 20261230
def table(): return pd.read_csv(f"{P2}/results/pass_table.csv", dtype={"event_id": str})


def sample():
    """15 passes per match and half: five short, five middle and five long ones. Every third pass is labelled twice."""
    import prepare_filters as PF
    if os.path.exists(f"{A_}/annotation_sheet.csv"): raise SystemExit("the sheet exists already")
    T = table(); T = T[T.pass_id.isin(pd.read_csv(f"{P2}/configurations/phase_03_eligible_passes.csv").query("eligible_all_primary").pass_id)]; rng = np.random.default_rng(SEED); S = []
    for m in MATCHES:
        raw = PF.PP.load_raw(m); names = {s: raw["_match"]["teamsheets"][s].teamsheet.set_index("pID") for s in ("Home", "Away")}
        for h, g in T[T.match_id == m].groupby("half"):
            f = g.sync_frame.to_numpy(); L = np.array([np.linalg.norm(raw[h][t][k, a] - raw[h][t][k, b]) for t, k, a, b in zip(g.team_slot, f, g.passer_slot, g.recipient_slot)]); q = np.digitize(L, np.nanquantile(L, [1 / 3, 2 / 3])); s = pd.concat([g[q == k].sample(5, random_state=int(rng.integers(1 << 31))).assign(length_group=("short", "middle", "long")[k]) for k in range(3)]); s["pass_length_m"] = L[g.index.get_indexer(s.index)]
            for c, k in (("passer", "pID"), ("receiver", "recipient")): s[c] = [f"{names[t].loc[p].get('jID')} {names[t].loc[p].get('player')}" for t, p in zip(s.team_slot, s[k])]
            S.append(s)
    S = pd.concat(S).sort_values(["match_id", "half", "gameclock"]).reset_index(drop=True); S["label_id"] = [f"L{i + 1:03d}" for i in range(len(S))]; S["second"] = np.arange(len(S)) % 3 == 0; assert len(S) == 210
    B = S.assign(event_clock_in_half=[f"{int(v // 60):02d}:{int(v % 60):02d}" for v in S.gameclock], team=S.team_slot)[["label_id", "match_id", "half", "event_clock_in_half", "team", "passer", "receiver"]]; os.makedirs(A_, exist_ok=True)
    pd.concat([B.assign(annotator=1), B[S.second].assign(annotator=2)]).assign(**{c: "" for c in COLS}).to_csv(f"{A_}/annotation_sheet.csv", index=False, encoding="utf-8-sig"); S[["label_id", "pass_id", "match_id", "half", "eID", "length_group", "pass_length_m", "sync_frame", "dbp_frame"]].to_csv(f"{A_}/key_do_not_show_to_annotators.csv", index=False)
    pd.DataFrame([dict(match_id=m, half=h, video_file="", video_time_s="", tracking_frame="", how_checked="") for m in MATCHES for h in ("firstHalf", "secondHalf") for _ in range(3)]).to_csv(f"{A_}/clock_mapping_template.csv", index=False); print(len(S), "passes;", int(S.second.sum()), "twice;", S.length_group.value_counts().to_dict(), S.eID.value_counts().to_dict())


def clock(K):
    """Video seconds to tracking frames for each match and half; at least three checked pairs, largest error one frame."""
    M = {}
    for k, g in K.dropna(subset=["video_time_s", "tracking_frame"]).groupby(["match_id", "half"]):
        if len(g) < 3: raise RuntimeError(f"{k}: three checked pairs are needed")
        a, b = np.polyfit(g.video_time_s.astype(float), g.tracking_frame.astype(float), 1); e = np.abs(a * g.video_time_s.astype(float) + b - g.tracking_frame.astype(float)).max()
        if e > 1 or abs(a - 25) > .05: raise RuntimeError(f"{k}: the clock mapping is not verified (error {e:.1f} frames, {a:.2f} frames per second)")
        M[k] = (a, b, e)
    return M


def evaluate(labels, clocks, key, min_tolerance=1.0):
    """Errors in frames: emitted minus contact. Negative: the synchroniser is early. Ambiguous passes are counted and left out."""
    M = clock(clocks); L = labels.dropna(subset=["contact_video_time_s"]).copy(); amb = L.ambiguous.astype(str).str.lower().isin(["yes", "true", "1"]); n_amb = L[amb].label_id.nunique(); L = L[~L.label_id.isin(L[amb].label_id)]
    if not len(L): raise RuntimeError("no labels")
    L["frame"] = [M[m, h][0] * float(t) + M[m, h][1] for m, h, t in zip(L.match_id, L.half, L.contact_video_time_s)]; L["tol"] = [max(min_tolerance, 25 * float(u), M[m, h][2]) for m, h, u in zip(L.match_id, L.half, L.uncertainty_s)]
    P = L.pivot_table(index="label_id", columns="annotator", values="frame"); d = (P[1] - P[2]).dropna() if {1, 2} <= set(P) else pd.Series(dtype=float); agree = dict(passes_labelled=len(P), ambiguous=n_amb, labelled_twice=len(d), median_difference_frames=d.median() if len(d) else np.nan, median_absolute_difference_frames=d.abs().median() if len(d) else np.nan, within_one_frame=(d.abs() <= 1 + 1e-6).mean() if len(d) else np.nan)
    G = L.groupby("label_id").agg(contact=("frame", "mean"), tol=("tol", "max")).join(key.set_index("label_id"), how="left"); G = G[G.sync_frame.notna() & G.dbp_frame.notna()]; R = []
    for n, c in (("own", "sync_frame"), ("DataBallPy", "dbp_frame")):
        e = G[c] - G.contact; r = dict(synchroniser=n, passes=len(G), signed_median_frames=e.median(), q25_frames=e.quantile(.25), q75_frames=e.quantile(.75), median_absolute_error_frames=e.abs().median(), share_early=(e < -G.tol).mean(), share_within_tolerance=(e.abs() <= G.tol).mean(), share_late=(e > G.tol).mean(), median_tolerance_frames=G.tol.median()); r |= {k.replace("frames", "ms"): 40 * v for k, v in r.items() if k.endswith("frames")}
        for o in OFFSETS: q = G[c] - round(o * 25) - G.contact; r[f"cutoff_after_contact_{o}"] = (q > 0).mean(); r[f"cutoff_after_contact_beyond_tolerance_{o}"] = (q > G.tol).mean()
        R.append(r)
    return pd.DataFrame(R), agree, G.assign(error_own=G.sync_frame - G.contact, error_databallpy=G.dbp_frame - G.contact)


if __name__ == "__main__":
    protocol(); a = sys.argv[1:]
    if a[:1] == ["sample"]: sample()
    elif a[:1] == ["evaluate"]: R, g, G = evaluate(pd.read_csv(a[1], encoding="utf-8-sig"), pd.read_csv(a[2]), pd.read_csv(f"{A_}/key_do_not_show_to_annotators.csv")); write("contact_timing_results.csv", R.assign(**g)); write("results/contact_timing_per_pass.csv", G.reset_index()); print(R.T.to_string(), g)
    else: print(__doc__)
