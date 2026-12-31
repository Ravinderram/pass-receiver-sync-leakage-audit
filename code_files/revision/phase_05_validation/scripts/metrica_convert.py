"""Metrica files -> import format of external_validation.py, with an audit. Nothing is scored here.  metrica_convert.py [1 2 3]"""
from p5core import *
import pandas as pd, external_validation as X, step3_sync as S3
PP = X.PP; SRC = f"{ROOT}/external_data/metrica/data"; OUT = f"{ROOT}/external_data/metrica_converted"; L_, W_ = 105., 68.; COMMIT = "e706dd506b360d69d9d123d5b8026e7294b13996"
metres = lambda x, y: ((x - .5) * L_, (.5 - y) * W_)


def filter_two_way(a, n=12):
    """filter_original of Phase 1. A stretch of exactly 12 frames makes scipy stop there; such a stretch stays unfiltered, like all shorter ones."""
    a = a.copy(); keep = np.zeros(a.shape[:2], bool)
    for j in range(a.shape[1]):
        ok = np.r_[False, ~np.isnan(a[:, j, 0]), False].astype(int); s, e = np.where(np.diff(ok) == 1)[0], np.where(np.diff(ok) == -1)[0]
        for u, v in zip(s[e - s == n], e[e - s == n]): keep[u:v, j] = True
    b = a.copy(); b[keep] = np.nan; b = PP.filter_original(b); b[keep] = a[keep]; return b


def read_csv_game(g):
    """Games 1 and 2: {side: (period, frame, names, positions 0..1)}, events."""
    d = f"{SRC}/Sample_Game_{g}/Sample_Game_{g}"; T = {}
    for s in ("Home", "Away"):
        h = pd.read_csv(f"{d}_RawTrackingData_{s}_Team.csv", skiprows=2, nrows=0).columns; a = pd.read_csv(f"{d}_RawTrackingData_{s}_Team.csv", skiprows=3, header=None).to_numpy(float); n = [str(c).strip().replace("Player ", "Player") for c in h[3:3 + 2 * ((a.shape[1] - 3) // 2):2]]; T[s] = (a[:, 0].astype(int), a[:, 1].astype(int), n, a[:, 3:].reshape(len(a), -1, 2)); assert n[-1] == "Ball"
    e = pd.read_csv(f"{d}_RawEventsData.csv"); e = pd.DataFrame(dict(team=e.Team, type=e.Type, subtype=e.Subtype.fillna(""), period=e.Period, start=e["Start Frame"], end=e["End Frame"], passer=e.From.str.replace("Player ", "Player"), receiver=e.To.str.replace("Player ", "Player"), x=e["Start X"], y=e["Start Y"], ex=e["End X"], ey=e["End Y"])); return T, e, None


def read_epts_game():
    """Game 3 with kloppy; the raw text is read as well and must agree."""
    from kloppy import metrica as km
    d = f"{SRC}/Sample_Game_3/Sample_Game_3"; D = km.load_tracking_epts(meta_data=f"{d}_metadata.xml", raw_data=f"{d}_tracking.txt", coordinates="metrica"); home, away = D.metadata.teams; ids = {p.player_id: p for t in (home, away) for p in t.players}; F = D.records; n = len(F); T = {}
    P = np.array([f.period.id for f in F]); fr = np.array([f.frame_id for f in F]); ball = np.array([[f.ball_coordinates.x, f.ball_coordinates.y] if f.ball_coordinates else [np.nan] * 2 for f in F], float)
    for s, t in (("Home", home), ("Away", away)):
        names = [p.player_id for p in t.players]; k = {p: i for i, p in enumerate(names)}; A = np.full((n, len(names) + 1, 2), np.nan); A[:, -1] = ball
        for i, f in enumerate(F):
            for p, c in f.players_coordinates.items():
                if p.team == t and c is not None: A[i, k[p.player_id]] = c.x, c.y
        T[s] = (P, fr, [*names, "Ball"], A)
    raw = open(f"{d}_tracking.txt").readlines(); J = np.random.default_rng(0).integers(0, n, 300)
    for i in J:
        q = raw[i].split(":"); assert int(q[0]) == fr[i]; b = [float(v) for v in q[2].split(",")]; assert np.allclose(b, ball[i], equal_nan=True, atol=2e-5), (i, b, ball[i]); v = np.sort([float(c.split(",")[0]) for c in q[1].split(";") if "NaN" not in c]); w = np.sort(np.concatenate([T[s][3][i, :-1, 0] for s in T])); assert np.allclose(v, w[~np.isnan(w)], atol=2e-5)
    E = json.load(open(f"{d}_events.json", encoding="utf-8"))["data"]; sub = lambda z: "" if not z else "-".join(s["name"] for s in (z if isinstance(z, list) else [z])); g = lambda z, k: z[k] if z else None
    e = pd.DataFrame([dict(team="Home" if q["team"]["id"] == home.team_id else "Away", type=q["type"]["name"], subtype=sub(q["subtypes"]), period=q["period"], start=q["start"]["frame"], end=q["end"]["frame"], passer=g(q["from"], "id"), receiver=g(q["to"], "id"), x=q["start"]["x"], y=q["start"]["y"], ex=q["end"]["x"], ey=q["end"]["y"]) for q in E]); gk = {s: [p.player_id for p in t.players if "goalkeeper" in str(p.starting_position).lower()] for s, t in (("Home", home), ("Away", away))}; return T, e, gk


def convert(g):
    T, e, gk = read_epts_game() if g == 3 else read_csv_game(g); P, fr, _, _ = T["Home"]; assert np.array_equal(P, T["Away"][0]) and np.array_equal(fr, T["Away"][1]); balls = [T[s][3][:, -1] for s in T]; assert np.allclose(*balls, equal_nan=True); A = dict(match=f"Metrica {g}", format="EPTS and JSON" if g == 3 else "CSV", frames=len(fr), frames_per_second=25.0, frame_gaps=int((np.diff(fr) != 1).sum()), periods=len(set(P)))
    if g != 3: t = pd.read_csv(f"{SRC}/Sample_Game_{g}/Sample_Game_{g}_RawTrackingData_Home_Team.csv", skiprows=3, header=None, usecols=[1, 2]).to_numpy(float); A["frames_per_second"] = round(1 / np.median(np.diff(t[:, 1])), 3)
    # positions in metres, periods separately
    M = {s: np.stack(metres(T[s][3][..., 0], T[s][3][..., 1]), -1) for s in T}; S = {s: T[s][2][:-1] for s in T}; R = {}
    for h in (1, 2): q = P == h; R[h] = dict(Home=M["Home"][q][:, :-1], Away=M["Away"][q][:, :-1], Ball=M["Home"][q][:, -1:], first=int(fr[q][0]))
    keeper = {}
    for s in S:
        far = np.nan_to_num(np.nanmean(np.where(np.isnan(R[1][s][..., 0]), np.nan, R[1][s][..., 0]), 0)); far[(~np.isnan(R[1][s][..., 0])).sum(0) < .5 * len(R[1][s])] = 0; keeper[s] = S[s][int(np.argmax(np.abs(far)))]
        if gk: assert keeper[s] in gk[s], (keeper, gk)
    side = lambda h, s: float(np.sign(np.nanmean(R[h][s][:, S[s].index(keeper[s]), 0]))) if (~np.isnan(R[h][s][:, S[s].index(keeper[s]), 0])).any() else np.nan
    on = {h: {s: (~np.isnan(R[h][s][..., 0])).sum(1) for s in S} for h in R}; b = np.concatenate([R[h]["Ball"][:, 0] for h in R]); A |= dict(home_goalkeeper=keeper["Home"], away_goalkeeper=keeper["Away"], goalkeeper_source="metadata and position" if gk else "position", home_side_first_half=side(1, "Home"), home_side_second_half=side(2, "Home"), players_home=len(S["Home"]), players_away=len(S["Away"]), substitutes_used=int(sum((np.isnan(R[1][s][0, :, 0]) & (~np.isnan(np.concatenate([R[h][s][..., 0] for h in R]))).any(0)).sum() for s in S)), frames_with_22_players=float(np.mean(np.concatenate([(on[h]["Home"] == 11) & (on[h]["Away"] == 11) for h in R]))), frames_without_ball=float(np.isnan(b[:, 0]).mean()), player_x_range_m=f"{min(np.nanmin(R[h][s][..., 0]) for h in R for s in S):.1f} to {max(np.nanmax(R[h][s][..., 0]) for h in R for s in S):.1f}", player_y_range_m=f"{min(np.nanmin(R[h][s][..., 1]) for h in R for s in S):.1f} to {max(np.nanmax(R[h][s][..., 1]) for h in R for s in S):.1f}")
    # passes
    e = e.reset_index(drop=True); e["event_row"] = e.index; q = e[e.type == "PASS"].copy(); prev = e.shift(1); sp = (prev.type == "SET PIECE") & (prev.team == e.team) & (prev.passer == e.passer) & (prev.period == e.period); q["reason"] = ""; own = {s: set(S[s]) for s in S}
    q.loc[sp[q.index], "reason"] = "set piece"; q.loc[q.subtype.str.contains("GOAL KICK") & (q.reason == ""), "reason"] = "set piece"; q.loc[q.receiver.isna() & (q.reason == ""), "reason"] = "no receiver"; q.loc[q.passer.isna() & (q.reason == ""), "reason"] = "no passer"
    bad = [(p not in own[t]) or (r not in own[t]) for t, p, r in zip(q.team, q.passer, q.receiver)]; q.loc[np.array(bad) & (q.reason == ""), "reason"] = "player not in the team of the pass"; q.loc[(q.passer == q.receiver) & (q.reason == ""), "reason"] = "passer is receiver"; A |= dict(events=len(e), pass_events=len(q), failed_passes_filed_as_ball_lost=int((e.type == "BALL LOST").sum()), start_after_end=int((q.start > q.end).sum()), events_outside_their_period=int(sum(not (R[h]["first"] <= f < R[h]["first"] + len(R[h]["Ball"])) for h, f in zip(q.period, q.start)))) | {f"excluded: {k}": int(v) for k, v in q[q.reason != ""].reason.value_counts().items()}
    # our synchroniser, unchanged, on the same two-way filtered data as in step 3
    q["own_sync_frame"] = -1
    for h in R:
        c = {k: filter_two_way(R[h][k]) for k in ("Home", "Away", "Ball")}; ball = c["Ball"][:, 0]; bv = PP.velocity_original(c["Ball"])[:, 0]; z = q[(q.period == h) & (q.reason == "")]; naive = (z.start - R[h]["first"]).to_numpy(int); ex, ey = metres(z.x.to_numpy(float), z.y.to_numpy(float)); shift, _ = S3.constant_offset(ball, naive, ex, ey); A[f"own_shift_period_{h}_frames"] = shift
        q.loc[z.index, "own_sync_frame"] = [S3.refine_one(ball, bv, int(np.clip(n + shift, 0, len(ball) - 1)), c[t][:, S[t].index(p)], a, b_) + R[h]["first"] for n, t, p, a, b_ in zip(naive, z.team, z.passer, ex, ey)]
    d = q.own_sync_frame - q.start; d = d[q.reason == ""]; A |= dict(passes_for_import=int((q.reason == "").sum()), own_minus_provider_median_frames=float(d.median()), own_equals_provider_within_2=float((d.abs() <= 2).mean()))
    # write
    o = f"{OUT}/game_{g}"; os.makedirs(o, exist_ok=True); rows = []
    for h in R:
        for k, s in (("Home", "home"), ("Away", "away"), ("Ball", "ball")): f, j = np.where(~np.isnan(R[h][k][..., 0])); rows.append(pd.DataFrame(dict(period=h, frame=f + R[h]["first"], side=s, player_id="ball" if s == "ball" else np.array(S[k])[j], x=R[h][k][f, j, 0].round(5), y=R[h][k][f, j, 1].round(5))))
    pd.concat(rows).to_csv(f"{o}/tracking.csv.gz", index=False, compression=dict(method="gzip", compresslevel=1)); z = q[q.reason == ""]; ex, ey = metres(z.x.astype(float), z.y.astype(float))
    pd.DataFrame(dict(pass_id=[f"M{g}_{i:05d}" for i in z.event_row], period=z.period, frame=z.start, frame_own_sync=z.own_sync_frame, end_frame=z.end, side=z.team.str.lower(), passer_id=z.passer, receiver_id=z.receiver, completed=True, open_play=True, subtype=z.subtype, event_x=ex, event_y=ey)).to_csv(f"{o}/passes.csv", index=False); q.to_csv(f"{o}/all_pass_events.csv", index=False)
    pd.DataFrame([dict(side=s.lower(), player_id=p, goalkeeper=p == keeper[s]) for s in S for p in S[s]]).to_csv(f"{o}/players.csv", index=False); dump(f"{o}/match.json", dict(match_id=f"METRICA_{g}", provider="Metrica Sports", competition="anonymous", date="anonymous" if g != 3 else "2019-02-21", home_team="anonymous home", away_team="anonymous away", frame_rate_hz=25, units="m", origin="centre", pitch_length_m=105, pitch_width_m=68, synchronisation="provider frame and own synchroniser (frame_own_sync)", permission="public sample data, github.com/metrica-sports/sample-data", commit=COMMIT, files={os.path.basename(f): sha(f) for f in sorted(__import__("glob").glob(f"{SRC}/Sample_Game_{g}/*"))})); A["import_check"] = "; ".join(X.check(o)["warnings"]) or "passed"; dump(f"{o}/audit.json", A); return A
if __name__ == "__main__": protocol(); [print(json.dumps(convert(int(g)), indent=0)) for g in (sys.argv[1:] or "123")]
