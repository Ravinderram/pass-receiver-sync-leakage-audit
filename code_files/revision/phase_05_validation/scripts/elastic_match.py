"""Plan B, steps 2 and 3: which of our passes has which ELASTIC reference frame. Read-only for every synchroniser."""
from p5core import *
import pandas as pd, prepare_filters as PF
PP, K2 = PF.PP, PF.K2; E_ = f"{ROOT}/external_data/elastic/benchmark"; M3 = ("J03WMX", "J03WN1", "J03WPY"); FIRST = dict(firstHalf=10000, secondHalf=100000); HALF = {1: "firstHalf", 2: "secondHalf"}
OPEN = ("pass", "cross")


def shirts(raw): return {s: {int(x): f"{s.lower()}_{int(j)}" for x, j in zip(t.xID, t.jID)} for s, t in ((s, raw["_match"]["teamsheets"][s].teamsheet) for s in ("Home", "Away"))}
def match_one(m, raw=None):
    raw = raw or PP.load_raw(m); g, u = (pd.read_parquet(f"{E_}/{k}/{m}.parquet") for k in ("gt", "unsynced")); assert len(g) == len(u) and (g.spadl_type == u.spadl_type).all() and (g.player_id == u.player_id).all()
    e = u.assign(frame_id=g.frame_id, receiver=g.receiver_id, receive_frame_id=g.receive_frame_id, half=u.period_id.map(HALF)); e["ref_frame"] = e.frame_id - e.half.map(FIRST); e["receive_frame"] = e.receive_frame_id - e.half.map(FIRST); e["utc"] = pd.to_datetime(e.utc_timestamp).dt.round("ms"); e["row"] = np.arange(len(e))
    p = pd.read_csv(f"{P2}/results/pass_table.csv", dtype={"event_id": str}); p = p[p.match_id == m].copy(); p["utc"] = pd.to_datetime(p.timestamp, utc=True, format="ISO8601").dt.tz_localize(None).dt.round("ms"); N = shirts(raw); p["passer"] = [N[s][k] for s, k in zip(p.team_slot, p.passer_slot)]; p["receiver_ours"] = [N[s][k] for s, k in zip(p.team_slot, p.recipient_slot)]; R = []
    for r in p.to_dict("records"):
        c = e[(e.half == r["half"]) & (e.utc == r["utc"])]; same = c[c.player_id == r["passer"]]; o = dict(status="no event with this original time", ref_frame=np.nan, elastic_row=-1, elastic_type="", elastic_player="", elastic_receiver="", receive_frame=np.nan)
        if len(c):
            q = same if len(same) else c; q = q[q.spadl_type.isin(OPEN)] if q.spadl_type.isin(OPEN).any() else q; z = q.iloc[0]; o = dict(status="ambiguous: several events" if len(q) > 1 else "player corrected" if not len(same) else "type changed" if z.spadl_type not in OPEN else "matched", ref_frame=z.ref_frame, elastic_row=int(z.row), elastic_type=z.spadl_type, elastic_player=z.player_id, elastic_receiver=z.receiver, receive_frame=z.receive_frame)
        R.append(r | o)
    D = pd.DataFrame(R); D["provider_frame"] = D.naive_frame; D["same_receiver"] = D.elastic_receiver == D.receiver_ours; used = D[D.elastic_row >= 0].elastic_row; assert not used.duplicated().any(), "one reference used twice"; ref_open = e[e.spadl_type.isin(OPEN)]
    info = dict(match_id=m, elastic_events=len(e), elastic_passes_and_crosses=len(ref_open), elastic_open_passes_without_partner=int((~ref_open.row.isin(used)).sum()), of_these_inserted_or_failed=int((~ref_open.row.isin(used)).sum()), our_passes=len(D)) | {f"ours: {k}": int(v) for k, v in D.status.value_counts().items()} | dict(receiver_agrees=int(D[D.status == "matched"].same_receiver.sum())); info["elastic_failed"] = int((~ref_open[~ref_open.row.isin(used)].success).sum()); return D, info, raw


def numbering(m, raw):
    """Check of the frame numbers without our synchroniser: at which shift does the ball change its velocity most around ALL reference passes of a half?"""
    g = pd.read_parquet(f"{E_}/gt/{m}.parquet"); g = g[g.spadl_type.isin(OPEN)]; R = []
    for h, k in HALF.items():
        b = raw[k]["Ball"][:, 0]; f = (g[g.period_id == h].frame_id - FIRST[k]).to_numpy(int); s = np.arange(-6, 7); f = f[(f > 12) & (f < len(b) - 12)]; v = lambda a: b[a + 2] - b[a]; w = lambda a: b[a] - b[a - 2]; J = np.array([np.nanmedian(np.linalg.norm(v(f + d) - w(f + d), axis=1)) for d in s]); R.append(dict(match_id=m, half=k, passes=len(f), shift_with_largest_change=int(s[J.argmax()]), change_there=float(J.max()) * 12.5, change_at_0=float(J[6]) * 12.5, change_at_minus_1=float(J[5]) * 12.5, change_at_plus_1=float(J[7]) * 12.5))
    return R
if __name__ == "__main__":
    protocol(); A, I, N = [], [], []
    for m in M3: D, i, raw = match_one(m); A.append(D); I.append(i); N += numbering(m, raw)
    A = pd.concat(A); os.makedirs(f"{RES}/elastic", exist_ok=True); A.to_csv(f"{RES}/elastic/matched_passes.csv", index=False); write("elastic_correspondence.csv", pd.DataFrame(I).fillna(0)); write("elastic_frame_numbering.csv", N); print(pd.DataFrame(I).T.to_string()); print(pd.DataFrame(N).round(3).to_string())
