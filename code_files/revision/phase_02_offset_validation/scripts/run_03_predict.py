"""Per-pass predictions of every probe, for every filter, offset and synchroniser."""
from p2core import *
T = pd.read_csv(f"{RES}/pass_table.csv", dtype={"event_id": str}).set_index("pass_id"); PROB = ["ball_direction", "nearest_teammate", "passer_direction", "most_advanced"]
def table(meth, leads, anchor):
    R = []
    for m in MATCHES:
        for l in leads:
            s = load_snap(meth, l, anchor, m); p = predict(s); ok = s["status"] == "ok"; y = s["y"]; ix = np.arange(len(y))
            r = pd.DataFrame(dict(pass_id=s["pass_id"], match_id=m, method=meth, lead=l, status=s["status"], n_candidates=np.where(ok, p["n_candidates"], 0)))
            for k in PROB:
                r[f"{k}_slot"] = np.where(ok, s["slots"][ix, p[k]], -1); r[f"{k}_hit"] = np.where(ok, p[k] == y, np.nan)
            r["receiver_slot"] = np.where(ok, s["slots"][ix, y], -1); r["ball_direction_defined"], r["passer_direction_defined"] = p["ball_direction_defined"] & ok, p["passer_direction_defined"] & ok
            r["random_expected"] = np.where(ok, 1 / np.maximum(p["n_candidates"], 1), np.nan); r["ball_speed"] = np.linalg.norm(s["ball_v"], axis=1); r["ball_to_passer"] = np.linalg.norm(s["ball"] - s["passer"], axis=1); R.append(r)
    r = pd.concat(R, ignore_index=True); r["collision_same_passer"], r["collision_any"] = r.pass_id.map(T.collision_same_passer), r.pass_id.map(T.collision_any)
    assert (r.receiver_slot[r.status == "ok"].to_numpy() == r.pass_id.map(T.recipient_slot)[r.status == "ok"].to_numpy()).all(); return r
a = table("causal9", FINE + BACKG, "sync_frame"); ok = a[a.status == "ok"].groupby("pass_id").lead.agg(set)
a["common_primary"] = a.pass_id.isin(ok.index[ok.map(lambda s: set(PRIMARY) <= s)]); a["common_exploratory"] = a.pass_id.isin(ok.index[ok.map(lambda s: set(FINE) <= s)]); a["common_background"] = a.pass_id.isin(ok.index[ok.map(lambda s: set(PRIMARY + BACKG) <= s)])
a.to_pickle(f"{RES}/pred_main.pkl")
b = pd.concat([a[a.lead.isin(PRIMARY)]] + [table(x, PRIMARY, "sync_frame") for x in ("causal5", "causal7", "causal11", "causal13", "causal15", "cutoff_aware", "raw_backward")], ignore_index=True)
k = b[(b.status == "ok") & b.method.isin(METHODS)].groupby("pass_id").size(); b["common_methods"] = b.pass_id.isin(k.index[k == len(METHODS) * len(PRIMARY)]); b.to_pickle(f"{RES}/pred_methods.pkl")
c = pd.concat([table("causal9", FINE, "dbp_frame"), table("raw_backward", PRIMARY, "dbp_frame")], ignore_index=True); c.to_pickle(f"{RES}/pred_dbp.pkl")
for n, t in (("main", a), ("methods", b), ("dbp", c)): print(n, len(t)); print(t.groupby(["method", "lead"]).status.value_counts().unstack(fill_value=0).loc[lambda q: q.drop(columns="ok").sum(1) > 0].to_string())
print("common", a[a.lead == 0][["common_primary", "common_exploratory", "common_background"]].sum().to_dict(), "methods", b[(b.lead == 0) & (b.method == "causal9")].common_methods.sum())
print("undefined directions", a[(a.status == "ok") & a.lead.isin(PRIMARY)].groupby("lead")[["ball_direction_defined", "passer_direction_defined"]].agg(lambda v: (~v).sum()).to_dict())
