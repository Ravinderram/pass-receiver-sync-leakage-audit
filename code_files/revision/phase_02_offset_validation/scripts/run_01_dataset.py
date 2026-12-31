"""Pass table with XML event ids, DataBallPy frames for the same events, collision review."""
import glob, xml.etree.ElementTree as ET
from p2core import *
XML = os.path.join(os.path.dirname(PP.PROJECT), ".venv", "Lib", "site-packages", ".data", "idsse_dataset")
allp = PP.load_passes(); T, dup, dbp_info = [], [], []
for m in MATCHES:
    rows = []
    for e in ET.parse(glob.glob(f"{XML}/*events_raw*{m}.xml")[0]).getroot().iter("Event"):
        k = e[0]; rows.append(dict(event_id=e.get("EventId"), k=e.get("EventTime"), kind=k.tag, player=k.get("Player"), xml_recipient=k.get("Recipient"), evaluation=k.get("Evaluation")))
    x = pd.DataFrame(rows); x["k"] = pd.to_datetime(x.k, utc=True, format="ISO8601"); assert x.event_id.is_unique
    p = allp[allp.match_id == m].drop(columns="event_id").copy(); p["pass_row"] = p.index; p["k"] = pd.to_datetime(p.timestamp, utc=True, format="ISO8601")
    j = p.merge(x[x.kind == "Play"], left_on=["k", "pID"], right_on=["k", "player"], how="left", validate="one_to_one")
    assert j.event_id.notna().all() and (j.xml_recipient == j.recipient).all() and (j.evaluation == "successfullyCompleted").all()
    g = pd.read_csv(f"{P1}/data/databallpy/merged_{m}.csv.gz", dtype={"original_event_id": str})
    idx = g.frame.astype(int) - np.where(g.period_id == 1, 10000, 100000); g = g.assign(dbp_frame=idx, dbp_half=np.where(g.period_id == 1, *HALVES))[["original_event_id", "dbp_frame", "dbp_half", "player_id", "recipient"]].rename(columns={"recipient": "old_label"}); assert g.original_event_id.is_unique
    kind = g.merge(x, left_on="original_event_id", right_on="event_id", how="left")
    q = j.merge(g, left_on="event_id", right_on="original_event_id", how="left"); both = q.dbp_frame.notna(); assert (q.dbp_half[both] == q.half[both]).all() and (q.player_id[both] == q.pID[both]).all()
    dbp_info.append(dict(match_id=m, databallpy_passes=len(g), joined_by_event_id=int(both.sum()), not_an_open_play_pass=int((kind.kind != "Play").sum()), play_but_not_in_our_pass_table=int((~g.original_event_id.isin(j.event_id) & (kind.kind == "Play").to_numpy()).sum()), old_time_based_label_wrong=int((q.old_label[both] != q.recipient[both]).sum()), our_passes_without_databallpy_frame=int((~both).sum())))
    q["pass_id"] = m + "_" + q.event_id; T.append(q.drop(columns=["k", "player", "kind", "xml_recipient", "evaluation", "original_event_id", "dbp_half", "player_id", "old_label"]))
    c = q[q.duplicated(["half", "team_slot", "passer_slot", "sync_frame"], keep=False)]
    for n, ((h, f), a) in enumerate(c.groupby(["half", "sync_frame"])):
        a = a.sort_values("k"); u, v = a.iloc[0], a.iloc[1]; t = x[(x.k > u.k) & (x.k < v.k)]; gap = (v.k - u.k).total_seconds()
        dup.append(dict(match_id=m, half=h, emitted_frame=f, pass_id_1=u.pass_id, pass_id_2=v.pass_id, pass_row_1=u.pass_row, pass_row_2=v.pass_row, event_time_gap_s=gap, passer=u.pID, receiver_1=u.recipient, receiver_2=v.recipient, receivers_differ=u.recipient != v.recipient, event_distance_m=np.hypot(u.at_x - v.at_x, u.at_y - v.at_y),
            xml_events_between=len(t), passes_between=int((t.kind == "Play").sum()), databallpy_frame_1=u.dbp_frame, databallpy_frame_2=v.dbp_frame, databallpy_separates_them=u.dbp_frame != v.dbp_frame,
            classification="synchronisation collision" + (" (event times 0.2 s apart, too close for two passes by one player)" if gap < 1 else ""), genuine_separate_events="yes, two XML events" if gap >= 1 else "two XML events, at least one event time is wrong", duplicate_annotation="no", action="kept in the primary population; removed in both sensitivity analyses"))
T = pd.concat(T).sort_values("pass_row"); k = ["match_id", "half", "sync_frame"]
T["collision_same_passer"] = T.duplicated(k + ["team_slot", "passer_slot"], keep=False); T["collision_any"] = T.duplicated(k, keep=False)
T.to_csv(f"{RES}/pass_table.csv", index=False); pd.DataFrame(dup).to_csv(f"{ROOT}/duplicate_event_investigation.csv", index=False, encoding="utf-8-sig"); pd.DataFrame(dbp_info).to_csv(f"{RES}/databallpy_event_mapping.csv", index=False)
print(len(T), T.pass_id.is_unique, T.collision_same_passer.sum(), T.collision_any.sum()); print(pd.DataFrame(dbp_info).to_string()); print(pd.DataFrame(dup).iloc[:, 2:18].to_string())
