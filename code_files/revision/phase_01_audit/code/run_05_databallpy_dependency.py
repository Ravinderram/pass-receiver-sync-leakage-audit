"""Test C for DataBallPy: does the frame it assigns to a pass depend on tracking
data recorded AFTER that pass? For N passes per match, 0.5 m Gaussian noise is added
to the ball from 0.4 s before the assigned frame to the end of the match and the
whole match is synchronised again with DataBallPy's own code."""
import time
from run_04_databallpy import *

mid, N = sys.argv[1], int(sys.argv[2])
t0 = time.time(); rng = np.random.default_rng(7 + list(C.MATCHES).index(mid))


def frames_of(g):
    g.synchronise_tracking_and_event_data(verbose=False)
    td = g.tracking_data[["frame", "event_id"]].dropna()
    return dict(zip(td.event_id, td.frame))


g = saved(mid)
base = frames_of(g)
ed = g.event_data
ids = [e for e in ed[ed.databallpy_event.astype(str) == "pass"].event_id if e in base]
pick = rng.choice(len(ids), N, replace=False)
rows = []
for i in sorted(pick):
    e, F = ids[i], base[ids[i]]
    g2 = saved(mid)
    td = g2.tracking_data
    for lag, start in ((0.4, F - 10),):
        m = (td["frame"] > start).to_numpy()
        for c in ("ball_x", "ball_y"):
            a = td[c].to_numpy(copy=True); a[m] += rng.normal(0, 0.5, m.sum()); td[c] = a
        # the parser's velocity/acceleration columns, if any, are recomputed by the synchroniser
        new = frames_of(g2)
        earlier = [k for k in base if base[k] <= start]
        rows.append(dict(match=mid, event_id=e, assigned_frame=int(F), first_altered_frame=int(start) + 1,
                         new_frame=int(new[e]) if e in new else np.nan,
                         earlier_events=len(earlier), earlier_events_moved=sum(new.get(k) != base[k] for k in earlier)))
d = pd.DataFrame(rows); d["frame_change"] = d.new_frame - d.assigned_frame
d.to_csv(f"{DATA}/databallpy/dependency_{mid}.csv", index=False)
print(d.to_string()); print(round(time.time() - t0), "s")
