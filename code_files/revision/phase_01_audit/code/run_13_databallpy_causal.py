"""The ball-direction probe at DataBallPy's OWN frames, under different velocity rules.
Does the shortcut survive when only frames up to that frame may be used?"""
from run_04_databallpy import *
from audit_core import pos_vel_causal_poly
import databallpy
mid = sys.argv[1]
databallpy.get_open_game = lambda provider=None, game_id=None, verbose=False: saved(game_id)
os.chdir(PROJECT)
import step20_databallpy as S20
g = saved(mid); td = g.tracking_data
m = pd.read_csv(f"{DATA}/databallpy/merged_{mid}.csv.gz", dtype=str)
fr = td["frame"].to_numpy(); brk = np.r_[0, np.where(np.diff(fr) != 1)[0] + 1, len(fr)]
idx = {int(f): i for i, f in enumerate(fr)}
home, away = list(g.get_column_ids(team="home")), list(g.get_column_ids(team="away"))
A = {k: td[[f"{c}_{a}" for c in k_ for a in "xy"]].to_numpy(float).reshape(len(td), -1, 2) for k, k_ in (("home", home), ("away", away), ("ball", ["ball"]))}
def per(fn, a): return tuple(np.concatenate(z) for z in zip(*[fn(a[u:v]) for u, v in zip(brk[:-1], brk[1:])]))
def orig(a): p = filter_original(a); return p, velocity_original(p)
def fwd(a): v = np.full_like(a, np.nan); v[:-1] = (a[1:] - a[:-1]) * FPS; return a, v
MODES = {"raw forward difference (as published; reads 1 later frame)": fwd, "original 1 Hz zero-phase filter": orig, "raw backward difference": lambda a: (a, velocity_backward(a)),
         "causal trailing quadratic": lambda a: pos_vel_causal_poly(a, 9, 2)}
D = {n: {k: per(f, A[k]) for k in A} for n, f in MODES.items()}
rows = []
for _, e in m.iterrows():
    i = idx.get(int(float(e.frame))); pc, rc = S20.to_column(g, e.player_id), S20.to_column(g, e.recipient)
    if i is None or pc is None or rc is None: continue
    side, cols = ("home", home) if pc in home else ("away", away)
    if rc not in cols: continue
    P, R = cols.index(pc), cols.index(rc)
    for back in (0, 1, 5, 10):
        j = i - back
        for n in D:
            p, (bp, bv) = D[n][side][0][j], (D[n]["ball"][0][j, 0], D[n]["ball"][1][j, 0])
            to = p - bp; c = (to @ bv) / (np.linalg.norm(to, axis=1) + 1e-9); c[P] = np.nan
            nd = np.linalg.norm(p - p[P], axis=1); nd[P] = np.nan
            if not np.isfinite(c).any(): continue
            rows.append(dict(match=mid, event_id=e.event_id, frames_before=back, velocity_rule=n, hit=int(np.nanargmax(c)) == R, nearest_hit=int(np.nanargmin(nd)) == R, ball_speed=np.linalg.norm(bv), gap=np.linalg.norm(bp - p[P])))
pd.DataFrame(rows).to_csv(f"{DATA}/databallpy/causal_probe_{mid}.csv.gz", index=False); print(mid, len(m))
