"""Test A continued: ONE future frame at a time, and intervals of growing length, on
20 randomly chosen passes per match (seed 20261229). Sampling is justified because
the filter is linear and time-invariant, so the response to one altered frame is a
property of the filter, not of the pass; the runs below check that."""
from preprocessing import *
from audit_core import _per_segment
mid = sys.argv[1]
raw = load_raw(mid); raw.pop("_match")
use = np.load(f"{C.WORK}/dataset_{mid}.npz", allow_pickle=True)["pass_row"]
pick = np.sort(np.random.default_rng(20261229).choice(use, 20, replace=False))
P_ = load_passes(mid).loc[pick]
SINGLE = list(range(1, 41)) + list(range(45, 101, 5)) + [120, 150]
rows = []
for row, r in P_.iterrows():
    ps = PassSlice(raw, r); base = {m: smooth(ps.raw, m) for m in ("original", "causal")}
    for lead in LEADS:
        cut = ps.cutoff(lead)
        X = {m: sample(ps, lead, m, clean=base[m])[0] for m in base}
        for kind, ks in (("single frame", SINGLE), ("interval 1..k", (1, 2, 5, 10, 25, 50, 100))):
            for k in ks:
                if cut + k >= len(ps.raw["Ball"]): continue
                b = ps.raw["Ball"].copy()
                sl = slice(cut + k, cut + k + 1) if kind == "single frame" else slice(cut + 1, cut + k + 1)
                b[sl, 0, 0] += 1.0                       # one metre
                for m in base:
                    if X[m] is None or (m == "causal" and k % 5 and k > 5): continue
                    c = dict(base[m]); c.update(smooth({"Ball": b}, m, keys=("Ball",)))
                    q = compare(X[m], sample(ps, lead, m, clean=c)[0])
                    rows.append(dict(match=mid, pass_row=row, lead_s=lead, mode=m, kind=kind, k=k, ms_after_cutoff=k * 40, max_abs=q["max_abs"],
                                     last_ball_velocity=q["last_ball_velocity"], last_ball_position=q["last_ball_position"]))
d = pd.DataFrame(rows); d.to_csv(f"{DATA}/tests/sweep_{mid}.csv.gz", index=False)
g = d[(d["mode"] == "original") & (d.kind == "single frame")]
print(mid, "furthest single frame that changes any feature by more than the tolerance:", g[g.max_abs > TOL].k.max()); print(d[d["mode"] == "causal"].max_abs.max())
