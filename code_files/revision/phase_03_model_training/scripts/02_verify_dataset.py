"""Checks before training. Stops with exit code 1 if one check fails."""
from p3eval import *
rows = []
def ck(name, ok, detail=""): rows.append(dict(check=name, result="pass" if ok else "FAIL", detail=detail)); print(rows[-1])
ck("Phase 3 protocol checksum", True, open(f"{CONF}/protocol.sha256").read()); ck("Phase 2 manifest checksum", True, PR["manifest"]["sha256"])
f = f"{P2}/configurations/phase_03_eligible_passes.csv"; ck("eligible pass list checksum", sha(f) in json.dumps(MAN["eligible_passes"]), sha(f)); f = f"{P2}/results/pass_table.csv"; ck("pass table checksum", sha(f) == MAN["checksums"]["pass_table"], sha(f))
ck("seven match ids", sorted(MATCHES) == sorted(["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]), " ".join(MATCHES)); mf = {x["fold"]: x for x in MAN["outer_folds"]}
for k in FOLDS: tr, va, te = split(k); ck(f"fold {k} isolation and equality with the manifest", len(set(tr + [va] + te)) == 7 and tr == mf[k]["training_matches"] and va == mf[k]["early_stopping_match"] and te == [mf[k]["test_match"]], f"test {te[0]}, validation {va}")
P = pd.read_csv(f"{P2}/per_pass_probe_predictions.csv", encoding="utf-8-sig", usecols=["pass_id", "lead", "common_primary"] + [f"{k}_{s}" for k in RULES for s in ("slot", "hit")] + ["n_candidates"]); P = P[P.common_primary].set_index(["lead", "pass_id"]); acc, ids = [], None
for o in OFFSETS:
    n = 0
    for m in MATCHES:
        d = match_arrays(m, o); X, y, s = d["X"], d["y"], d["mate_slots"]; n += len(y); pr = X[:, -1, 1:11, 8] > .5; r = np.arange(len(y)); R = rules(d); q = P.loc[round(o * 25)].loc[d["pass_id"]]; same = all((s[r, R[k]] == q[f"{k}_slot"].to_numpy()).all() for k in RULES) and (pr.sum(1) == q.n_candidates.to_numpy()).all() and np.allclose(R["random"], 1 / pr.sum(1))
        ck(f"tensor {m} at {o} s: checksum, shape, finite, one passer, receiver among the candidates, passer not a candidate, empty slots are zero, opponents and ball marked", X.shape[1:] == (13, 23, 11) and np.isfinite(X).all() and (X[:, :, 0, 7] == 1).all() and (X[:, :, 1:, 7] == 0).all() and (s[r, y] == d["receiver_slot"]).all() and (s != d["passer_slot"][:, None]).all() and (X[:, -1, 1:11][~pr] == 0).all() and (pr == (s >= 0)).all() and (X[:, :, 22, 6] == 1).all() and (X[:, -1, 1:11, 4][pr] == 1).all(), f"{len(y)} passes"); ck(f"rules {m} at {o} s equal Phase 2 for every pass", same); acc.append(dict(offset=o, match=m, **{k: (R[k] == y).mean() for k in ("ball_direction", "nearest_teammate")}))
        if ids is None or m not in ids: ids = (ids or {}) | {m: d["pass_id"]}
        else: ck(f"same passes in {m} at {o} s", (ids[m] == d["pass_id"]).all())
    ck(f"4,226 passes at {o} s", n == 4226, str(n))
A = pd.DataFrame(acc).groupby("offset")[["ball_direction", "nearest_teammate"]].mean(); ref = {0.0: (40.6, 28.4), .2: (32.0, 27.5), .4: (31.2, 26.4), .8: (28.8, 24.9), 1.2: (26.3, 23.5)}
for o, r in A.iterrows(): ck(f"macro accuracy at {o} s equals Phase 2", (round(100 * r.iloc[0], 1), round(100 * r.iloc[1], 1)) == ref[o], f"ball direction {100 * r.iloc[0]:.1f}, nearest {100 * r.iloc[1]:.1f}")
c = MAN["preprocessing"]["tensors"]; ck("window steps end at the cutoff", all(v["config"].get("window_offsets", list(range(-36, 1, 3))) == list(range(-36, 1, 3)) for v in c.values()), json.dumps(c["0.4"]["config"])[:300])
bad = []
for l in open(f"{P1}/logs/original_checksums_before.txt", encoding="utf-8", errors="replace"):
    p = l.strip().split(None, 1)
    if len(p) == 2 and len(p[0]) == 64 and sha(f"{PROJECT}/{p[1].lstrip('*./')}") != p[0]: bad.append(p[1])
ck("414 original files unchanged", not bad, "; ".join(bad[:5])); write("dataset_verification.csv", rows); n = sum(r["result"] != "pass" for r in rows); print(len(rows), "checks,", n, "failed"); sys.exit(bool(n))
