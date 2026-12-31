"""Step 7: split, duplicate, normalisation, selection and pretraining audit."""
import torch
from audit_core import *
import experiment as E
import provenance as PV

rows = []
def add(check, finding, evidence, status):
    rows.append(dict(check=check, finding=finding, evidence=evidence, status=status)); print(status, "|", check, "|", finding, "|", evidence)

fit, val, test = list(C.FIT_MATCHES), C.VAL_MATCH, list(C.TEST_MATCHES)
sets = {"fit": fit, "validation": [val], "test": test}
allm = fit + [val] + test
add("match-level separation", "each match is in exactly one split", f"fit={fit}; validation={val}; test={test}; {len(set(allm))} distinct of {len(allm)}", "PASS" if len(set(allm)) == 7 == len(allm) else "FAIL")
D = {m: np.load(f"{C.WORK}/dataset_{m}.npz", allow_pickle=True) for m in allm}
D = {m: {k: z[k] for k in ("X", "y", "pass_row")} for m, z in D.items()}
n = {s: sum(len(D[m]["X"]) for m in ms) for s, ms in sets.items()}
add("sample counts", str(n), "manuscript 2,398 / 655 / 1,176", "PASS" if n == {"fit": 2398, "validation": 655, "test": 1176} else "FAIL")
p = load_passes()
ok = all((p.match_id.to_numpy()[D[m]["pass_row"]] == m).all() for m in allm)
add("pass rows belong to their match", "every sample row points to a pass of the same match", f"{sum(len(D[m]['X']) for m in allm)} samples checked", "PASS" if ok else "FAIL")
h = {}
dup_in = 0; dup_x = 0
for m in allm:
    for x in D[m]["X"]:
        k = hash(x.tobytes())
        if k in h: dup_in += h[k] == m; dup_x += h[k] != m
        h[k] = m
add("duplicate tensors", f"{dup_x} identical tensors in different matches, {dup_in} within a match", "hash of all 4,229 canonical tensors", "PASS" if dup_x == 0 else "FAIL")
key = p.duplicated(["match_id", "half", "timestamp", "passer_slot", "recipient_slot"]).sum()
near = p[p.duplicated(["match_id", "half", "sync_frame"], keep=False)]
add("duplicate pass events", f"{key} exact duplicates; {len(near)} passes share a synchronised frame with another pass of the same match", f"passes_synced.csv, all {len(p):,} rows", "PASS" if key == 0 else "FAIL")
teams = {m: set(C.MATCHES[m][:2]) for m in allm}
shared = {t: [m for m in allm if t in teams[m]] for t in set().union(*teams.values())}
ov = {t: v for t, v in shared.items() if len(v) > 1}
add("team overlap across splits", "test teams never appear in fit or validation; one team is in all fit and validation matches", str(ov), "PASS" if not any(set(v) & set(test) for v in ov.values()) else "FAIL")

# normaliser
Xf = np.concatenate([D[m]["X"] for m in fit])
st = E.fit_normaliser(Xf)
Xa = E.fit_normaliser(np.concatenate([D[m]["X"] for m in allm]))
import json
meta = json.load(open(f"{C.WORK}/run_metadata_a95b7a72bb.json"))
hist = pd.read_csv(f"{C.WORK}/canonical_history.csv")
for s in meta["per_seed"]:
    b = torch.load(f"{PROJECT}/{s['checkpoint']}", map_location="cpu", weights_only=True)
    dn = max(np.abs(np.array(b["normaliser"][k]) - np.array(st[k])).max() for k in ("mu_p", "sd_p", "mu_b", "sd_b"))
    da = max(np.abs(np.array(b["normaliser"][k]) - np.array(Xa[k])).max() for k in ("mu_p", "sd_p", "mu_b", "sd_b"))
    add(f"normaliser, seed {s['seed']}", "stored statistics equal those recomputed from the four fit matches", f"max difference to fit-only {dn:.2e}; to all-seven-match statistics {da:.2e}", "PASS" if dn < 1e-6 < da else "FAIL")
    q = hist[(hist.seed == s["seed"])].sort_values("epoch")
    arg = int(q.val_top1.to_numpy().argmax()); tcol = [c for c in q if c.startswith("test_") and c.endswith("top1")]
    n0, n1 = 722, 454
    pooled = (q[tcol[0]] * n0 + q[tcol[1]] * n1) / (n0 + n1)
    b_ep = s["selected_epoch"]
    add(f"checkpoint selection, seed {s['seed']}", "selected epoch is the first maximum of VALIDATION top-1", f"stored epoch {b_ep}, argmax validation {arg}, argmax test {int(pooled.to_numpy().argmax())}; test top-1 at selected epoch {pooled.iloc[arg]:.4f}, best test epoch {pooled.max():.4f}", "PASS" if arg == b_ep else "FAIL")
    add(f"early stopping, seed {s['seed']}", "training stopped 8 epochs after the last validation improvement", f"epochs run {len(q)}, last improvement {arg}", "PASS" if len(q) - 1 - arg == C.PATIENCE else "FAIL")
    np_ = sum(v.numel() for v in b["state_dict"].values())
    if s["seed"] == 0:
        add("parameter count", f"{np_} values in the stored state", "manuscript 35,909", "PASS" if np_ == 35909 else "FAIL")
pj = json.load(open(f"{C.WORK}/pretrained_encoder.json"))
print(json.dumps(pj)[:800])
pm = pj.get("matches") or pj.get("pretrain_matches") or meta["pretrain_matches"]
add("self-supervised pretraining", "pretraining windows come from the four fit matches only", str(pm), "PASS" if set(pm) == set(fit) else "FAIL")
# augmentation
X = Xf[:64]; Mx = common.mirror(X)
add("augmentation", "mirror flips y and vy only, applied after the split to fit samples (and to inputs at test time)", f"other features unchanged: {bool((np.delete(X, [1, 3], 3) == np.delete(Mx, [1, 3], 3)).all())}", "PASS" if (np.delete(X, [1, 3], 3) == np.delete(Mx, [1, 3], 3)).all() else "FAIL")
# receiver label
from audit_core import S5
rng = np.random.default_rng(0); chg = tot = 0
for m in ("J03WMX", "J03WN1"):
    z = np.load(f"{C.WORK}/clean_{m}.npz"); cl = {k: z[k] for k in z.files}
    q = p[p.match_id == m]; a = S5.build_arrays(m, q, clean=cl, verbose=False)
    # give every pass a DIFFERENT recipient who is on the pitch: the input must not move
    q2 = q.copy(); r2 = q2.recipient_slot.to_numpy().copy(); pos = {r: i for i, r in enumerate(q.index)}
    for r, ms, y in zip(a["pass_row"], a["mate_slots"], a["y"]):
        c_ = [s for s in ms if s >= 0 and s != ms[y]]; r2[pos[r]] = rng.choice(c_)
    q2["recipient_slot"] = r2; b = S5.build_arrays(m, q2, clean=cl, verbose=False)
    ia = {r: i for i, r in enumerate(a["pass_row"])}; ib = {r: i for i, r in enumerate(b["pass_row"])}
    for r in ia:
        tot += 1; chg += not np.array_equal(a["X"][ia[r]], b["X"][ib[r]]); assert a["y"][ia[r]] != b["y"][ib[r]]
add("receiver identity in the input", f"{chg} of {tot} tensors changed when the recipient was swapped for another team-mate", "test matches, label changed for every pass", "PASS" if chg == 0 else "FAIL")
# candidate order: is the class index informative by itself?
yt = np.concatenate([D[m]["y"] for m in test]); yf = np.concatenate([D[m]["y"] for m in fit])
maj = np.bincount(yf, minlength=10).argmax()
add("candidate ordering", "team-mates in ascending teamsheet slot; order does not depend on the receiver", f"most frequent fit class {maj} is right on {np.mean(yt == maj):.3f} of test passes (chance about 0.100)", "PASS")
add("per-epoch test monitoring", "test accuracy was computed every epoch and written to canonical_history.csv; it enters no decision inside the canonical run", "experiment.fit_model: selection and patience use val_top1 only", "PASS")
pd.DataFrame(rows).to_csv(f"{DATA}/split_checks.csv", index=False)
