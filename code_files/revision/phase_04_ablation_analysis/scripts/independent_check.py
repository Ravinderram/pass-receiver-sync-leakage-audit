"""Recomputes the key Phase 4 results from the saved prediction files with plain pandas code, not with the project functions."""
import os, itertools
import numpy as np, pandas as pd
A = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"; P3 = A + "../phase_03_model_training/"; csv = lambda f: pd.read_csv(A + f, encoding="utf-8-sig")
O = [0.0, .2, .4, .8, 1.2]; worst = {}
def note(k, v): worst[k] = max(worst.get(k, 0.0), float(v))
def load(p, off):
    d = pd.read_parquet(p); d["m"] = d.pass_id.astype(str).str.split("_").str[0]; d["hit"] = (d["receiver_rank"] == 1).astype(float); d["o"] = d[off].astype(float).round(1); return d
def seedmatch(d): return d.groupby(["o", "m", "seed"], observed=True).hit.mean()
full = pd.read_parquet(P3 + "out_of_fold_predictions.parquet", columns=["pass_id", "offset_s", "seed", "receiver_rank"]); full["m"] = full.pass_id.astype(str).str.split("_").str[0]; full["o"] = full.offset_s.astype(float).round(1); full["hit"] = (full.receiver_rank == 1).astype(float)
base = set(full.pass_id.astype(str)); T = {"full": seedmatch(full)}
for f in sorted(os.listdir(A + "predictions")):
    n = f[:-8]
    if n.startswith("cross_"): continue
    d = load(A + "predictions/" + f, "offset_s"); K = d.groupby("mask", observed=True) if n == "masks" else [(n, d)]
    for k, x in K:
        assert not x.duplicated([c for c in ("pass_id", "o", "seed") if c in x]).any(), k
        for _, y in x.groupby(["o", "seed"], observed=True): assert set(y.pass_id.astype(str)) == base, k
        T[k] = seedmatch(x)
po = csv("per_offset_results.csv").set_index(["method", "offset_s"]).top1; mk = csv("inference_masking_results.csv").set_index(["experiment", "offset_s"]).top1; fs = csv("filter_sensitivity_results.csv")
mean = lambda s, o: s.loc[o].groupby("m").mean().mean()
for k, s in T.items():
    for o in sorted(set(s.index.get_level_values(0))):
        ref = po.get((k, o), mk.get((k, o))) if (k, o) in po.index or (k, o) in mk.index else None
        if k == "none": ref = po[("full", o)]  # frozen models without a mask must give the Phase 3 result
        if ref is None: print("no table entry for", k, o); continue
        note("top-1 accuracy", abs(mean(s, o) - ref))
S = csv("statistical_validation.csv"); S["family"] = S.family.fillna("")
signs = np.array(list(itertools.product([1, -1], repeat=7)))
def test(name, d, o, train=None):
    q = S[(S.comparison == name) & (S.metric == "top1") & (S.offset_s.astype(str) == str(o))]; q = q if train is None else q[q.train_offset_s == train]; assert len(q) == 1, (name, o); r = q.iloc[0]; v = d.to_numpy()
    note("mean difference (points)", abs(v.mean() - r.mean_points)); note("sign-flip p", abs((np.abs(signs @ v) >= abs(v.sum()) - 1e-9).mean() - r.p_sign_flip)); assert int((v > 0).sum()) == r.matches_positive
    b = np.random.default_rng(1).choice(v, (20000, 7)).mean(1); note("bootstrap limits, other random numbers (points)", max(abs(np.percentile(b, 2.5) - r.bootstrap_low), abs(np.percentile(b, 97.5) - r.bootstrap_high))); return (np.abs(signs @ v) >= abs(v.sum()) - 1e-9).mean(), r.p_holm
def holm(L):
    p = np.array([a for a, _ in L]); i = np.argsort(p); a = np.maximum.accumulate(p[i] * (len(p) - np.arange(len(p)))).clip(max=1); out = np.empty(len(p)); out[i] = a; note("Holm p", np.abs(out - np.array([h for _, h in L])).max())
D = lambda a, b, o: 100 * (T[a].loc[o] - T[b].loc[o]).groupby("m").mean()
for a, b in (("full", "R1"), ("full", "R2"), ("R1", "I1"), ("full", "R6"), ("full", "GB2")): holm([test(f"{a} minus {b}", D(a, b, o), o) for o in O])
X = {}
for n in ("R1", "R2", "R5", "R3", "R4"):
    d = load(A + f"predictions/cross_{n}.parquet", "test_offset_s"); d = d[(d.train_offset_s.astype(float).round(1) == 0.0) & d.o.isin([0.0, .4])]; s = seedmatch(d); X[n] = 100 * (s.loc[0.0] - s.loc[.4])
c = pd.read_parquet(P3 + "results/cross_offset.parquet"); c = c[c.train_offset_s == 0].pivot(index=["match_id", "seed"], columns="offset_s", values="top1"); fd = 100 * (c[0.0] - c[.4]); fd.index.names = ["m", "seed"]
L = {n: test(f"cross-offset drop: full minus {n}", (fd - v).groupby("m").mean(), .4, 0.0) for n, v in X.items()}; holm([L[n] for n in ("R1", "R2", "R5")])
print(len(T), "methods and masks,", len(base), "passes at every offset and seed; no pass missing or double")
for k, v in worst.items(): print(f"largest difference, {k}: {v:.2g}")
assert max(v for k, v in worst.items() if "bootstrap" not in k) < 1e-5 and worst["bootstrap limits, other random numbers (points)"] < .15; print("independent check passed")
