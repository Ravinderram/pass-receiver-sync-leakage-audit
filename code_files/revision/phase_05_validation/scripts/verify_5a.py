"""Recomputes the reference values from saved predictions and checks that the result tables follow from them. Writes reference_verification.csv.  verify_5a.py"""
from p5core import *
import pandas as pd
R = []; P3 = f"{os.path.dirname(P4)}/phase_03_model_training"
def mean(D): return D.assign(t=D.receiver_rank.astype(int) == 1).groupby(["offset_s", "fold", "seed"], observed=True).t.mean().groupby(["offset_s", "fold"], observed=True).mean().groupby("offset_s").mean()
def add(name, o, v, ref, tol, src): R.append(dict(quantity=name, offset_s=o, recomputed=v, reference=ref, tolerance=tol, agrees=abs(v - ref) <= tol, source=src))
def main():
    protocol(); C = ["fold", "offset_s", "seed", "pass_id", "receiver_rank"]
    for n, f, refs in (("Full network", f"{P3}/out_of_fold_predictions.parquet", (69.3, 63.8)), ("R1, trained without the ball", f"{P4}/predictions/R1.parquet", (63.2, 60.9)), ("GB2", f"{P4}/predictions/GB2.parquet", (65.1, 58.6))):
        D = pd.read_parquet(f, columns=C); assert D.groupby(["offset_s", "seed"]).size().eq(4226).all() and D.seed.nunique() == 10, n; m = mean(D)
        for o, r in zip((0.0, .4), refs): add(n, o, 100 * m[o], r, .05 + 1e-9, os.path.basename(f))
    if os.path.exists(f"{ROOT}/filter_gb2_accuracy.csv"):
        T = pd.read_csv(f"{ROOT}/filter_gb2_accuracy.csv", encoding="utf-8-sig")
        for k in FILTERS:
            for m, f, s in (("GB2", f"{PRED}/GB2_{k}.parquet", SEEDS), ("GB2", f"{PRED}/GB2_{k}.parquet", [0, 1, 2]), ("network", f"{P4}/predictions/S1_{k}.parquet", [0, 1, 2])):
                D = pd.read_parquet(f, columns=C); v = mean(D[D.seed.isin(s)]); t = T[(T["filter"] == k) & (T.model == m) & (T.reading == ("ten seeds" if len(s) == 10 else "seeds 0 to 2"))].set_index("offset_s").top1
                for o in OFFSETS: add(f"{m}, filter {k}, {len(s)} seeds", o, 100 * v[o], 100 * t[o], 1e-6, "filter_gb2_accuracy.csv")
    for st, tab, keys in (("T10", "ablation_table_accuracy.csv", None), ("T11", "training_size_accuracy.csv", SIZES[:4])):
        if not os.path.exists(f"{ROOT}/{tab}"): continue
        T = pd.read_csv(f"{ROOT}/{tab}", encoding="utf-8-sig")
        for s in [x for x in (SETTINGS if st == "T10" else CURVE) if x != "everything" or st == "T11"]:
            D = pd.read_parquet(f"{PRED}/{st}_{s}.parquet", columns=C + ([] if st == "T10" else ["matches"]))
            for n in keys or [5]:
                v = mean(D if keys is None else D[D.matches == n]); t = T[(T.setting == s) & (True if keys is None else T.matches == n)].set_index("offset_s").top1
                for o in OFFSETS: add(f"{st} {s}, {n} matches", o, 100 * v[o], 100 * t[o], 1e-6, tab)
    L = f"{ROOT}/reused_encoders.csv"; J = {j["id"]: j for j in jobs("T11") if j["kind"] == "pretrain"}
    for r in (list(csv.DictReader(open(L, encoding="utf-8"))) if os.path.exists(L) else []):
        x, y = (f"{folder(J[r[k]])}/encoder.pt" for k in ("source_id", "target_id")); assert sha(x) == sha(y) == r["sha256"] and load(f"{folder(J[r['target_id']])}/done.json")["reused_from"]["id"] == r["source_id"], r["target_id"]
    write("reference_verification.csv", R); bad = [r for r in R if not r["agrees"]]; print(len(R), "values checked,", len(bad), "differ"); [print(r) for r in bad[:10]]; [print(r["quantity"], r["offset_s"], round(r["recomputed"], 3), r["reference"]) for r in R[:6]]; return 1 if bad else 0
if __name__ == "__main__": sys.exit(main())
