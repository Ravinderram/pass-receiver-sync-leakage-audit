"""Small complete run: fold 1, 0.4 s, seed 0, training and validation matches only. Measures time and memory."""
import shutil
from p3eval import *
import p3core, p3train as T
import torch
dev = T.DEV.type; D = f"{CACHE}/smoke_{dev}"; shutil.rmtree(D, ignore_errors=True); os.makedirs(D); R = []; seen = []; f0 = p3core.match_arrays; w0 = T.windows
def spy(m, *a, **k): seen.append(m); return f0(m, *a, **k)
def spyw(m, *a, **k): seen.append(m); return w0(m, *a, **k)
p3core.match_arrays = spy; T.development.__globals__["match_arrays"] = spy; T.windows = spyw
def ck(n, ok, d=""): R.append(dict(check=n, passed=bool(ok), detail=str(d))); print("pass" if ok else "FAIL", n, d, flush=True)
j = dict(kind="main", fold=1, offset=0.4, seed=0, encoder_seed=0); j["id"] = job_id(**j); q = dict(kind="pretrain", fold=1, offset=0.4, seed=0); q["id"] = job_id(**q); cpu = dev == "cpu"
p = T.run_pretrain(q, epochs=1 if cpu else None, out=f"{D}/enc"); ck("pretraining runs and the loss falls or is finite", np.isfinite(p["history"][-1]["train_loss"]), [round(h["train_loss"], 3) for h in p["history"]]); e = T.load_pt(f"{D}/enc/encoder.pt"); ck("encoder file can be read again", e is not None)
n = 3; a = T.run_main(j, epochs=n, encoder=e, out=f"{D}/a"); ck("training runs", a["epochs_run"] == n, [round(h["train_loss"], 3) for h in a["history"]]); ck("training loss falls", a["history"][-1]["train_loss"] < a["history"][0]["train_loss"])
ck("a stopped run is not marked as finished", T.run_main(j, epochs=n, encoder=e, out=f"{D}/b", stop_after=1) is None and not os.path.exists(f"{D}/b/done.json")); b = T.run_main(j, epochs=n, encoder=e, out=f"{D}/b"); wa, wb = T.load_pt(f"{D}/a/best.pt"), T.load_pt(f"{D}/b/best.pt"); ck("a resumed run gives exactly the same weights", b["resumed"] == 1 and all(torch.equal(wa[k], wb[k]) for k in wa))
m, st, i = T.load_model(f"{D}/a"); va = p3core.development(1, 0.4)[1]; pr = va["mate_slots"] >= 0; z = softmax_present(T.logits(m, st, va["X"]), pr); M = metrics(z, va["y"], pr); ck("restored model repeats its validation accuracy", abs(M["top1"] - a["best_val_top1"]) < 1e-6, round(M["top1"], 4)); ck("probabilities are valid", np.allclose(z.sum(1), 1) and (z[~pr] == 0).all()); parquet(f"{D}/export.parquet", pd.DataFrame(z).add_prefix("p_")); ck("prediction export", len(pd.read_parquet(f"{D}/export.parquet")) == len(va["y"]))
ck("the held-out match was never read", split(1)[2][0] not in seen, sorted(set(seen))); g = Registry(); ck("registry has all jobs", len(g.d) == len(jobs()), len(g.d))
s = np.mean([h["seconds"] for h in a["history"][1:] + b["history"][1:]]); H = pd.read_csv(f"{PROJECT}/work/canonical_history.csv"); size = sum(os.path.getsize(f"{D}/a/{x}") for x in os.listdir(f"{D}/a")) / 2 ** 20
E = dict(device=dev, seconds_per_epoch=float(s), pretraining_seconds=p["seconds"], gpu_mb_training=a["gpu_mb"], gpu_mb_pretraining=p["gpu_mb"], megabytes_per_run=size, upper_limit_hours=(352 * p["seconds"] + 356 * 60 * s) / 3600, hours_if_30_epochs=(352 * p["seconds"] + 356 * 30 * s) / 3600, note="the number of epochs is not known before training; 60 is the maximum")
dump(f"{LOGS}/smoke_test_{dev}.json", dict(passed=all(r["passed"] for r in R), finished=now(), checks=R, measured=E)); print(json.dumps(E, indent=1)); shutil.rmtree(D); sys.exit(not all(r["passed"] for r in R))
