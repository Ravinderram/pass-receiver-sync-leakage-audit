"""End-to-end test of ablation configurations: fold 1, 0.4 s, seed 0, training and validation matches only.
Usage: smoke_test.py EXP [EXP ...]   (P3_DEVICE=cpu for the processor)"""
from p4train import *
import p3eval as V, p4train as Q4, pandas as pd, shutil
from p4train import _norm, _fit
OUT = {}
def one(exp):
    v = EXPS[exp]; rule = v["ablation"]; R = []; seen = []; D = f"{CACHE}/smoke_{exp}"; shutil.rmtree(D, ignore_errors=True); os.makedirs(D); f0, w0 = K3.match_arrays, T_windows
    def ck(n, ok, d=""): R.append(dict(check=n, passed=bool(ok), detail=str(d))); print("pass" if ok else "FAIL", exp, n, d, flush=True)
    def spy(m, *a, **k): seen.append(m); return f0(m, *a, **k)
    def spyw(m, *a, **k): seen.append(m); return w0(m, *a, **k)
    K3.match_arrays = spy; Q4.T_windows = spyw; b = dict(exp=exp, fold=1, offset=0.4, seed=0); j = b | dict(kind="main", encoder_seed=0); j["id"] = job_id(**j); q = b | dict(kind="pretrain"); q["id"] = job_id(**q); e = None; ps = pmb = 0
    try:
        tr, va = development(1, 0.4, v["filter"]); st = fit(tr["X"], rule); full = _norm(va["X"], _fit(tr["X"])); Z = prepare(va["X"], st, rule); ck("input shape", Z.shape[1:] == (13, 23, 11) and np.isfinite(Z).all(), Z.shape)
        ck("ball object absent" if rule == "R1" else "ball object present", (Z[:, :, 22] == 0).all() == (rule == "R1")); ck("ball velocity", (Z[:, :, 22, 2:4] == 0).all() == (rule in ("R1", "R2", "R4", "R5"))); ck("player velocity", (Z[:, :, :22, 2:4] == 0).all() == (rule in ("R3", "R4"))); ck("distance to ball", (Z[..., 10] == 0).all() == (rule == "R1")); ck("player positions, flags and pressure unchanged", np.array_equal(Z[:, :, :22, [0, 1, 4, 5, 6, 7, 8, 9]], full[:, :, :22, [0, 1, 4, 5, 6, 7, 8, 9]])); ck("static ball", bool((Z[:, :, 22, :2] == Z[:, -1:, 22, :2]).all()) == (rule in ("R1", "R5")))
        if v["pretraining"]:
            p = run_pretrain(q, out=f"{D}/enc"); ps, pmb = p["seconds"], p["gpu_mb"]; ck("pretraining loss falls", p["history"][-1]["train_loss"] < p["history"][0]["train_loss"], [round(h["train_loss"], 2) for h in p["history"]]); e = T.load_pt(f"{D}/enc/encoder.pt"); r = T.load_pt(f"{P3}/pretrained_encoders/pretrain_fold1_off0.4_seed0/encoder.pt"); ck("own encoder, not the Phase 3 encoder", e is not None and any(not torch.equal(e[k], r[k]) for k in e))
        else:
            try: run_main(j, encoder={"x": 0}, out=f"{D}/no"); ok = False
            except RuntimeError: ok = True
            ck("start weights cannot be loaded", ok)
        m = T.PassReceiverNet().to(DEV); x = T.gpu(Z[:64]); lg = m(x); torch.nn.functional.cross_entropy(lg, T.gpu(va["y"][:64])).backward(); g = sum(float(z.grad.abs().sum()) for z in m.parameters()); ck("forward, loss, backward", lg.shape == (64, 10) and np.isfinite(g) and g > 0); pr = va["mate_slots"] >= 0; ck("absent team-mates get probability 0", (lg.softmax(1).detach().cpu().numpy()[~pr[:64]] == 0).all())
        a = run_main(j, epochs=3, encoder=e, out=f"{D}/a"); ck("training loss falls", a["history"][-1]["train_loss"] < a["history"][0]["train_loss"], [round(h["train_loss"], 3) for h in a["history"]]); ck("35,909 parameters", T.count_params(m) == 35909)
        s = run_main(j, epochs=3, encoder=e, out=f"{D}/b", stop_after=1) is None and not os.path.exists(f"{D}/b/done.json"); c = run_main(j, epochs=3, encoder=e, out=f"{D}/b"); wa, wb = T.load_pt(f"{D}/a/best.pt"), T.load_pt(f"{D}/b/best.pt"); ck("stop and resume give the same weights", s and c["resumed"] == 1 and all(torch.equal(wa[k], wb[k]) for k in wa))
        mm, st2, i = T.load_model(f"{D}/a"); z = V.softmax_present(predict(mm, st2, va["X"], rule), pr); ck("restored model repeats its validation accuracy", abs((z.argmax(1) == va["y"]).mean() - a["best_val_top1"]) < 1e-6, round(a["best_val_top1"], 4)); ck("rule stored with the model", i["ablation"] == rule and i["filter"] == v["filter"] and i["exp"] == exp)
        ck("held-out match never read", split(1)[2][0] not in seen, sorted(set(seen))); ck("job list has this experiment", sum(x["exp"] == exp and x["kind"] == "main" for x in jobs()) == 7 * len(v["offsets"]) * len(v["seeds"]))
        OUT[exp] = dict(passed=all(r["passed"] for r in R), finished=now(), device=DEV.type, checks=R, pretrain_seconds=ps, epoch_seconds=float(np.mean([h["seconds"] for h in a["history"][1:]])), gpu_mb=max(pmb, a["gpu_mb"]), result_mb=sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(D) for f in fs) / 2 ** 20 / 2); dump(f"{LOGS}/smoke_{exp}.json", OUT[exp])
    finally: K3.match_arrays = f0; Q4.T_windows = w0; shutil.rmtree(D, ignore_errors=True)
[one(e) for e in sys.argv[1:]]; print({e: (o["passed"], round(o["pretrain_seconds"], 1), round(o["epoch_seconds"], 3)) for e, o in OUT.items()}); sys.exit(not all(o["passed"] for o in OUT.values()))
