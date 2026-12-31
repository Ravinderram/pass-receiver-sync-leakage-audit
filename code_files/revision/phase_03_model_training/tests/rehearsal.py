"""Dress rehearsal of scripts 08 to 12 in a separate folder. Labels and network scores are RANDOM NUMBERS; nothing about real results is learned.
usage: python tests/rehearsal.py <empty folder>"""
import os, pickle, runpy, shutil, sys, time
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); out = os.path.abspath(sys.argv[1]).replace("\\", "/"); os.environ["P3_ROOT"] = out; os.environ["P3_DEVICE"] = "cpu"; sys.path.insert(0, f"{here}/scripts"); sys.dont_write_bytecode = True
os.makedirs(f"{out}/configurations", exist_ok=True); [shutil.copy(f"{here}/{f}", f"{out}/{f}") for f in ("phase_03_experimental_protocol.json", "configurations/protocol.sha256")]
import numpy as np, p3core as K, p3train as T
assert K.ROOT == out and out != here.replace("\\", "/"); [os.makedirs(d, exist_ok=True) for d in (K.RES, K.PRED, K.FIGS)]; G = np.random.default_rng(0); real = K.match_arrays; mem = {}
def fake(m, o, population="common"):
    if (m, o, population) not in mem: d = real(m, o, population); p = d["mate_slots"] >= 0; d["y"] = np.where(p, G.random(p.shape), -1).argmax(1); d["receiver_slot"] = None; d.pop("receiver_slot"); mem[m, o, population] = d
    return dict(mem[m, o, population])
K.match_arrays = fake
class M:
    n_iter_ = 1
    def predict_proba(s, F): v = np.random.default_rng(len(F)).random(len(F)); return np.c_[1 - v, v]
load0 = pickle.load; pickle.load = lambda f: {s: M() for s in range(10)} if f.name.endswith("models.pkl") else load0(f); T.load_pt = lambda p: None; net = T.PassReceiverNet().eval(); T.load_model = lambda d: (net, {}, K.load(f"{d}/done.json"))
T.logits = lambda m, s, X: np.random.default_rng(int(abs(float(X[0, -1, 0, 0])) * 1e6)).normal(size=(len(X), 10))
for j in K.jobs():
    f = {"pretrain": "encoder.pt", "main": "best.pt", "boosting": "models.pkl"}[j["kind"]]; d = K.folder(j); K.os.makedirs(d, exist_ok=True); open(f"{d}/{f}", "wb").write(b"0"); c = K.job_config(j); n = int(G.integers(10, 30)); h = [dict(epoch=e, train_loss=2 / (e + 1), val_loss=2 / (e + 1), train_top1=.5, val_top1=.4, val_top3=.7, check_error_m=1., constant_velocity_error_m=.8) for e in range(n)]
    K.dump(f"{d}/done.json", dict(file=f, sha256=K.sha(f"{d}/{f}"), config_hash=K.config_hash(c), config=c, matches_read=c["training_matches"] + [c["validation_match"]], history=h, epochs_run=n, best_epoch=3, stopped_early=True, best_val_top1=.4, training_passes=1, validation_passes=1, resumed=0, windows=1, training_windows=1, standardisation={}, seconds=5., gpu_mb=100.))
todo = sys.argv[2:] or ["08", "09", "10", "11", "12"]
for s in ("08_evaluate_models", "09_cross_offset_evaluation", "10_statistical_validation", "11_compare_original_results", "12_generate_visualisations"):
    if s[:2] not in todo: continue
    t = time.time(); print("==", s, flush=True); runpy.run_path(f"{here}/scripts/{s}.py", run_name="__main__"); print("==", s, round(time.time() - t, 1), "s", flush=True)
