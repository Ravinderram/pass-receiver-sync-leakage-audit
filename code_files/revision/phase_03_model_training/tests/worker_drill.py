"""Kill-and-resume drill of the real worker in a scratch folder (P3_ROOT), small data, CPU. usage: worker_drill.py <seconds until the kill> [fail]"""
import os, sys, threading
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")); assert os.environ["P3_ROOT"]; os.environ["P3_MIN_RAM"] = "0"
import p3core as K, p3train as T, run_phase_03 as R
T.PT["epochs"] = 1; T.T_["max_epochs"] = 12; r = K.match_arrays; K.match_arrays = lambda m, o, p="common": {k: v[:150] for k, v in r(m, o, p).items()}; w = T.windows; T.windows = lambda m: {k: v[:400] if v.ndim else v for k, v in w(m).items()}
J = [j for j in K.jobs() if (j["kind"] != "boosting" and j["fold"] == 1 and j["seed"] == 0 and j["offset"] < .3) or (j["kind"] == "boosting" and j["fold"] == 1 and j["offset"] == 0.)]; K.jobs = R.jobs = lambda: J
if "fail" in sys.argv: T.run_boosting = lambda j: 1 / 0
threading.Timer(float(sys.argv[1]), lambda: (print("killed", flush=True), os._exit(9))).start(); c = R.worker(); print("worker code", c, {j["id"]: (K.load(K.REG)[j["id"]]["status"], K.load(K.REG)[j["id"]]["attempts"]) for j in J}); print([(d["resumed"], d["epochs_run"], d["best_val_top1"]) for d in (K.load(f"{K.folder(j)}/done.json") for j in J if j["kind"] == "main") if d]); os._exit(0)
