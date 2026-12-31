"""Inference only: the paper's saved checkpoints scored on the original inputs and on
the same passes with the leakage removed. NO model is trained or changed. The models
were fitted on leaky inputs, so a drop mixes two causes (information removed, and
input statistics changed); retraining is needed to separate them (Phase 2)."""
import glob
import torch
from preprocessing import *
import experiment as E

E.torch = torch
ck = {}
for p in glob.glob(f"{C.WORK}/checkpoints/*.pt"):
    b = torch.load(p, map_location="cpu", weights_only=True); i = b["info"]
    k = i.get("key_contents", {})
    if not (k.get("anchor") == "sync_frame" and k.get("keep_space") and k.get("subset") is None and k.get("fit") == list(C.FIT_MATCHES) and k.get("val") == C.VAL_MATCH):
        continue
    sig = k["sig"]
    if any(sig[f] != getattr(C, f) for f in E.TRAINING_FLAGS) or sig["USE_SPACE_FEATURES"] != C.USE_SPACE_FEATURES or sig["EPOCHS"] != C.EPOCHS or sig["WINDOW_SECONDS"] != C.WINDOW_SECONDS or k["lead_s"] not in LEADS or k["seed"] not in C.SEEDS:
        continue
    ck.setdefault((k["lead_s"], k["seed"]), []).append((p, b))
import json                                          # two sets exist at 0.4 s; the run metadata names the canonical one
canon = {os.path.basename(s_["checkpoint"]) for s_ in json.load(open(f"{C.WORK}/run_metadata_a95b7a72bb.json"))["per_seed"]}
ck = {k: v if k[0] != 0.4 else [x for x in v if os.path.basename(x[0]) in canon] for k, v in ck.items()}
print({k: [os.path.basename(p) for p, _ in v] for k, v in sorted(ck.items())})


def inputs(kind, lead, m):
    if kind == "original":
        n = f"dataset_{m}" if lead == 0.4 else f"lead_cache/sync_frame_lead{E.lead_tag(lead)}_{m}"
        z = np.load(f"{C.WORK}/{n}.npz", allow_pickle=True)
    elif kind == "original_truncated":
        z = np.load(f"{CACHE}/diagnostic_original_truncated/lead{lead:.1f}_{m}.npz")
    else:
        z = load_cache(kind, lead, m)
    return z["X"], z["y"], z["pass_row"]


from step8_model import PassReceiverNet
rows, per = [], []
for (lead, seed), v in sorted(ck.items()):
    assert len(v) == 1, (lead, seed, len(v))
    b = v[0][1]; net = PassReceiverNet(); net.load_state_dict(b["state_dict"]); net.to(E.DEVICE).eval()
    for m in list(C.TEST_MATCHES):
        got = {}
        for kind in ("original", "original_truncated", "causal", "cutoff_aware"):
            X, y, pr = inputs(kind, lead, m)
            lg = E.predict_logits(net, E.apply_normaliser(X, b["normaliser"]))
            got[kind] = pd.Series(lg.argmax(1) == y, index=pr)
        common_ = set.intersection(*[set(s.index) for s in got.values()])
        for kind, s in got.items():
            per.append(pd.DataFrame(dict(lead_s=lead, seed=seed, match=m, inputs=kind, pass_row=s.index, hit=s.values)))
            rows.append(dict(lead_s=lead, seed=seed, match=m, inputs=kind, n=len(s), top1=s.mean(), n_common=len(common_), top1_common=s[sorted(common_)].mean()))
r = pd.DataFrame(rows); r.to_csv(f"{DATA}/inference_by_match.csv", index=False)
d = pd.concat(per)
g = d.groupby(["lead_s", "inputs", "seed"]).hit.agg(["mean", "size"]).reset_index()
g = g.groupby(["lead_s", "inputs"]).agg(top1_mean=("mean", "mean"), top1_sd=("mean", "std"), n=("size", "first")).reset_index()
g.to_csv(f"{DATA}/inference_pooled.csv", index=False)
print(g.pivot(index="inputs", columns="lead_s", values="top1_mean").round(4).to_string()); print(g.pivot(index="inputs", columns="lead_s", values="n").to_string())
