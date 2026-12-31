"""Metrics and prediction tables. No torch."""
from p3core import *
sys.path[:0] = [f"{P2}/scripts"]
import numpy as np, pandas as pd
import p2core as K2
import metrics_lib as ML
M_ = ["top1", "top2", "top3", "top5", "mrr", "mean_rank", "median_rank", "nll", "brier", "ece", "roc_auc", "avg_precision"]


def softmax_present(lg, present): z = np.where(present, lg, -np.inf); z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)
def ranks(prob, y): return ML.ranks_from_probs(prob, y)
def ranking(rank): return {**{f"top{k}": float((rank <= k).mean()) for k in (1, 2, 3, 5)}, "mrr": float((1 / rank).mean()), "mean_rank": float(rank.mean()), "median_rank": float(np.median(rank))}
def quality(prob, y, present):
    r = np.arange(len(y)); a, p = ML.pair_auc_ap(prob, y, present.copy()); return dict(nll=float(-np.log(np.clip(prob[r, y], 1e-12, None)).mean()), brier=ML.brier(prob, y), ece=ML.ece(prob, y, 10), roc_auc=a, avg_precision=p)
def metrics(prob, y, present): return ranking(ranks(prob, y)) | quality(prob, y, present)


def snapshot(X, mate_slots, y):
    """The last step of a tensor in the form that the Phase 2 rules need."""
    f = X[:, -1]; m = f[:, 1:11, :2].copy(); m[mate_slots < 0] = np.nan; assert ((f[:, 1:11, 8] > .5) == (mate_slots >= 0)).all(); return dict(passer=f[:, 0, :2], passer_v=f[:, 0, 2:4], ball=f[:, 22, :2], ball_v=f[:, 22, 2:4], mates=m, slots=mate_slots, y=y)
RULES = ("ball_direction", "passer_direction", "nearest_teammate", "most_advanced")
def rules(d): s = snapshot(d["X"], d["mate_slots"], d["y"]); p = K2.predict(s); return {k: p[k] for k in RULES} | {"random": 1 / p["n_candidates"], "present": s["slots"] >= 0}


def boosting_prob(models, X, seed):
    import step7_baselines as B
    F = B.candidate_features(X); pr = B.present_mask(X); p = models[seed].predict_proba(F.reshape(-1, F.shape[2]))[:, 1].reshape(len(X), 10); p = np.where(pr, p, 0.0); return p / np.clip(p.sum(1, keepdims=True), 1e-12, None)


def write(name, d): d = d if isinstance(d, pd.DataFrame) else pd.DataFrame(d); atomic(f"{ROOT}/{name}", ("\ufeff" + d.to_csv(index=False, lineterminator="\n"))); return d
def by_match(d, cols): return d.groupby(["offset_s", "match_id"])[cols].mean()          # seeds first
def parquet(path, d): t = f"{path}.tmp"; d.to_parquet(t, compression="zstd", index=False); os.replace(t, path)
