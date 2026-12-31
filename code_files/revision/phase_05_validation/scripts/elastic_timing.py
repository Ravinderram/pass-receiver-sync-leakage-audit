"""Plan B, steps 5 to 7: errors of the emitted frames against the ELASTIC reference. Needs elastic_match.py first."""
from p5core import *
import pandas as pd
M3 = ("J03WMX", "J03WN1", "J03WPY"); SRC = dict(own=("Own synchroniser", "sync_frame"), databallpy=("DataBallPy", "dbp_frame"), provider=("Provider event time", "provider_frame"))


def summary(e):
    e = np.asarray(e, float); a = np.abs(e); s = dict(passes=len(e), signed_mean=e.mean(), signed_median=np.median(e), sd=e.std(ddof=1), mean_absolute=a.mean(), median_absolute=np.median(a), p90_absolute=np.quantile(a, .9), rmse=np.sqrt((e ** 2).mean())); return {f"{k}{'' if k == 'passes' else '_frames'}": v for k, v in s.items()} | {f"{k}_ms": 40 * v for k, v in s.items() if k != "passes"} | {f"within_{k}": (a <= k).mean() for k in (0, 1, 2, 5, 25)} | dict(early=(e < 0).mean(), exact=(e == 0).mean(), late=(e > 0).mean(), early_over_2=(e < -2).mean(), late_over_2=(e > 2).mean())
def groups(D):
    """Main group: matched, and all three sources have a frame."""
    ok = D.status == "matched"; return D[ok & D.dbp_frame.notna()].copy()
if __name__ == "__main__":
    protocol(); D = pd.read_csv(f"{RES}/elastic/matched_passes.csv", dtype={"event_id": str}); G = groups(D); R, W, P = [], [], []
    for k, (n, c) in SRC.items():
        G[f"error_{k}"] = G[c] - G.ref_frame; r = [dict(source=n, match_id=m) | summary(G[G.match_id == m][f"error_{k}"]) for m in M3]; q = pd.DataFrame(r); R += r + [dict(source=n, match_id="mean of matches") | q.drop(columns=["source", "match_id"]).mean().to_dict() | dict(passes=len(G))] + [dict(source=n, match_id="all passes together") | summary(G[f"error_{k}"])]
        for o in OFFSETS:
            z = G[f"error_{k}"] - round(o * 25); w = [dict(source=n, offset_s=o, match_id=m, passes=int((G.match_id == m).sum()), window_ends_after_reference=(z[G.match_id == m] > 0).mean(), more_than_2_frames_after=(z[G.match_id == m] > 2).mean(), median_end_minus_reference_ms=40 * z[G.match_id == m].median()) for m in M3]; W += w + [dict(source=n, offset_s=o, match_id="mean of matches") | pd.DataFrame(w).drop(columns=["source", "offset_s", "match_id"]).mean().to_dict() | dict(passes=len(G))]
    # second reading: the largest possible group for each source, and passes left out of the main group
    for k, (n, c) in SRC.items(): q = D[(D.elastic_row >= 0) & D[c].notna()]; R.append(dict(source=n, match_id="every pass with a reference") | summary(q[c] - q.ref_frame))
    G["error_own_minus_databallpy"] = G.sync_frame - G.dbp_frame; keep = ["match_id", "half", "pass_id", "event_id", "eID", "elastic_row", "elastic_type", "same_receiver", "ref_frame", "receive_frame", "sync_frame", "dbp_frame", "provider_frame", *[f"error_{k}" for k in SRC]]; G[keep].to_csv(f"{RES}/elastic/errors_per_pass.csv", index=False); R, W = pd.DataFrame(R), pd.DataFrame(W); write("synchronisation_error_analysis.csv", R); write("elastic_timestamp_validation.csv", W); print(R.set_index(["source", "match_id"]).T.round(3).to_string()); print(W[W.match_id == "mean of matches"].round(3).to_string())
    q = G[["error_own", "error_databallpy", "error_provider"]]; print(q.apply(lambda s: s.clip(-15, 15).value_counts()).fillna(0).astype(int).to_string()); d = G[G.error_own.abs() > 5]; f = G.receive_frame - G.ref_frame; print("own errors over 5 frames:", len(d), "share of these after the reference's reception:", float((d.sync_frame >= d.receive_frame).mean()), "flight time median", f.median())
