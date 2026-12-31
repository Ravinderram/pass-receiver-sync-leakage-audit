"""Recomputes the main accuracies of the paper from the saved predictions. Needs only pandas and pyarrow, no raw data. Takes a few seconds."""
import os
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
rev = os.path.join(here, "code_files", "revision")
d = pd.read_parquet(os.path.join(rev, "phase_03_model_training", "out_of_fold_predictions.parquet"),
                    columns=["match_id", "pass_id", "seed", "offset_s", "receiver_rank", "boosting_rank", "receiver_id", "ball_direction_id", "nearest_teammate_id"])
for c in ("receiver_id", "ball_direction_id", "nearest_teammate_id"):
    d[c] = d[c].astype(str)
d["network"] = d.receiver_rank == 1
d["ball_direction"] = d.ball_direction_id == d.receiver_id
d["nearest_teammate"] = d.nearest_teammate_id == d.receiver_id
cols = ["network", "ball_direction", "nearest_teammate"]
# mean over passes, then seeds, then the seven held-out matches
t = d.groupby(["offset_s", "match_id", "seed"], observed=True)[cols].mean().groupby(["offset_s", "match_id"], observed=True).mean().groupby("offset_s").mean()
print("passes", d.pass_id.nunique(), "| matches", d.match_id.nunique(), "| seeds", d.seed.nunique())
print((100 * t).round(1).to_string())
want = {0.0: 69.3, 0.2: 66.4, 0.4: 63.8, 0.8: 55.1, 1.2: 49.5}
bad = [o for o, v in want.items() if abs(100 * t.network[o] - v) > 0.051]
print("Network accuracies agree with Table 9 of the paper." if not bad else f"DIFFERENT at offsets {bad}")
raise SystemExit(bool(bad))
