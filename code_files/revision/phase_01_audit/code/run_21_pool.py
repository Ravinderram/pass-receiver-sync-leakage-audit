"""Pools the per-match files of run_13 and run_15."""
from audit_core import *
d = pd.concat([pd.read_csv(f"{DATA}/databallpy/causal_probe_{m}.csv.gz") for m in C.MATCHES])
d.groupby(["frames_before", "velocity_rule"]).agg(n=("hit", "size"), ball_direction=("hit", "mean"), nearest=("nearest_hit", "mean"), ball_speed=("ball_speed", "median"), gap=("gap", "median")).reset_index().to_csv(f"{DATA}/databallpy_causal_probe.csv", index=False)
d = pd.concat([pd.read_csv(f"{DATA}/tests/proxy_{m}.csv.gz") for m in C.MATCHES]); d = d[d.usable]
g = d.groupby("data").offset_frames.agg(passes="size", defined="count", median="median", q25=lambda v: v.quantile(.25), q75=lambda v: v.quantile(.75), share_before=lambda v: (v.dropna() < 0).mean()).reset_index()
g["median_s"] = g["median"] / 25; g.to_csv(f"{DATA}/kick_proxy_real.csv", index=False)
