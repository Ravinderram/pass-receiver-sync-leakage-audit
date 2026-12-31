"""Pretraining windows (causal filter) for every match. The pass tensors come from Phase 1 and are only checked."""
import p3train as T
from p3core import *
for m in MATCHES: w = T.windows(m); print(m, w["X"].shape, "windows at 5,000 draws per match", str(w["config"]))
