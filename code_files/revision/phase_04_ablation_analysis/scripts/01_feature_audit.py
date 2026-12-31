"""Feature dependency audit. The table is written by hand from the code; the numeric columns come from
changing the ball or the velocities in real training inputs and looking at which channels change."""
from p4core import *
import pandas as pd
sys.path[:0] = [f"{P1}/code"]
import preprocessing as PP
import experiment as E
W = lambda n, d: atomic(f"{ROOT}/{n}", "\ufeff" + pd.DataFrame(d).to_csv(index=False, lineterminator="\n"))
NAMES = ["x", "y", "vx", "vy", "team-mate flag", "opponent flag", "ball flag", "passer flag", "present flag", "distance to nearest opponent", "distance to ball"]
# numeric part: training and validation data of fold 1 only
tr, va = development(1, 0.4); X = tr["X"][:600]; st = E.fit_normaliser(tr["X"])
def rebuild(X, ball_xy=None, player_v=None, ball_v=None):
    """Derived features are computed again with the original function."""
    X = X.copy()
    if ball_xy is not None: X[:, :, BALL, :2] = ball_xy
    if ball_v is not None: X[:, :, BALL, 2:4] = ball_v
    if player_v is not None: X[:, :, :BALL, 2:4] = player_v * X[:, :, :BALL, PRESENT:PRESENT + 1]
    for s in X: PP.S5.add_space_features(s)
    return X
g = np.random.default_rng(0); n = len(X); chg = {"ball position": rebuild(X, ball_xy=g.uniform(-30, 30, (n, 13, 2))), "ball velocity": rebuild(X, ball_v=g.normal(0, 9, (n, 13, 2))), "player velocity": rebuild(X, player_v=g.normal(0, 4, (n, 13, 22, 2)))}; assert np.array_equal(rebuild(X), X)
eff = {k: {(o, f): bool(np.abs(v[:, :, s, f] - X[:, :, s, f]).max() > 1e-4) for o, s in (("players", slice(0, 22)), ("ball", slice(22, 23))) for f in range(11)} for k, v in chg.items()}
W("results/audit_channel_changes.csv", [dict(object=o, feature=NAMES[f], **{f"changes with {k}": eff[k][o, f] for k in eff}) for o in ("players", "ball") for f in range(11)])
expected = {"ball position": {("ball", 0), ("ball", 1), ("players", 10)}, "ball velocity": {("ball", 2), ("ball", 3)}, "player velocity": {("players", 2), ("players", 3)}}
for k, v in expected.items(): assert {a for a, b in eff[k].items() if b} == v, (k, {a for a, b in eff[k].items() if b})
s2 = E.fit_normaliser(rebuild(tr["X"][:2000], ball_xy=0., ball_v=0.)); s1 = E.fit_normaliser(tr["X"][:2000]); assert s1["mu_p"] == s2["mu_p"] and s1["sd_p"] == s2["sd_p"] and s1["mu_b"] != s2["mu_b"]
C_ = ("feature_name", "source_variable", "direct_dependency", "indirect_dependency", "ball_related", "velocity_related", "model_input_location", "pretraining_involvement", "ablation_action", "verification_method"); R = []
def a(*v): assert len(v) == len(C_), v[0]; R.append(dict(zip(C_, v)))
T1, T2 = "ball_free_verification.csv: raw ball changed, input rebuilt", "tests/test_ablation.py"
a("ball object (token)", "ball tracking", "ball x, y, vx, vy", "-", "yes", "partly", "object 22, all 13 steps", "input object and prediction target", "R1, I1, I4, I5: object absent, all 11 values 0. Present flag 0 removes it from attention and from the pretraining loss", T1)
a("ball position x, y", "ball tracking, causal filter", "ball position", "13 positions show ball movement", "yes", "indirect", "object 22, features 0-1", "input", "R1: 0. R5: position of the last step at all 13 steps", T1)
a("ball velocity vx, vy", "slope of the same trailing fit", "ball velocity", "-", "yes", "yes", "object 22, features 2-3", "input", "R1, R2, R4, R5, I1, I2, I3, I7: 0 after standardisation", T2)
a("ball speed and ball direction", "not a separate feature", "only through vx, vy", "from positions through the GRU", "yes", "yes", "none", "none", "removed together with vx, vy; the GRU can still compute them from positions in R2 to R4, not in R5", "results/audit_channel_changes.csv")
a("ball flag", "constant", "-", "-", "yes", "no", "object 22, feature 6", "input", "R1: 0", T2)
a("distance to ball, players", "player and ball position at the same step", "ball position", "its change over 13 steps shows ball movement", "yes", "indirect", "objects 0-21, feature 10, metres, not standardised", "input", "R1, I1: 0 for all. I5: mean of the training matches. R5, I7: computed again from the static ball position. R2 to R4: kept", T1)
a("distance to ball, ball", "constant 0", "-", "-", "yes", "no", "object 22, feature 10", "input", "stays 0", "results/audit_channel_changes.csv")
a("ball-relative coordinates", "not a separate feature", "-", "attention bias between a player and the ball", "yes", "no", "attention bias, row and column 22", "same", "R1: column 22 has weight 0 because the ball is absent; row 22 is never read", T2)
a("attention: ball as key and value", "GRU state of object 22", "all ball features", "-", "yes", "yes", "attention layer", "same", "R1: masked with -1e9, weight exactly 0", T2)
a("attention: ball as query", "GRU state of object 22", "all ball features", "-", "yes", "yes", "attention output of object 22", "output is scored only in pretraining", "R1: output of object 22 is not used; the head reads objects 1-10 and the pretraining loss skips absent objects", T2)
a("geometric attention bias", "standardised x, y of the last step", "player and ball position", "-", "only pairs with the ball", "no", "edge network", "same", "player pairs kept in all experiments", T2)
a("standardisation of players", "x, y, vx, vy of players, training matches", "-", "-", "no", "yes", "before the network", "same numbers", "unchanged; shown to be independent of the ball", "01_feature_audit.py")
a("standardisation of the ball", "x, y, vx, vy of the ball, training matches", "ball", "-", "yes", "yes", "object 22 only", "same numbers", "R1: replaced by mean 0 and SD 1, not computed", T2)
a("candidate order", "slot number in the team sheet", "-", "-", "no", "no", "objects 1-10", "same", "none needed; the order never uses the ball", T1)
a("mirror augmentation and test-time averaging", "sign of y and vy", "-", "-", "applies to the ball row", "applies to vy", "after ablation", "not used", "zeros stay zero", T2)
a("player position x, y", "player tracking, causal filter", "player position", "13 positions show player movement", "no", "indirect", "objects 0-21, features 0-1", "input and target", "kept in every experiment", T2)
a("player velocity vx, vy", "slope of the same trailing fit", "player velocity", "-", "no", "yes", "objects 0-21, features 2-3", "input", "R3, R4, I3, I6: 0 after standardisation", T2)
a("distance to nearest opponent", "player positions at the same step", "player positions", "its change shows relative movement", "no", "indirect", "objects 0-21, feature 9", "input", "kept in every experiment; does not use the ball", T1)
a("team-mate, opponent, passer and present flags", "line-up, event data", "-", "passer: from the event, not from the ball position", "no", "no", "features 4, 5, 7, 8", "input", "kept", T1)
a("pretraining target, players", "player position 1.0 s later", "future player position (label only)", "-", "no", "label", "pretraining loss", "target", "kept", T2)
a("pretraining target, ball", "ball position 1.0 s later", "future ball position (label only)", "-", "yes", "label", "pretraining loss", "target", "R1, S2: not in the loss. R2 to R5: kept, because the ball itself is still an input", T2)
a("pretraining: choice of windows", "a player within 5 m of the ball", "-", "ball position decides which frames are used", "yes, indirect", "no", "not an input", "sampling", "kept, so that all experiments use the same windows. R1R (no pretraining) does not have this path", "R1 against R1R")
a("pretraining: passer flag", "the player nearest to the ball", "-", "ball position decides which player gets object 0", "yes, indirect", "no", "object 0", "input role", "kept: the same kind of condition as the known passer in the main task. R1R does not have this path", "R1 against R1R")
a("event frame", "ETSY synchronisation with ball and player tracking", "-", "ball decides the anchor frame of a pass", "yes, indirect", "no", "position of the window", "none", "kept by design: the same passes and frames are needed for paired comparison", "documented limit")
a("eligible passes", "no gap in ball or player tracking in the window", "-", "a gap in the ball data removes a pass", "yes, indirect", "no", "population", "same rule", "kept by design: the same 4,226 passes", "documented limit")
a("attacking side", "goalkeeper position up to the cutoff", "-", "-", "no", "no", "sign of x, y, vx, vy", "same", "none needed", T1)
a("cached tensors", "Phase 1 files with all 11 features", "all", "-", "yes", "yes", "read before ablation", "pretraining windows of Phase 3", "files stay complete; the rule is applied in memory in one function for every use, and the rule is part of the configuration hash", T2)
W("feature_dependency_audit.csv", R)
I = {"full (Phase 3), R6, S1": "none", "R1, R1R, S2, I1": "R1", "R2, I2": "R2", "R3, I6": "R3", "R4, I3": "R4", "R5, I7": "R5", "I4": "token", "I5": "token_mean"}
G = {"role and presence flags": lambda r: "yes", "player positions, 13 steps": lambda r: "yes", "distance to nearest opponent": lambda r: "yes", "player velocity": lambda r: "no" if r in ("R3", "R4") else "yes", "ball position, last step": lambda r: "no" if r in ("R1", "token", "token_mean") else "yes", "ball position, 12 earlier steps": lambda r: "no" if r in ("R1", "R5", "token", "token_mean") else "yes", "ball velocity": lambda r: "yes" if r in ("none", "R3") else "no", "distance to ball": lambda r: {"R1": "no", "token_mean": "no (training mean)", "R5": "yes, static ball"}.get(r, "yes"), "ball in attention": lambda r: "no" if r in ("R1", "token", "token_mean") else "yes"}
P = {"full (Phase 3), R6, S1": "own encoder (R6: none)", "R1, R1R, S2, I1": "own ball-free encoder (R1R: none; I1: frozen Phase 3 model)", "I4": "frozen Phase 3 model", "I5": "frozen Phase 3 model"}
W("feature_inclusion_matrix.csv", [{"experiments": e} | {g: f(r) for g, f in G.items()} | {"start weights": P.get(e) or f"own encoder ({e.split(', ')[1]}: frozen Phase 3 model)"} for e, r in I.items()]); print(len(R), "rows; channel test passed"); print(pd.read_csv(f"{ROOT}/feature_inclusion_matrix.csv", encoding="utf-8-sig").T.to_string())
