"""Reusing an encoder is allowed only if training it again would give the same bits."""
import numpy as np, pytest
from p5core import *
import copy_encoders as CE, p5train as Q


def test_groups(): G = CE.groups(); assert sum(len(b) for _, b in G) == 1000 and all(j["kind"] == "pretrain" and j["stage"] == "T11" and j["n"] < 5 for a, b in G for j in [a, *b]); assert all(CE.same_work(a, b) for a, B in G[::40] for b in B); I = [j["id"] for _, B in G for j in B]; assert len(set(I)) == 1000 and not set(I) & {a["id"] for a, _ in G}
def test_source_comes_first_in_the_queue(): K = {(j["stage"], j["id"]): i for i, j in enumerate(jobs())}; assert all(K["T11", a["id"]] + 5 < K["T11", b["id"]] for a, B in CE.groups() for b in B)
@pytest.mark.parametrize("run,n", [("pretrain", 1), ("everything", 2)])
def test_training_again_gives_the_same_bits(run, n, tmp_path):
    a, B = next((a, B) for a, B in CE.groups() if a["run"] == run and a["n"] == n and a["offset"] == .4 and a["seed"] == 0); b = B[-1]; assert a["fold"] != b["fold"]; x, y = (Q.run_pretrain(j, epochs=2, out=str(tmp_path / str(i))) for i, j in enumerate((a, b))); assert x["sha256"] == y["sha256"] and x["train_loss"] == y["train_loss"] and x["standardisation"] == y["standardisation"]
def test_different_work_is_refused():
    J = [j for j in jobs("T11") if j["kind"] == "pretrain"]; a = J[0]; pick = lambda **k: next(j for j in J if all(j[x] == v for x, v in ({q: a[q] for q in ("run", "n", "fold", "offset", "seed")} | k).items()))
    for k in (dict(seed=1), dict(offset=.2), dict(n=2), dict(run="everything")): assert not CE.same_work(a, pick(**k)), k
    other = [f for f in FOLDS if subset(f, a["n"]) != subset(a["fold"], a["n"])]; assert other
    for f in other: assert not CE.same_work(a, pick(fold=f)), f
def test_copy_is_complete_and_logged(tmp_path, monkeypatch):
    import p5core as P
    monkeypatch.setattr(P, "ENC", str(tmp_path / "enc")); monkeypatch.setattr(CE, "LOG", str(tmp_path / "log.csv")); a, B = CE.groups()[0]; b = B[0]; assert folder(a).startswith(str(tmp_path)); Q.run_pretrain(a, epochs=1, out=folder(a)); assert not is_done(b); assert CE.copy(a, b) and is_done(b, deep=True) and not CE.copy(a, b); d = load(f"{folder(b)}/done.json"); assert d["reused_from"]["id"] == a["id"] and d["config"]["fold"] == b["fold"] and sum(1 for _ in open(CE.LOG)) == 2
    assert d["standardisation"] == Q.statistics(development(b["fold"], b["offset"], b["n"])[0]["X"], b["run"]) and d["matches_read"] == subset(b["fold"], b["n"])
