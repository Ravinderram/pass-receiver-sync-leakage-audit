"""Reuses finished encoders of the training-size stage for the folds that would train exactly the same encoder again.

An encoder reads only: the ordered training matches of its size, the offset (for the scaling), the settings of its run and the seed. Several folds share the
same first training matches, so their encoders are bit-identical (tests/test_copy_encoders.py). The queue skips a job that is already finished; this program
only puts the finished file there earlier. Nothing else changes. Every copy is written to reused_encoders.csv and marked in its done.json.

  copy_encoders.py --watch     beside the queue, until all copies are made or the queue has ended
  copy_encoders.py --once      copies what is possible now
  copy_encoders.py --status
"""
import collections
from p5core import *
LOG = f"{ROOT}/reused_encoders.csv"; HEAD = "time target_id source_id run training_matches offset_s seed sha256 source_seconds target_config_hash".split()


def groups():
    """[(source job, repeated jobs)] in the order of the queue."""
    G = collections.OrderedDict()
    for j in jobs("T11"):
        if j["kind"] == "pretrain": G.setdefault((j["run"], tuple(subset(j["fold"], j["n"])), j["offset"], j["seed"]), []).append(j)
    return [(v[0], v[1:]) for v in G.values() if len(v) > 1]
def same_work(a, b):
    """True if both configurations agree in everything that the encoder reads."""
    p, q = job_config(a), job_config(b); m = p["training_matches"]; keep = lambda c: {k: v for k, v in c.items() if k not in ("fold", "validation_match", "test_matches", "tensors")} | {"tensors": {x: c["tensors"][x] for x in m}}; return m == q["training_matches"] and keep(p) == keep(q)
def copy(a, b):
    """Copies the encoder of job a to job b. The mark of completion is written last, in one step."""
    if is_done(b) or os.path.exists(f"{folder(b)}/attempts.json"): return False
    if not same_work(a, b): raise RuntimeError(f"{a['id']} and {b['id']} are not the same work")
    d = load(f"{folder(a)}/done.json")
    if d["matches_read"] != subset(b["fold"], b["n"]) or not is_done(a, deep=True): raise RuntimeError(f"{a['id']} cannot be reused")
    f = folder(b); os.makedirs(f, exist_ok=True); t = f"{f}/encoder.pt.copy"; x = open(f"{folder(a)}/encoder.pt", "rb").read()
    with open(t, "wb") as h: h.write(x)
    if sha(t) != d["sha256"]: raise RuntimeError("the copy is damaged")
    if is_done(b): os.remove(t); return False
    os.replace(t, f"{f}/encoder.pt"); c = job_config(b); dump(f"{f}/done.json", d | dict(config=c, config_hash=config_hash(c), seconds=0.0, finished=now(), reused_from=dict(id=a["id"], config_hash=d["config_hash"], seconds=d["seconds"], reason="same ordered training matches, offset, settings and seed")))
    new = not os.path.exists(LOG)
    with open(LOG, "a", encoding="utf-8", newline="") as h: w = csv.writer(h, lineterminator="\n"); new and w.writerow(HEAD); w.writerow([now(), b["id"], a["id"], b["run"], " ".join(d["matches_read"]), b["offset"], b["seed"], d["sha256"], round(d["seconds"], 2), config_hash(c)])
    return True


def main():
    protocol(); G = groups(); a = sys.argv[1:]; n = sum(len(b) for _, b in G)
    if a == ["--status"]: k = max(0, sum(1 for _ in open(LOG, encoding="utf-8")) - 1) if os.path.exists(LOG) else 0; print(f"{k} of {n} copies made; copier {'running' if Lock('copier.lock').held() else 'not running'}"); return 0
    if a not in (["--watch"], ["--once"]): print(__doc__); return 0
    lock = Lock("copier.lock")
    if not lock.acquire(): print("The copier is running already."); return 2
    t0 = time.time(); gone = 0
    while G:
        left = []
        for s, B in G:
            if os.path.exists(f"{folder(s)}/done.json") and is_done(s, deep=True): [copy(s, b) for b in B]
            else: left.append((s, B))
        G = left
        if a == ["--once"]: break
        gone = 0 if Lock().held() else gone + 1
        if gone > 60: break                                                       # the queue has been away for more than two minutes
        time.sleep(2)
    print(f"{now()} copier ends; {sum(len(b) for _, b in G)} repeated jobs without a finished source"); return 0
if __name__ == "__main__": sys.exit(main())
