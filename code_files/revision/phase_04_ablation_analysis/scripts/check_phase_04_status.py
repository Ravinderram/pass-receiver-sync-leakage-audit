"""Shows progress. Only reads files. --watch: live view every 5 seconds; closing it does not stop the training."""
from p4core import *
bar = lambda n, t, w=30: "[" + "#" * int(w * n / t) + "-" * (w - int(w * n / t)) + f"] {100 * n / t:5.1f}%  {n}/{t}"
def text():
    p = load(f"{ROOT}/phase_04_progress.json")
    if not p: return "The queue has not been started.", None
    alive = Lock().held(); m = p["estimated_remaining_minutes"]; L = [f"PHASE 4   {time.strftime('%H:%M:%S')}   {p['state']} {p.get('sub_phase') or ''}   queue {'running' if alive else 'NOT running'}   (updated {p['updated'][11:]})", "", "All jobs   " + bar(p["completed"], p["total_jobs"])] + [f"  {s}       " + bar(v["done"], v["total"]) for s, v in p["sub_phases"].items()] + ["", "Experiments  " + "  ".join(f"{e} {v['done']}/{v['total']}" for e, v in p["experiments"].items() if 0 < v["done"] < v["total"])]
    L += [f"Running {p['running']}   failed {p['failed']}   blocked {p['blocked']}   remaining {p['remaining']}", f"Training time so far {p['training_minutes_so_far'] / 60:.1f} h; about {int(m // 60)} h {int(m % 60):02d} min of training left, plus evaluation", f"GPU memory {p.get('gpu_memory_used_mb', '?')} of {p.get('gpu_memory_total_mb', '?')} MB, {p.get('gpu_temperature_c', '?')} °C   disk free {p['disk_free_gb']} GB"] + ([f"Waiting: {p['reason']}"] if p.get("reason") else [])
    for c in p["current"]: L.append(f"Now  {c['job']}" + (f"  epoch {c['epoch'] + 1}" if "epoch" in c else "") + (f"  loss {c['train_loss']:.3f}" if "train_loss" in c else "") + (f"  validation {100 * c['val_top1']:.1f}% (best {100 * c['best_val_top1']:.1f}%)" if "val_top1" in c else ""))
    L.append("Evaluated: " + (", ".join(p["evaluated"]) or "none yet") + "   Reports: " + (", ".join(p["reports_done"]) or "none yet"))
    if not alive and p["remaining"]: L.append("The queue is not running. Start it again with start_phase_04.ps1; it continues where it stopped.")
    return "\n".join(L), p["state"] if not alive else None
def show(): print(text()[0]); return 0
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--watch" not in sys.argv: sys.exit(show())
    os.system(""); end = None
    while end is None:
        try: t, end = text()
        except Exception as x: t, end = f"waiting for the progress file ({x!r})", None
        print("\x1b[H\x1b[J" + t, flush=True); time.sleep(0 if end else 5)
