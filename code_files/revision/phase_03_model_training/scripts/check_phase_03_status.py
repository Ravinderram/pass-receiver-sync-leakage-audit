"""Shows progress. Only reads files; safe while the queue is running."""
from p3core import *
def show():
    p = load(f"{ROOT}/phase_03_progress.json")
    if not p: print("The queue has not been started."); return 0
    alive = Lock().held(); c = p.get("current") or {}
    print(f"Queue process : {'running' if alive else 'NOT running'}\nState         : {p['state']} (updated {p['updated']})\nJobs          : {p['completed']} of {p['total_jobs']} completed ({p['percent']}%), {p['failed']} failed, {p['remaining']} left\nMain models   : {p['main_runs']}\nStarted       : {p['started']}\nTraining time : {p['training_seconds_so_far'] / 60:.1f} minutes so far\nTime left     : {'not known yet' if p['estimated_remaining_minutes'] is None else str(p['estimated_remaining_minutes']) + ' minutes of training'}")
    print("Mean seconds  : " + ", ".join(f"{k} {'-' if v is None else round(v, 1)}" for k, v in p["mean_seconds"].items())); [print(f"  {k}: {v if not isinstance(v, float) else round(v, 4)}") for k, v in c.items()]
    if not alive and p["remaining"]: print("The queue is not running. Start it again; it continues where it stopped.")
    return 0
if __name__ == "__main__": sys.exit(show())
