"""Re-run the DataBallPy comparison OFFLINE from the games DataBallPy itself cached
on this machine, with the original step20 functions, and keep one row per pass."""
import time
from audit_core import *
import databallpy
CACHE_DBP = os.path.join(os.environ["LOCALAPPDATA"], "databallpy", "databallpy", "Cache", "IDSSE")


def no_network(*a, **k):
    raise RuntimeError("network access is disabled in the audit")


import requests                                      # noqa: E402
requests.get = requests.Session.request = no_network


def saved(match_id):
    return databallpy.get_saved_game(match_id, CACHE_DBP)


if __name__ == "__main__":
    mid = sys.argv[1]; t0 = time.time()
    databallpy.get_open_game = lambda provider=None, game_id=None, verbose=False: saved(game_id)
    os.chdir(PROJECT)                                # step20 only makes figures/paper, which exists
    import step20_databallpy as S20
    g0 = saved(mid)
    print("cached game already synchronised:", g0._is_synchronised, "| rows", len(g0.tracking_data))
    print("event columns", list(g0.event_data.columns))
    merged, game = S20.databallpy_pass_frames(mid, verbose=False)
    r = S20.probe_on_frames(merged, game)
    print(mid, r, round(time.time() - t0), "s")
    merged["match"] = mid
    out = f"{DATA}/databallpy"; os.makedirs(out, exist_ok=True)
    merged.astype(str).to_csv(f"{out}/merged_{mid}.csv.gz", index=False)
    pd.DataFrame([{"match": mid, **r}]).to_csv(f"{out}/summary_{mid}.csv", index=False)
