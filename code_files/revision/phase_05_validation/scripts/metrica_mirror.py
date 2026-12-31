"""Sensitivity: does it matter which way y points in Metrica? kloppy turns y round for the CSV games, the README does not. Seed 0 of every fold, provider and own frame, 0.0 and 0.4 s.  metrica_mirror.py run GAME | collect"""
import metrica_eval as ME
from metrica_eval import *
import torch, p3train as T_, p4train as Q; torch.set_num_threads(2)
protocol(); F = X.model_files(); R = []
for g in ([int(sys.argv[2])] if sys.argv[1] == 'run' else []):
    T, _, _ = all_tensors(g)
    for a, o in ((a, o) for a in ANCHORS for o in (0.0, .4)):
        d = T[a, o]; pr = d["mate_slots"] >= 0
        for t in ("README", "y turned round"):
            x = d["X"].copy()
            if t != "README": x[..., 1] *= -1; x[..., 3] *= -1
            for k in FOLDS:
                for e in ("full", "R1"): m, st, _ = T_.load_model(os.path.dirname(F[f"{e}_{k}_{o:.1f}_0"])); p = V.softmax_present(Q.predict(m, st, x, "none" if e == "full" else "R1"), pr); R.append(dict(match=f"Metrica {g}", anchor=a, offset_s=o, y_axis=t, model=e, fold=k, top1=float((p.argmax(1) == d["y"]).mean())))
                p = Q.boosting_prob(pickle.load(open(F[f"GB2_{k}_{o:.1f}"], "rb")), x, "GB2", 0); R.append(dict(match=f"Metrica {g}", anchor=a, offset_s=o, y_axis=t, model="GB2", fold=k, top1=float((p.argmax(1) == d["y"]).mean())))
if sys.argv[1] == 'run': pd.DataFrame(R).to_parquet(f'{ROOT}/results/metrica/mirror_{g}.parquet'); print('game', g, 'done'); sys.exit(0)
D = pd.concat([pd.read_parquet(f'{ROOT}/results/metrica/mirror_{g}.parquet') for g in (1, 2)]).groupby(["match", "anchor", "offset_s", "model", "y_axis"]).top1.mean().unstack().reset_index(); D["change_points"] = 100 * (D["y turned round"] - D["README"]); write("metrica_y_axis_sensitivity.csv", D); print(D.round(4).to_string())
