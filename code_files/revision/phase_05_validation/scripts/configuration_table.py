"""ablation_configuration.csv: the nine settings of Table 10, read from the code that trains them."""
from p5core import *
RUN = {s: r for r, v in RUNS.items() for s in v}; R = []
for s in SETTINGS:
    f = SETTINGS[s]; new = s != "everything"; r = RUN.get(s)
    R.append(dict(setting=s, label=LABEL[s], kind=KIND[s], **{k: "yes" if v else "no" for k, v in f.items()}, inputs="11 features" if f["space"] else "11 columns, pressure and ball distance set to 0", training_run=r if new else "Phase 3 full model", shares_weights_run_with=" ".join(x for x in RUNS.get(r, ()) if x != s) or "none", new_networks=350 if new and RUNS[r][0] == s else 0, new_encoders=350 if new and f["pretrain"] else 0, epoch_selection="validation match, " + ("with" if f["tta"] else "without") + " averaging", in_size_curve="yes" if s in CURVE else "no"))
assert sum(r["new_networks"] + r["new_encoders"] for r in R) == len(jobs("T10")) == 2450
write("ablation_configuration.csv", R); print(len(R), "settings")
