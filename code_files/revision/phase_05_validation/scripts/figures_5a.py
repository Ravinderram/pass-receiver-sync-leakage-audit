"""Figures of Phase 5A from the result tables. A figure of an unfinished stage is not drawn.  figures_5a.py"""
from p5core import *
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False, "axes.linewidth": .8}); K, G, L_ = "black", "0.45", "0.72"; O_ = np.array(OFFSETS); os.makedirs(f"{ROOT}/figures", exist_ok=True)
rd = lambda n: pd.read_csv(f"{ROOT}/{n}", encoding="utf-8-sig"); FN = {"causal9": "nine frames (main)", "causal7": "seven frames", "causal13": "thirteen frames", "cutoff_aware": "1 Hz, stopped at the cutoff", "raw_backward": "raw differences"}
def save(f, n):
    for e in ("png", "pdf"): f.savefig(f"{ROOT}/figures/{n}.{e}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.05)
    plt.close(f); print(n)
def profiles():
    D = rd("diagnostic_real_curves.csv"); D = D[D.match_id != "mean of matches"]; A = D.groupby(["offset_s", "probe", "seconds_before_cutoff"]).accuracy.mean() * 100; f, X = plt.subplots(1, 5, figsize=(9.4, 2.9), sharey=True)
    for ax, o in zip(X, OFFSETS):
        for p, n, s in (("ball_direction", "Ball direction", dict(c=K, ls="-")), ("passer_direction", "Passer direction", dict(c=G, ls="--")), ("nearest_teammate", "Nearest team-mate", dict(c=K, ls=":"))): a = A[o, p]; ax.plot(a.index, a, lw=1.5, label=n, **s)
        ax.axvspan(0, .36, color="0.92", lw=0); ax.set_xlim(1.46, -.03); ax.set_xticks([1.4, .7, 0]); ax.set_title(f"{o} s", fontsize=11)
    X[0].set_ylabel("Top-1 accuracy (%)"); X[2].set_xlabel("Seconds before the end of the window"); h, l = X[0].get_legend_handles_labels(); f.legend(h, l, loc="upper center", bbox_to_anchor=(.5, -.04), ncol=3); save(f, "fig1_diagnostic_profiles")
def filters():
    T = rd("filter_gb2_accuracy.csv"); T = T[T.reading == "seeds 0 to 2"]; f, X = plt.subplots(1, 5, figsize=(9.4, 2.9), sharey=True)
    for ax, k in zip(X, FN):
        for m, n, s in (("network", "Network", dict(c=K, ls="-", marker="o")), ("GB2", "GB2", dict(c=G, ls="--", marker="s", mfc="white"))): a = T[(T["filter"] == k) & (T.model == m)].set_index("offset_s").top1.loc[OFFSETS] * 100; ax.plot(O_, a, lw=1.4, ms=5, label=n, **s)
        ax.set_title(FN[k].replace(", ", ",\n"), fontsize=10.5); ax.set_xticks([0, .4, .8, 1.2])
    X[0].set_ylabel("Top-1 accuracy (%)"); X[2].set_xlabel("Offset before the emitted frame (s)"); h, l = X[0].get_legend_handles_labels(); f.legend(h, l, loc="upper center", bbox_to_anchor=(.5, -.04), ncol=2); save(f, "fig2_filters_network_gb2")
def ablation():
    S = rd("ablation_table_statistics.csv"); S = S[(S.metric == "top1") & (S.offset_s.astype(str) == "mean of five") & S.comparison.str.endswith(" minus plain") & S.setting.isin(SETTINGS)].drop_duplicates("setting").set_index("setting"); o = [s for s in SETTINGS if s != "plain"][::-1]; f, ax = plt.subplots(figsize=(6.6, 3.7))
    for i, s in enumerate(o): r = S.loc[s]; ax.plot([r.bootstrap_low, r.bootstrap_high], [i, i], c=K, lw=1.6); ax.plot(r[MATCHES].astype(float), [i + .24] * 7, "|", c=G, ms=6); ax.plot(r.mean_points, i, "o", c=K if KIND[s] == "individual" else "white", mec=K, ms=7)
    ax.axvline(0, c=L_, lw=1); ax.set_yticks(range(len(o)), [LABEL[s] for s in o]); ax.set_xlabel("Gain over the plain model, mean of five offsets (points)"); save(f, "fig3_ablation_gains")
def sizes():
    C_ = rd("training_size_fold_curves.csv"); M = C_.groupby(["setting", "matches", "fold"]).top1.mean().reset_index(); f, X = plt.subplots(1, 5, figsize=(9.4, 3), sharey=True)
    for ax, s in zip(X, CURVE):
        for k, g in M[M.setting == s].groupby("fold"): ax.plot(g.matches, 100 * g.top1, c=L_, lw=.9)
        g = M[M.setting == s].groupby("matches").top1.mean(); ax.plot(g.index, 100 * g, c=K, lw=1.8, marker="o", ms=5); ax.set_title(dict(plain="Plain", space="Space features", mirror="Train mirroring", pretrain="Pretraining", everything="Everything")[s], fontsize=11); ax.set_xticks(SIZES)
    X[0].set_ylabel("Top-1 accuracy (%)"); X[2].set_xlabel("Training matches"); save(f, "fig4_training_size")
if __name__ == "__main__":
    profiles(); filters()
    for s, g in (("T10", ablation), ("T11", sizes)): g() if os.path.exists(f"{RES}/evaluated_{s}.json") else print(s, "not finished, no figure")
