"""All 20 figures, from saved results. Greyscale, 300 dpi PNG and vector PDF."""
from p3eval import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False, "axes.linewidth": .8}); K, G, L = "black", "0.45", "0.78"; XL = "Offset before the emitted frame (s)"
rd = lambda n: pd.read_csv(f"{ROOT}/{n}", encoding="utf-8-sig")
def save(f, n):
    for e in ("png", "pdf"): f.savefig(f"{FIGS}/{n}.{e}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.05)
    plt.close(f)
def chain(items, name, size, w=2.1, h=1.05, per=4):
    """Boxes in rows, joined by arrows."""
    n = -(-len(items) // per); f, ax = plt.subplots(figsize=size); ax.axis("off"); ax.set(xlim=(-.05, per * (w + .45) - .4), ylim=(-n * (h + .55) + .5, .05))
    at = lambda i: ((i % per) * (w + .45), -(i // per) * (h + .55))
    for i, t in enumerate(items):
        x, y = at(i); ax.add_patch(Rectangle((x, y - h), w, h, fc="white", ec=K, lw=.9)); ax.text(x + w / 2, y - h / 2, t, ha="center", va="center", fontsize=9.5)
        if i + 1 < len(items):
            a, b = at(i + 1)
            if b == y: ax.annotate("", (a, y - h / 2), (x + w, y - h / 2), arrowprops=dict(arrowstyle="->", lw=.9))
            else: m = y - h - .27; ax.plot([x + w / 2] * 2, [y - h, m], c=K, lw=.9); ax.plot([a + w / 2, x + w / 2], [m, m], c=K, lw=.9); ax.annotate("", (a + w / 2, b), (a + w / 2, m), arrowprops=dict(arrowstyle="->", lw=.9))
    save(f, name)
chain(["Seven matches\n4,226 passes,\nfive offsets", "Causal filter\n(9 past frames)", "Tensors\n13 × 23 × 11", "Seven folds\n5 train, 1 validation,\n1 held out", "Standardisation\nfrom the 5 training\nmatches", "Self-supervised\npretraining,\n5 training matches", "Training\n10 seeds, stop on\nvalidation accuracy", "Weights frozen\nwith a checksum", "Held-out match\nevaluated", "Rules and gradient\nboosting on the\nsame passes", "Test at all\nfive offsets", "Statistics with the\nmatch as the unit"], "fig01_pipeline", (7.4, 3.9))
chain(["Input\n13 steps, 23 objects,\n11 features", "Shared GRU\n11 to 64", "Attention\n4 heads, 64;\ngeometric bias added", "Add input,\nlayer normalisation", "Ten team-mate\nplaces only", "Head\n64 to 64, ReLU,\n64 to 1", "Empty places\nmasked", "Softmax\n10 probabilities"], "fig02_architecture", (7.4, 2.7))
f, ax = plt.subplots(figsize=(7, 3.6)); fill = {"tr": "white", "va": "0.75", "te": "0.15"}; ax.set(xlim=(-.05, 7.05), ylim=(8.4, -.1))
for i, k in enumerate(FOLDS):
    tr, va, te = split(k); [ax.add_patch(Rectangle((x + .03, i + .06), .94, .86, fc=fill["te" if m in te else "va" if m == va else "tr"], ec=K, lw=.8)) for x, m in enumerate(MATCHES)]
for x, k, t in ((0, "tr", "training and pretraining"), (3.1, "va", "validation"), (4.9, "te", "held out")): ax.add_patch(Rectangle((x, 7.6), .3, .45, fc=fill[k], ec=K, lw=.8)); ax.text(x + .4, 7.83, t, va="center", fontsize=10)
ax.set_xticks(np.arange(7) + .5, MATCHES); ax.xaxis.tick_top(); ax.set_yticks(np.arange(7) + .5, [f"Fold {k}" for k in FOLDS]); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]; save(f, "fig03_folds")
# 4, 5: every run is drawn; the thick line is the median while at least half of the 70 runs are still training
H = rd("training_history.csv"); H = H[H.fold.astype(str) != "original"]
def curves(cols, ylab, name, scale=1):
    f, axs = plt.subplots(2, 5, figsize=(7.6, 4), sharex=True, sharey=True)
    for i, (c, lab) in enumerate(cols):
        for a, o in zip(axs[i], OFFSETS):
            p = scale * H[H.offset_s == o].pivot(index="epoch", columns="experiment_id", values=c); a.plot(p.index + 1, p, c=L, lw=.35); k = p.notna().sum(1) >= p.shape[1] / 2; a.plot(p.index[k] + 1, p[k].median(axis=1), c=K, lw=1.6); i == 0 and a.set_title(f"{o} s", fontsize=10.5)
        axs[i, 0].set_ylabel(lab)
    f.supxlabel("Epoch", fontsize=11); f.supylabel(ylab, fontsize=11); f.tight_layout(); save(f, name)
curves([("train_loss", "training"), ("val_loss", "validation")], "Cross-entropy", "fig04_loss_curves"); curves([("train_top1", "training"), ("val_top1", "validation")], "Receiver found (%)", "fig05_accuracy_curves", 100)
R = rd("ranking_metrics.csv"); I = rd("results/match_level_intervals.csv"); S = rd("per_seed_results.csv"); W = rd("per_match_results.csv"); st = {"model": (K, "-", "o"), "gradient_boosting": (K, "--", "s"), "ball_direction": (K, ":", "^"), "passer_direction": (G, "-", "D"), "nearest_teammate": (G, "--", "v"), "random": (G, ":", ""), "most_advanced": (G, "-.", "x")}; nm = lambda m: {"nearest_teammate": "nearest team-mate", "model": "network"}.get(m, m.replace("_", " "))
q = I[I.method == "model"]; f, ax = plt.subplots(figsize=(6, 3.4)); ax.fill_between(q.offset_s, q.bootstrap_low, q.bootstrap_high, color="0.87", lw=0, label="95% interval over matches"); ax.plot(q.offset_s, q["mean"], "o-", c=K, label="mean of seven matches, ten seeds"); [ax.annotate(f"{v:.1f}", (o, v), (0, 8), textcoords="offset points", ha="center", fontsize=10) for o, v in zip(q.offset_s, q["mean"])]; ax.set(xlabel=XL, ylabel="Receiver found (%)"); ax.legend(); save(f, "fig06_accuracy_by_offset")
f, ax = plt.subplots(figsize=(6.6, 3.9))
for m, (c, ls, mk) in st.items(): q = I[I.method == m]; ax.plot(q.offset_s, q["mean"], c=c, ls=ls, marker=mk, ms=5, mfc=c if m == "model" else "white", lw=1.3, label=nm(m))
ax.set(xlabel=XL, ylabel="Receiver found (%)", ylim=(0, None)); ax.legend(loc="center left", bbox_to_anchor=(1, .5)); save(f, "fig07_all_methods")
q = R[R.method == "model"]; f, ax = plt.subplots(figsize=(6, 3.4)); [ax.plot(q.offset_s, 100 * q[f"top{k}"], c=c, ls=ls, marker=mk, mfc="white", label=f"top {k}") for k, c, ls, mk in ((5, G, "-", "v"), (3, K, "--", "s"), (2, G, "--", "^"), (1, K, "-", "o"))]; ax.set(xlabel=XL, ylabel="Receiver among the first k (%)", ylim=(None, 101)); ax.legend(loc="center left", bbox_to_anchor=(1, .5)); save(f, "fig08_top_k")
mw = W[W.method == "model"].pivot(index="match_id", columns="offset_s", values="top1").loc[MATCHES] * 100
def heat(M, name, xl, yl, lab, fmt="{:.1f}", size=(6.2, 3.4)):
    f, ax = plt.subplots(figsize=size); im = ax.imshow(M, cmap="Greys", aspect="auto", vmin=np.nanmin(M) - .15 * np.ptp(M.to_numpy()), vmax=M.max().max() + .25 * np.ptp(M.to_numpy())); mid = np.mean(im.get_clim()); ax.set_xticks(range(M.shape[1]), M.columns); ax.set_yticks(range(len(M)), M.index); ax.tick_params(length=0); [ax.text(j, i, fmt.format(M.iloc[i, j]), ha="center", va="center", color="white" if M.iloc[i, j] > mid + .1 * np.ptp(im.get_clim()) else K) for i in range(len(M)) for j in range(M.shape[1])]; ax.set(xlabel=xl, ylabel=yl); f.colorbar(im, ax=ax, label=lab, pad=.02); [s.set_visible(False) for s in ax.spines.values()]; save(f, name)
heat(mw, "fig09_accuracy_by_match", XL, "Held-out match", "Receiver found (%)")
f, ax = plt.subplots(figsize=(6, 3.3)); [ax.plot(np.full(10, i) + np.linspace(-.18, .18, 10), 100 * S[S.offset_s == o].top1, "o", mfc="white", mec=K, ms=5) for i, o in enumerate(OFFSETS)]; [ax.plot([i - .28, i + .28], [100 * S[S.offset_s == o].top1.mean()] * 2, c=K, lw=1.5) for i, o in enumerate(OFFSETS)]; ax.set_xticks(range(5), OFFSETS); ax.set(xlabel=XL, ylabel="Mean of seven matches (%)"); ax.set_title("One circle per seed; line: mean of ten seeds", fontsize=10.5); save(f, "fig10_seeds")
for k, n in (("top1", "fig11_cross_offset_top1"), ("top3", "fig12_cross_offset_top3")): M = 100 * rd(f"cross_offset_{k}_matrix.csv").set_index("train_offset_s"); M.columns = OFFSETS; heat(M, n, "Tested at (s)", "Trained at (s)", f"Top-{k[3]} (%)", size=(5.4, 3.7))
D = rd("statistical_validation.csv")
for fam, n, t in (("B", "fig13_advantage_ball_direction", "Network − ball direction\n(percentage points)"), ("A", "fig14_advantage_boosting", "Network − gradient boosting\n(percentage points)")):
    q = D[D.family == fam]; f, ax = plt.subplots(figsize=(6, 3.4)); [ax.plot([i] * 7 + np.linspace(-.12, .12, 7), q[MATCHES].iloc[i], "o", mfc="white", mec=G, ms=4.5, label="one match" if i == 0 else None) for i in range(5)]; ax.errorbar(np.arange(5) + .25, q.mean_difference_points, yerr=[q.mean_difference_points - q.bootstrap_low, q.bootstrap_high - q.mean_difference_points], fmt="s", c=K, ms=5, capsize=3, label="mean and 95% interval"); ax.axhline(0, c=G, lw=.9, ls="--"); ax.set_xticks(range(5), OFFSETS); ax.set(xlabel=XL, ylabel=t); ax.legend(loc="center left", bbox_to_anchor=(1, .5)); save(f, n)
Q = rd("original_vs_corrected_results.csv"); q = Q.iloc[[0, 1, 5]]; f, ax = plt.subplots(figsize=(7, 3.6)); cs = [("A_submitted", "0.15", "submitted paper"), ("B_old_models_corrected_inputs", "0.5", "old models, corrected inputs"), ("C1_new_models_original_split", "0.8", "new models, original two test matches"), ("C2_new_models_seven_folds", "white", "new models, seven held-out matches")]
for i, (c, col, lab) in enumerate(cs):
    v = 100 * q[c].to_numpy(float); ax.bar(np.arange(3) + (i - 1.5) * .2, np.nan_to_num(v), .18, fc=col, ec=K, lw=.8, label=lab); [ax.text(x + (i - 1.5) * .2, (0 if np.isnan(z) else z) + 1, "n/a" if np.isnan(z) else f"{z:.1f}", ha="center", fontsize=8.5) for x, z in enumerate(v)]
ax.set_xticks(range(3), ["0.0 s", "0.4 s", "trained 0.0 s,\ntested 0.4 s"]); ax.set(ylabel="Receiver found (%)", ylim=(0, 92)); ax.legend(ncol=2, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, 1.0)); save(f, "fig15_original_vs_corrected")
B = rd("results/reliability_bins.csv"); f, axs = plt.subplots(1, 5, figsize=(7.8, 2.1), sharey=True)
for a, o in zip(axs, OFFSETS): b = B[(B.offset_s == o) & (B.n >= 50)]; a.plot([0, 1], [0, 1], c=G, ls="--", lw=.8); a.plot(b.mean_confidence, b.accuracy, "o-", c=K, ms=3.5, lw=1.1); a.set_title(f"{o} s", fontsize=10.5); a.set_xticks([0, .5, 1]); a.set_aspect("equal")
axs[0].set_ylabel("Share correct"); f.supxlabel("Probability of the first choice", fontsize=11, y=-.06); save(f, "fig16_reliability")
O = pd.read_parquet(f"{ROOT}/out_of_fold_predictions.parquet", columns=["offset_s", "receiver_rank"]); f, ax = plt.subplots(figsize=(6.4, 3.3))
for i, o in enumerate(OFFSETS): v = O[O.offset_s == o].receiver_rank.value_counts(normalize=True).reindex(range(1, 11), fill_value=0); ax.bar(np.arange(1, 11) + (i - 2) * .16, 100 * v, .15, fc=str(.1 + .2 * i), ec=K, lw=.5, label=f"{o} s")
ax.set_xticks(range(1, 11)); ax.set(xlabel="Rank of the real receiver", ylabel="Passes (%)"); ax.legend(); save(f, "fig17_receiver_rank")
f, ax = plt.subplots(figsize=(6.4, 3.5))
for i, m in enumerate(("model", "gradient_boosting", "passer_direction", "ball_direction", "nearest_teammate")): q = I[I.method == m]; c, _, mk = st[m]; ax.errorbar(np.arange(5) + (i - 2) * .14, q["mean"], yerr=[q["mean"] - q.bootstrap_low, q.bootstrap_high - q["mean"]], fmt=mk, c=c, mfc=c if m == "model" else "white", ms=5, capsize=2, lw=1, label=nm(m))
ax.set_xticks(range(5), OFFSETS); ax.set(xlabel=XL, ylabel="Mean and 95% interval (%)"); ax.legend(loc="center left", bbox_to_anchor=(1, .5)); save(f, "fig18_match_intervals")
f, ax = plt.subplots(figsize=(6, 3.4)); ax.boxplot([mw[o] for o in OFFSETS], whis=(0, 100), widths=.45, medianprops=dict(color=K, lw=1.6)); [ax.plot(np.full(7, i + 1) + .33, mw[o], "o", mfc="white", mec=K, ms=4.5) for i, o in enumerate(OFFSETS)]; ax.set_xticks(range(1, 6), OFFSETS); ax.set(xlabel=XL, ylabel="Accuracy of a match (%)"); save(f, "fig19_match_distribution")
c = rd("computational_cost_summary.csv"); f, ax = plt.subplots(figsize=(6.4, 2.6)); lab = [f"{dict(main='network', pretrain='pretraining', boosting='gradient boosting')[k]}, {p}" for k, p in zip(c.kind, c.protocol)]; ax.barh(lab, c.total_minutes, fc="0.8", ec=K, lw=.8); [ax.text(v, i, f"  {v:.1f} min, {n} jobs", va="center", fontsize=9.5) for i, (v, n) in enumerate(zip(c.total_minutes, c.jobs))]; ax.set(xlabel="Training time (minutes)", xlim=(0, 1.3 * c.total_minutes.max())); ax.invert_yaxis(); save(f, "fig20_training_time")
print(len([x for x in os.listdir(FIGS) if x.endswith(".png")]), "figures")
