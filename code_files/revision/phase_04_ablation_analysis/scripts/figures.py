"""The 20 figures, from saved results only. A figure is drawn only when all its experiments are complete. Greyscale, 300 dpi PNG and vector PDF."""
from analyse import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False, "axes.linewidth": .8}); K, G, L_ = "black", "0.45", "0.75"; XL = "Offset before the emitted frame (s)"; O_ = np.array(OFFSETS)
NAME = {"full": "Full input", "R1": "R1 no ball", "R2": "R2 no ball velocity", "R3": "R3 no player velocity", "R4": "R4 no explicit velocity", "R5": "R5 static ball", "R6": "R6 no pretraining", "GB1": "GB1 original boosting", "GB1V": "GB1V plus player velocity", "GB2": "GB2 ball-aware boosting", "ball_direction": "Ball direction rule", "nearest_teammate": "Nearest team-mate", "I1": "I1 ball masked"}
STY = {"full": dict(c=K, ls="-", marker="o"), "R1": dict(c=K, ls="--", marker="s", mfc="white"), "R2": dict(c=G, ls="-", marker="^"), "R3": dict(c=G, ls="--", marker="v", mfc="white"), "R4": dict(c=K, ls=":", marker="D"), "R5": dict(c=L_, ls="-", marker="P"), "R6": dict(c=G, ls="-.", marker="X"), "GB1": dict(c=L_, ls="--", marker="^", mfc="white"), "GB1V": dict(c=G, ls=":", marker="v"), "GB2": dict(c=G, ls="-", marker="D"), "ball_direction": dict(c=L_, ls="-.", marker="x"), "nearest_teammate": dict(c=L_, ls=":", marker="+")}
ACC = lambda n: np.array([100 * frame(n)[frame(n).offset_s == o].groupby("match_id").top1.mean().mean() for o in OFFSETS]); MAT = lambda n, o: 100 * frame(n)[frame(n).offset_s == o].groupby("match_id").top1.mean().loc[MATCHES]
def save(f, n):
    for e in ("png", "pdf"): f.savefig(f"{FIGS}/{n}.{e}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.05)
    plt.close(f); print(n, flush=True)
def line(ax, x, y, n, **k): ax.plot(x, y, **{"lw": 1.3, "ms": 5, "label": NAME[n], **STY[n], **k})
def xo(ax, xl=True): ax.set_xticks(OFFSETS); xl and ax.set_xlabel(XL)
def below(f, ax, ncol=3, y=-.02): h, l = ax.get_legend_handles_labels(); f.legend(h, l, loc="upper center", bbox_to_anchor=(.5, y), ncol=ncol, fontsize=10)
def heat(ax, M, rows, cols, fmt="{:.1f}", lo=None, hi=None):
    M = np.asarray(M, float); lo, hi = np.nanmin(M) if lo is None else lo, np.nanmax(M) if hi is None else hi; ax.imshow(M, cmap="Greys", vmin=lo - .1 * (hi - lo), vmax=hi + .35 * (hi - lo), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): ax.text(j, i, fmt.format(round(M[i, j], 1) + 0.0).replace("-", "−"), ha="center", va="center", color="white" if (M[i, j] - lo) / max(hi - lo, 1e-9) > .72 else "black", fontsize=10.5)
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(rows)), rows); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
def matrix(e): x = cross(e); return 100 * x.groupby(["train_offset_s", "offset_s", "match_id"]).top1.mean().groupby(level=[0, 1]).mean().unstack()
F = {}
def fig(n, *need):
    def w(g): F[n] = (g, need); return g
    return w


@fig("fig01_feature_inclusion")
def f1(n):
    d = pd.read_csv(f"{HERE}/../feature_inclusion_matrix.csv", encoding="utf-8-sig"); d = d.iloc[:, :-1]; C = list(d.columns[1:]); f, ax = plt.subplots(figsize=(7.4, 4.1)); ax.set(xlim=(0, len(C)), ylim=(len(d), 0))
    for i, r in d.iterrows():
        for j, c in enumerate(C): v = str(r[c]); full = v == "yes"; part = v not in ("yes", "no"); ax.add_patch(Rectangle((j + .06, i + .08), .88, .84, fc="0.3" if full else "0.75" if part else "white", ec=K, lw=.7)); ax.text(j + .5, i + .5, "yes" if full else "no" if v == "no" else "static" if "static" in v else "mean", ha="center", va="center", color="white" if full else K, fontsize=9.5)
    ax.set_yticks(np.arange(len(d)) + .5, [e.replace("full (Phase 3), R6, S1", "Full, R6, S1") for e in d.experiments]); ax.set_xticks(np.arange(len(C)) + .5, ["Role and\npresence", "Player\npositions", "Nearest\nopponent", "Player\nvelocity", "Last ball\nposition", "Earlier ball\npositions", "Ball\nvelocity", "Distance\nto ball", "Ball in\nattention"], fontsize=9); ax.xaxis.tick_top(); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]; save(f, n)
@fig("fig02_full_vs_ball_free", "R1")
def f2(n):
    f, ax = plt.subplots(figsize=(6.2, 3.7))
    for e in ("full", "R1"): a = np.array([MAT(e, o) for o in OFFSETS]); x = O_ + (-.012 if e == "full" else .012); ax.vlines(x, a.min(1), a.max(1), color=STY[e]["c"], lw=1, ls="-" if e == "full" else "--"); line(ax, x, a.mean(1), e)
    [line(ax, O_, ACC(e), e) for e in ("GB1", "ball_direction", "nearest_teammate")]; ax.axhline(100 * frame("random").top1.mean(), c=L_, lw=.8); ax.text(1.2, 11.5, "random", fontsize=9, color=G, ha="right"); xo(ax); ax.set(ylabel="Top-1 accuracy (%)", ylim=(0, 80)); ax.legend(fontsize=9.5, loc="upper left", bbox_to_anchor=(1, 1)); save(f, n)
def strip(ax, D, xs):
    """Dots per match, mean and bootstrap interval."""
    for x, d in zip(xs, D): ax.plot(np.full(7, x) + np.linspace(-.02, .02, 7), d, "o", ms=3.5, mfc="white", mec=G, mew=.8); s = describe(d); ax.plot([x + .045] * 2, [s["bootstrap_low"], s["bootstrap_high"]], c=K, lw=1.6); ax.plot(x + .045, s["mean_points"], "s", c=K, ms=5)
    ax.axhline(0, c=K, lw=.7, ls=":")
@fig("fig03_ball_information_gap", "R1")
def f3(n): f, ax = plt.subplots(figsize=(6, 3.4)); strip(ax, [paired(frame("full"), frame("R1"), o) for o in OFFSETS], O_); xo(ax); ax.set_ylabel("Full minus ball-free (points)"); ax.plot([], [], "o", ms=3.5, mfc="white", mec=G, label="one match"); ax.plot([], [], "s-", c=K, ms=5, label="mean and 95% interval"); below(f, ax, 2); save(f, n)
@fig("fig04_ball_free_per_match", "R1")
def f4(n):
    f, A = plt.subplots(1, 5, figsize=(7.4, 3.2), sharey=True, sharex=True)
    for ax, o in zip(A, OFFSETS): a, b = MAT("full", o), MAT("R1", o); y = np.arange(7); ax.hlines(y, a, b, color=L_, lw=2); ax.plot(a, y, "o", c=K, ms=5, label="Full input"); ax.plot(b, y, "s", mfc="white", mec=K, ms=5, label="R1 no ball"); ax.set_title(f"{o} s", fontsize=11); ax.grid(axis="x", c="0.9", lw=.6); ax.set_axisbelow(True)
    A[0].set_yticks(range(7), MATCHES); A[0].invert_yaxis(); A[2].set_xlabel("Top-1 accuracy (%)"); below(f, A[0], 2); save(f, n)
@fig("fig05_boosting_comparison", "R1", "GB2", "GB1V")
def f5(n): f, ax = plt.subplots(figsize=(6.2, 3.7)); [line(ax, O_, ACC(e), e) for e in ("full", "R1", "GB2", "GB1V", "GB1", "ball_direction")]; xo(ax); ax.set_ylabel("Top-1 accuracy (%)"); ax.legend(fontsize=9.5, loc="upper left", bbox_to_anchor=(1, 1)); save(f, n)
@fig("fig06_velocity_ablation", *F5)
def f6(n):
    f, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw=dict(wspace=.3)); E = ("full", "R2", "R3", "R4", "R5", "R1"); base = ACC("full"); [line(a, O_, ACC(e), e) for e in E]; [line(b, O_, ACC(e) - base, e) for e in E[1:]]; b.axhline(0, c=K, lw=.7, ls=":"); a.set_ylabel("Top-1 accuracy (%)"); b.set_ylabel("Difference from full input (points)"); [xo(x) for x in (a, b)]; below(f, a); save(f, n)
@fig("fig07_ablation_heatmap", *F5, "R6", "GB2")
def f7(n): E = [*F5, "R6", "GB2", "GB1"]; f, ax = plt.subplots(figsize=(6.4, 3.6)); b = ACC("full"); heat(ax, [b - ACC(e) for e in E], [NAME[e] for e in E], [f"{o} s" for o in OFFSETS]); ax.set_title("Full input minus variant (points)", fontsize=11); save(f, n)
@fig("fig08_paired_differences", *F5, "R6")
def f8(n):
    E = [*F5, "R6"]; f, A = plt.subplots(1, 5, figsize=(7.4, 3), sharey=True, sharex=True)
    for ax, o in zip(A, OFFSETS):
        for i, e in enumerate(E): s = describe(paired(frame("full"), frame(e), o)); ax.plot([s["bootstrap_low"], s["bootstrap_high"]], [i, i], c=K, lw=1.4); ax.plot(s["mean_points"], i, "s", ms=5, c=K, mfc=K if s["reading"] == "consistent" else "white")
        ax.axvline(0, c=K, lw=.7, ls=":"); ax.set_title(f"{o} s", fontsize=11)
    A[0].set_yticks(range(len(E)), [NAME[e] for e in E]); A[0].invert_yaxis(); A[2].set_xlabel("Full input minus variant (points); filled: all seven matches agree"); save(f, n)
def cm(e, n, t): f, ax = plt.subplots(figsize=(4.8, 3.5)); heat(ax, matrix(e), [f"{o} s" for o in OFFSETS], [f"{o} s" for o in OFFSETS], lo=20, hi=70); ax.set(xlabel="Tested at", ylabel="Trained at"); ax.set_title(t, fontsize=11); save(f, n)
@fig("fig09_cross_offset_full")
def f9(n): cm("full", n, "Full input: top-1 accuracy (%)")
@fig("fig10_cross_offset_ball_free", "R1")
def f10(n): cm("R1", n, "R1 no ball: top-1 accuracy (%)")
@fig("fig11_cross_offset_drop", *F5, "R6")
def f11(n):
    E = ("full", *F5, "R6"); f, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw=dict(wspace=.3, width_ratios=(1.1, 1)))
    for e in E: m = matrix(e); line(a, O_, m.loc[0.0, 0.0] - m.loc[0.0], e)
    xo(a, False); a.set(xlabel="Test offset (s), trained at 0.0 s", ylabel="Accuracy lost (points)"); D = [drops(e, 0., .4).groupby("match_id").mean() for e in E]
    for i, d in enumerate(D): lo, hi = K2.bootstrap(d); b.plot([lo, hi], [i, i], c=K, lw=1.5); b.plot(d.mean(), i, "s", c=K, ms=5); b.plot(d, np.full(7, i) + .22, "o", ms=2.8, mfc="white", mec=G, mew=.7)
    b.set_yticks(range(len(E)), ["Full" if e == "full" else e for e in E]); b.invert_yaxis(); b.set_xlabel("Loss from 0.0 to 0.4 s (points)"); b.axvline(D[0].mean(), c=L_, lw=.8, zorder=0); f.subplots_adjust(wspace=.25); below(f, a, 4); save(f, n)
@fig("fig12_masking_vs_retraining", "R1", "R2", "R4", "I1", "I5")
def f12(n):
    f, A = plt.subplots(1, 3, figsize=(7.4, 3.2), sharey=True)
    for ax, (i, e, t) in zip(A, (("I1", "R1", "All ball information"), ("I2", "R2", "Ball velocity"), ("I3", "R4", "All explicit velocity"))): ax.plot(O_, ACC("full"), "-o", c=K, lw=1.3, ms=5, label="Full input"); ax.plot(O_, ACC(e), "--s", c=K, mfc="white", lw=1.3, ms=5, label="Trained again without it"); ax.plot(O_, ACC(i), ":D", c=G, lw=1.3, ms=5, label="Masked at test time (left panel: I1, 0 m)"); ax.set_title(t, fontsize=11); xo(ax, False)
    A[0].plot(O_, ACC("I5"), "-.^", c=G, mfc="white", lw=1.3, ms=5, label="Masked, mean distance to ball (I5)"); A[0].set(ylabel="Top-1 accuracy (%)", ylim=(0, 75)); A[1].set_xlabel(XL); below(f, A[0], 2, -.06); save(f, n)
@fig("fig13_ball_position_and_velocity", "R1", "R5", "R2")
def f13(n):
    S = [ACC(e) for e in ("R1", "R5", "R2", "full")]; f, ax = plt.subplots(figsize=(6.2, 3.5)); w = .24
    for k, (a, b, t, c) in enumerate(((0, 1, "Static ball position (R5 − R1)", "0.25"), (1, 2, "Earlier ball positions (R2 − R5)", "0.6"), (2, 3, "Explicit ball velocity (full − R2)", "white"))): x = np.arange(5) + (k - 1) * (w + .02); d = S[b] - S[a]; ax.bar(x, d, w, fc=c, ec=K, lw=.8, label=t); [ax.text(p, q + (.12 if q >= 0 else -.12), f"{q:.1f}".replace("-", "−"), ha="center", va="bottom" if q >= 0 else "top", fontsize=9) for p, q in zip(x, d)]
    ax.margins(y=.12); ax.axhline(0, c=K, lw=.7); ax.set_xticks(range(5), OFFSETS); ax.set(xlabel=XL, ylabel="Accuracy added (points)"); below(f, ax, 2); save(f, n)
@fig("fig14_pretraining", "R6")
def f14(n): f, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw=dict(wspace=.28)); line(a, O_, ACC("full"), "full", label="Pretrained"); line(a, O_, ACC("R6"), "R6", label="Random start (R6)"); xo(a); a.set_ylabel("Top-1 accuracy (%)"); a.legend(fontsize=10); strip(b, [paired(frame("full"), frame("R6"), o) for o in OFFSETS], O_); xo(b); b.set_ylabel("Pretrained minus random (points)"); save(f, n)
@fig("fig15_convergence", "R6")
def f15(n):
    a = pd.read_csv(f"{P3}/training_history.csv", encoding="utf-8-sig"); a = a[a.fold.astype(str) != "original"]; b = pd.read_parquet(f"{RES}/history_4C.parquet"); b = b[b.experiment == "R6"]; f, A = plt.subplots(2, 2, figsize=(7.4, 5), sharex=True, gridspec_kw=dict(wspace=.28, hspace=.25))
    for c, o in enumerate((0.0, 0.4)):
        for r, (k, t, s) in enumerate((("val_top1", "Validation top-1 (%)", 100), ("train_loss", "Training loss", 1))):
            for h, l, w in ((a, "-", "Pretrained"), (b, "--", "Random start (R6)")): g = h[h.offset_s == o].groupby("epoch")[k]; q = g.quantile([.25, .5, .75]).unstack()[g.size() >= 35] * s; A[r, c].plot(q.index + 1, q[.5], c=K, ls=l, lw=1.4, label=w); A[r, c].fill_between(q.index + 1, q[.25], q[.75], color="0.5" if l == "-" else "0.8", alpha=.35, lw=0)
            A[r, c].set_ylabel(t)
        A[0, c].set_title(f"{o} s", fontsize=11); A[1, c].set_xlabel("Epoch (while at least 35 of 70 runs train)", fontsize=10)
    below(f, A[0, 0], 2, .03); save(f, n)
@fig("fig16_seed_stability", *F5, "R6", "GB2")
def f16(n):
    E = ("full", *F5, "R6", "GB2"); f, ax = plt.subplots(figsize=(6.4, 3.4)); mk = "os^vD"
    for k, o in enumerate(OFFSETS): ax.plot([100 * frame(e)[frame(e).offset_s == o].groupby("seed").top1.mean().std() for e in E], np.arange(len(E)) + (k - 2) * .11, mk[k], ms=5, c=str(.05 + .18 * k), mfc=str(.05 + .18 * k) if k % 2 == 0 else "white", label=f"{o} s")
    ax.set_yticks(range(len(E)), [NAME[e] for e in E]); ax.invert_yaxis(); ax.set(xlabel="SD over ten seeds of the seven-match mean (points)"); ax.set_xlim(left=0); ax.grid(axis="x", c="0.92"); ax.legend(fontsize=9.5, loc="upper left", bbox_to_anchor=(1, 1)); save(f, n)
@fig("fig17_calibration", "R1", "I1", "GB2")
def f17(n):
    D = {"full": pd.read_parquet(f"{P3}/out_of_fold_predictions.parquet", columns=["offset_s", "predicted_probability", "top1"]).rename(columns={"predicted_probability": "p", "top1": "hit"})}; q = pd.read_parquet(f"{PRED}/masks.parquet", columns=["mask", "offset_s", "p_top", "receiver_rank"], filters=[("mask", "==", "I1")]); D["I1"] = q.assign(offset_s=q.offset_s.astype(float).round(1), p=q.p_top, hit=q.receiver_rank == 1)
    for e in ("R1", "GB2"): q = pd.read_parquet(f"{PRED}/{e}.parquet", columns=["offset_s", "p_top", "receiver_rank"]); D[e] = q.assign(p=q.p_top, hit=q.receiver_rank == 1)
    f, A = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True, gridspec_kw=dict(wspace=.12))
    for ax, o in zip(A, (0.0, 0.4)):
        for e in ("full", "R1", "GB2", "I1"): d = D[e][D[e].offset_s == o]; g = d.groupby(np.minimum((d.p * 10).astype(int), 9)).agg(p=("p", "mean"), hit=("hit", "mean"), k=("p", "size")); g = g[g.k >= 200]; ax.plot(g.p, g.hit, lw=1.3, ms=4.5, label=NAME[e], **(STY[e] if e in STY else dict(c=L_, ls=":", marker="D")))
        ax.plot([0, 1], [0, 1], c=L_, lw=.8, zorder=0); ax.set(title=f"{o} s", xlabel="Probability of the chosen player", xlim=(0, 1), ylim=(0, 1))
    A[0].set_ylabel("Share of correct predictions"); below(f, A[0], 4); save(f, n)
@fig("fig18_filter_sensitivity", "S1_causal7", "S1_raw_backward", "S2_causal7")
def f18(n):
    d = pd.read_csv(f"{ROOT}/filter_sensitivity_results.csv", encoding="utf-8-sig"); N = {"causal9": ("9 frames (main)", K, "-", "o"), "causal7": ("7 frames", G, "--", "s"), "causal13": ("13 frames", G, "-", "^"), "cutoff_aware": ("cutoff-aware", K, ":", "D"), "raw_backward": ("raw difference", L_, "-.", "v")}; f, A = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw=dict(wspace=.28))
    for k, (w, c, ls, m) in N.items(): x = d[d["filter"] == k]; A[0].plot(x.offset_s, 100 * x.full, c=c, ls=ls, marker=m, lw=1.3, ms=5, label=w); A[0].plot(x.offset_s, 100 * x.masked_I1, c=c, ls=ls, marker=m, lw=1, ms=3.5)
    A[0].set_ylabel("Top-1 accuracy (%)"); xo(A[0]); A[0].text(.62, 100 * d[(d["filter"] == "causal9") & (d.offset_s == .8)].full.iloc[0] + 6, "full input", fontsize=10); A[0].text(.62, 100 * d[(d["filter"] == "causal9") & (d.offset_s == .8)].masked_I1.iloc[0] + 4, "ball masked (I1)", fontsize=10); w = .16
    for i, (k, (t, c, _, _)) in enumerate(N.items()): x = d[(d["filter"] == k) & d.offset_s.isin([0., .4])].gap_full_minus_ball_free_points; A[1].bar(np.arange(2) + (i - 2) * w, x, w * .9, fc=str(.15 + .2 * i), ec=K, lw=.7)
    A[1].set_xticks([0, 1], ["0.0 s", "0.4 s"]); A[1].set_ylabel("Full minus ball-free (points)"); A[1].axhline(0, c=K, lw=.7); [A[1].bar(0, 0, fc=str(.15 + .2 * i), ec=K, lw=.7, label=v[0]) for i, v in enumerate(N.values())]; A[1].legend(fontsize=9, loc="upper left", bbox_to_anchor=(1, 1)); below(f, A[0], 5); save(f, n)
@fig("fig19_match_level_effects", *F5, "R6", "GB2")
def f19(n):
    E = [*F5, "R6", "GB2"]; f, A = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True, gridspec_kw=dict(wspace=.06)); V_ = [[paired(frame("full"), frame(e), o) for e in E] for o in (0.0, 0.4)]; lo, hi = np.min(V_), np.max(V_)
    for ax, v, o in zip(A, V_, (0.0, 0.4)): heat(ax, v, [NAME[e] for e in E], MATCHES, lo=lo, hi=hi); ax.set_xticklabels(MATCHES, rotation=60, ha="right", fontsize=9.5); ax.set_title(f"Full input minus variant, {o} s (points)", fontsize=11)
    save(f, n)
@fig("fig20_computational_cost", *F5, "R6", "S1_causal7", "S2_causal7")
def f20(n):
    c = pd.read_csv(f"{ROOT}/computational_cost_summary.csv", encoding="utf-8-sig"); c["g"] = c.experiment.str.replace(r"^(S\d)_.*", r"\1", regex=True); p = c.groupby(["g", "kind"]).total_minutes.sum().unstack(fill_value=0); p = p.loc[[g for g in ("R1", "GB2", "GB1V", "R2", "R3", "R4", "R5", "R6", "R1R", "S1", "S2") if g in p.index]]; f, ax = plt.subplots(figsize=(6.6, 3.4)); left = np.zeros(len(p))
    for k, fc, t in (("pretrain", "0.8", "Pretraining"), ("main", "0.35", "Training"), ("boosting", "white", "Boosting")): ax.barh(range(len(p)), p[k], left=left, fc=fc, ec=K, lw=.7, label=t); left += p[k].to_numpy()
    [ax.text(v + .8, i, f"{v:.0f}", va="center", fontsize=10) for i, v in enumerate(left)]; ax.set_yticks(range(len(p)), p.index); ax.invert_yaxis(); ax.set_xlabel("Minutes"); ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.03, 1)); save(f, n)
if __name__ == "__main__":
    os.makedirs(FIGS, exist_ok=True); only = sys.argv[1:]
    for n, (g, need) in F.items():
        if (not only or any(n.startswith(o) for o in only)) and have(*need): g(n)
