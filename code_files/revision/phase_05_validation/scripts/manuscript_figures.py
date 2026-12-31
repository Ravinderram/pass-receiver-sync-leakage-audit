"""Figures of the revised manuscript, drawn at their printed size from saved result tables. Nothing is computed that a table does not hold,
except the example pass (Fig. 3), which is read from the raw tracking with the past-only filter. Output: manuscript/figures."""
import os, sys
sys.dont_write_bytecode = True
P5 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); REV = os.path.dirname(P5); PROJECT = os.path.dirname(REV); os.chdir(PROJECT)
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
P2, P3, P4, OUT = f"{REV}/phase_02_offset_validation", f"{REV}/phase_03_model_training", f"{REV}/phase_04_ablation_analysis", f"{P5}/manuscript/figures"
rd = lambda f: pd.read_csv(f, encoding="utf-8-sig"); OFF = [0.0, .2, .4, .8, 1.2]; MATCHES = ["J03WPY", "J03WOH", "J03WQQ", "J03WOY", "J03WR9", "J03WMX", "J03WN1"]
B, R, G, INK, MUT, LIGHT = "#2a78d6", "#eb6834", "#1baf7a", "#1a1a1a", "#6b6b6b", "#c9c9c9"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 6.5, "axes.linewidth": .6,
                     "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "lines.linewidth": 1.3})
def save(f, n):
    for e in ("png", "pdf"): f.savefig(f"{OUT}/{n}.{e}", dpi=600, facecolor="white")
    plt.close(f); print(n)
def architecture():
    f = plt.figure(figsize=(6.99, 1.62)); ax = f.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 6.99), ylim=(0, 1.62)); ax.axis("off")
    box = [("Input tensor", "13 steps × 23 objects\n× 11 features", "1 passer, 10 teammates,\n11 opponents, 1 ball", B), ("Shared time encoder", "one GRU, hidden size 64,\nsame weights for all objects", "output: 23 × 64\n(last hidden state)", G),
           ("Context layer", "one self-attention block,\n4 heads, plus learned bias\nfrom (dx, dy, distance)", "residual sum and layer\nnormalisation; 23 × 64", R), ("Scoring head", "linear 64 → 64, ReLU,\nlinear 64 → 1,\nteammate places only", "10 scores; empty\nplaces masked", B), ("Output", "softmax over the\nten candidates", "P(receiver = k),\nk = 1, …, 10", MUT)]
    w, gap = 1.22, .2; x = (6.99 - 5 * w - 4 * gap) / 2
    for i, (t, a, b, c) in enumerate(box):
        ax.add_patch(FancyBboxPatch((x, .12), w, 1.38, boxstyle="round,pad=0,rounding_size=.05", fc="white", ec=c, lw=1.1)); ax.add_patch(FancyBboxPatch((x, 1.2), w, .3, boxstyle="round,pad=0,rounding_size=.05", fc=c, ec=c, lw=1.1, alpha=.18))
        ax.text(x + w / 2, 1.35, t, ha="center", va="center", weight="bold", size=7.5); ax.text(x + w / 2, .86, a, ha="center", va="center", size=6.8, linespacing=1.25); ax.text(x + w / 2, .36, b, ha="center", va="center", size=6.5, color=MUT, linespacing=1.25)
        if i < 4: ax.annotate("", (x + w + gap - .02, .81), (x + w + .02, .81), arrowprops=dict(arrowstyle="-|>", lw=1, color=INK, shrinkA=0, shrinkB=0, mutation_scale=8))
        x += w + gap
    save(f, "fig_architecture")
def frames():
    T = {k: pd.read_pickle(f"{P2}/results/{k}.pkl") for k in ("pred_dbp", "pred_methods")}
    def elig(t): g = t[(t.status == "ok") & t.lead.isin([0, 5, 10, 20, 30]) & (t.method == "causal9")].groupby("pass_id").size(); return set(g.index[g == 5])
    common = elig(T["pred_dbp"]) & elig(T["pred_methods"]); assert len(common) == 4210
    f, A = plt.subplots(1, 2, figsize=(3.35, 1.75)); names = ["Own,\n0.4 s\nearlier", "Own,\nemitted", "DBP,\n0.4 s\nearlier", "DBP,\nemitted"]
    for i, (k, l) in enumerate((("pred_methods", 10), ("pred_methods", 0), ("pred_dbp", 10), ("pred_dbp", 0))):
        q = T[k]; q = q[(q.method == "causal9") & (q.lead == l) & (q.status == "ok") & q.pass_id.isin(common)]; g = q.groupby("match_id"); c = B if i < 2 else R
        a, n, s = 100 * g.ball_direction_hit.mean(), 100 * g.nearest_teammate_hit.mean(), g.ball_speed.median(); A[0].bar(i, a.mean(), .62, color=c, alpha=.35 if l else .9); A[0].plot(np.linspace(i - .2, i + .2, 7), a, "o", ms=1.8, c=INK, mew=0); A[0].plot([i - .38, i + .38], [n.mean()] * 2, "--", c=INK, lw=1, label="nearest teammate" if i == 0 else None)
        A[1].bar(i, q.ball_speed.median(), .62, color=c, alpha=.35 if l else .9); A[1].plot(np.linspace(i - .2, i + .2, 7), s, "o", ms=1.8, c=INK, mew=0); print(names[i].replace("\n", " "), len(q), round(a.mean(), 1), round(n.mean(), 1), round(q.ball_speed.median(), 2))
    A[0].set(ylabel="Receiver found (%)", ylim=(0, 78)); A[1].set(ylabel="Median ball speed (m/s)"); A[0].set_title("(a) Ball-direction probe"); A[1].set_title("(b) Ball speed"); A[0].legend(loc="upper left", handlelength=1.6, borderpad=0)
    for ax in A: ax.set_xticks(range(4), names, size=5.6)
    f.tight_layout(pad=.3, w_pad=.8); save(f, "fig_frames")
def pitch(ax, lw=.6):
    for p in (Rectangle((-52.5, -34), 105, 68), Circle((0, 0), 9.15), *(Rectangle((x, -20.16), 16.5, 40.32) for x in (-52.5, 36)), *(Rectangle((x, -9.16), 5.5, 18.32) for x in (-52.5, 47))): p.set(fill=False, ec=MUT, lw=lw); ax.add_patch(p)
    ax.plot([0, 0], [-34, 34], c=MUT, lw=lw); ax.set(xlim=(-53.5, 53.5), ylim=(-35, 35)); ax.set_aspect("equal"); ax.axis("off")
def example():
    """The pass whose ball speed and ball distance at the three frames are closest to the medians of all common passes. The rule does not look at any probe."""
    sys.path.insert(0, f"{REV}/phase_01_audit/code"); import preprocessing as PP
    T = {k: pd.read_pickle(f"{P2}/results/{k}.pkl") for k in ("pred_dbp", "pred_methods")}; q = lambda k, l: (lambda t: t[(t.method == "causal9") & (t.lead == l) & (t.status == "ok")].set_index("pass_id")[["ball_speed", "ball_to_passer"]])(T[k])
    D = pd.concat([q("pred_methods", 10).add_suffix("_1"), q("pred_methods", 0).add_suffix("_2"), q("pred_dbp", 0).add_suffix("_3")], axis=1).dropna(); Z = ((D - D.median()) / D.std()).abs().sum(axis=1); pid = Z.idxmin()
    t = rd(f"{P2}/results/pass_table.csv").set_index("pass_id").loc[pid]; raw = PP.load_raw(t.match_id)[t.half]; me = t.team_slot; ot = "Away" if me == "Home" else "Home"; sg = raw["sign"][me]; P = {k: PP.pos_vel_causal_poly(raw[k], 9, 2) for k in ("Home", "Away", "Ball")}
    f, A = plt.subplots(1, 3, figsize=(6.64, 1.95)); own = int(t.sync_frame); fr = [("our emitted frame − 0.4 s", own - 10), ("our emitted frame", own), ("DataBallPy emitted frame", int(t.dbp_frame))]; out = []
    for ax, (n, k) in zip(A, fr):
        pitch(ax); a, o, b, v = P[me][0][k] * sg, P[ot][0][k] * sg, P["Ball"][0][k, 0] * sg, P["Ball"][1][k, 0] * sg; ax.scatter(*o.T, s=11, c=R, marker="s", lw=0, label="opponents", zorder=3); ax.scatter(*a.T, s=12, c=B, lw=0, label="passing team", zorder=3)
        pa, re = a[int(t.passer_slot)], a[int(t.recipient_slot)]; ax.scatter(*pa, s=38, fc="none", ec=INK, lw=.9, zorder=5, label="passer"); ax.scatter(*re, s=46, fc="none", ec=G, lw=1.4, zorder=5, label="true receiver"); sp, di = np.linalg.norm(v), np.linalg.norm(b - pa)
        ax.scatter(*b, s=9, c="#eda100", ec=INK, lw=.4, zorder=7, label="ball"); ax.annotate("", b + v / sp * 13, b, arrowprops=dict(arrowstyle="-|>", color=INK, lw=.9, shrinkA=0, shrinkB=0, mutation_scale=6), zorder=6); ax.set_title(f"({'abc'[len(out)]}) {n}\nball {sp:.1f} m/s, {di:.2f} m from the passer", size=6.8, weight="normal", pad=2)
        ang = np.degrees(np.arccos(np.clip(v @ (re - b) / sp / np.linalg.norm(re - b), -1, 1))); out.append(dict(pass_id=pid, frame=n, frame_number=k, ball_speed=sp, ball_to_passer=di, angle_between_ball_direction_and_receiver_deg=ang))
    h, l = A[0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=5, handletextpad=.2, columnspacing=1.4); f.subplots_adjust(.005, .1, .995, .86, wspace=.03); save(f, "fig_example"); d = pd.DataFrame(out); d.to_csv(f"{P5}/manuscript/supplement/example_pass.csv", index=False, encoding="utf-8-sig"); print(d.round(2).to_string())
def cross():
    M = rd(f"{P3}/cross_offset_top1_matrix.csv").set_index("train_offset_s").to_numpy() * 100; f, ax = plt.subplots(figsize=(3.08, 2.2)); im = ax.imshow(M, cmap="Blues", vmin=35, vmax=75)
    for i in range(5):
        for j in range(5): ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", size=7, weight="bold" if i == j else "normal", color="white" if M[i, j] > 57 else INK)
    ax.set_xticks(range(5), OFF); ax.set_yticks(range(5), OFF); ax.set(xlabel="Tested at offset (s before the emitted frame)", ylabel="Trained at offset (s)"); ax.spines[:].set_visible(False); ax.tick_params(length=0); c = f.colorbar(im, ax=ax, shrink=.9, pad=.03); c.set_label("Top-1 accuracy (%)"); c.outline.set_visible(False); f.tight_layout(pad=.3); save(f, "fig_cross")
def masking():
    I = rd(f"{P4}/inference_masking_results.csv").set_index(["experiment", "offset_s"]).top1 * 100; F = rd(f"{P4}/per_offset_results.csv").set_index(["method", "offset_s"]).top1 * 100; f, ax = plt.subplots(figsize=(3.35, 1.75)); w = .2
    S = [("normal input", lambda o: F["full", o], B, 1), ("mask: ball object", lambda o: I["I4", o], R, 1), ("mask: ball object and distance", lambda o: I["I5", o], R, .45), ("trained without ball input", lambda o: F["R1", o], G, 1)]
    for k, (n, v, c, al) in enumerate(S):
        for i, o in enumerate((0.0, .4)): ax.bar(i + (k - 1.5) * w, v(o), w - .02, color=c, alpha=al, label=n if i == 0 else None); ax.text(i + (k - 1.5) * w, v(o) + 1.2, f"{v(o):.1f}", ha="center", size=6.2)
    ax.set_xticks([0, 1], ["trained and tested at 0.0 s", "trained and tested at 0.4 s"]); ax.set(ylabel="Top-1 accuracy (%)", ylim=(0, 78)); f.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, handlelength=1, columnspacing=1.2, labelspacing=.25); f.tight_layout(pad=.3, rect=(0, .16, 1, 1)); save(f, "fig_masking")
def sweep():
    F = rd(f"{P4}/per_offset_results.csv").set_index("method"); K = rd(f"{P3}/ranking_metrics.csv").set_index("method"); f, A = plt.subplots(1, 2, figsize=(6.43, 2.1)); O = OFF
    for m, n, c, mk in (("full", "network", B, "o"), ("R1", "network without ball input", G, "s"), ("GB2", "boosting with ball features", R, "^")): d = F.loc[m]; A[0].fill_between(O, 100 * d.minimum_match, 100 * d.maximum_match, color=c, alpha=.10, lw=0); A[0].plot(O, 100 * d.top1, c=c, marker=mk, ms=3.5, label=n)
    for m, n, c, mk, ls in (("ball_direction", "ball direction", R, "^", "-"), ("passer_direction", "passer direction", B, "o", "-"), ("nearest_teammate", "nearest teammate", INK, None, "--")):
        d = K.loc[m]; A[1].plot(O, 100 * d.top1, c=c, marker=mk, ms=3.5, ls=ls, label=n, lw=1.3 if mk else 1)
        if mk: A[1].fill_between(O, 100 * d.top1_min_match, 100 * d.top1_max_match, color=c, alpha=.10, lw=0)
        else: A[0].plot(O, 100 * d.top1, c=c, ls=ls, lw=1, label=n)
    for ax, t in zip(A, ("(a) Learned models", "(b) Parameter-free probes")): ax.set_title(t); ax.set_xticks(O); ax.set_xlabel("Offset of the window end before the emitted frame (s)"); ax.grid(axis="y", c="0.92", lw=.5); ax.set_axisbelow(True)
    A[0].set(ylim=(18, 94), ylabel="Top-1 accuracy (%)"); A[1].set(ylim=(18, 46), ylabel="Receiver found (%)"); A[0].legend(ncol=2, loc="upper right", columnspacing=.9, labelspacing=.25, fontsize=6.2, handlelength=1.6, borderpad=0); A[1].legend(loc="upper right"); f.tight_layout(pad=.3, w_pad=1.5); save(f, "fig_sweep")
def topk():
    K = rd(f"{P3}/per_match_results.csv"); print(K.columns.tolist()); K = K[K.method == "model"] if "method" in K else K; f, ax = plt.subplots(figsize=(3.35, 1.7)); T = ["top1", "top2", "top3", "top5"]; w = .36
    for i, (o, c) in enumerate(((0.0, B), (.4, G))):
        d = K[K.offset_s == o].groupby("match_id")[T].mean() * 100; assert len(d) == 7
        for j, t in enumerate(T): x = j + (i - .5) * w; ax.bar(x, d[t].mean(), w - .03, color=c, alpha=.85, label=f"window ends at {o} s" if j == 0 else None); ax.plot(np.linspace(x - .1, x + .1, 7), d[t], "o", ms=1.7, c=INK, mew=0); ax.text(x, d[t].max() + 2.6, f"{d[t].mean():.1f}", ha="center", size=6.2)
    for j, k in enumerate((1, 2, 3, 5)): ax.plot([j - .4, j + .4], [10 * k] * 2, "--", c=INK, lw=.8, label="chance" if j == 0 else None)
    ax.set_xticks(range(4), ["top-1", "top-2", "top-3", "top-5"]); ax.set(ylabel="Accuracy (%)", ylim=(0, 108)); f.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, handlelength=1.2, columnspacing=1.2); f.tight_layout(pad=.3, rect=(0, .09, 1, 1)); save(f, "fig_topk")
NAMES = dict(everything="Everything (composite)", space="Space features", both="Both mirror (composite)", mirror="Train mirroring", tta="Test-time averaging", pretrain="Pretraining", pertype="Per-type normalisation", edge="Edge attention")
def ablation():
    S = rd(f"{P5}/ablation_table_statistics.csv"); S = S[(S.metric == "top1") & (S.offset_s.astype(str) == "mean of five") & S.family.eq("T10 mean")].set_index("setting"); f, ax = plt.subplots(figsize=(3.35, 1.85))
    for i, s in enumerate(NAMES): r = S.loc[s]; c = R if s in ("everything", "both") else B; ax.barh(i, r.mean_points, .58, color=c, alpha=.85); ax.plot([r.bootstrap_low, r.bootstrap_high], [i, i], c=INK, lw=1); ax.plot(r[MATCHES].astype(float), [i] * 7, "|", c=INK, ms=4, mew=.6); ax.text(max(r[MATCHES].astype(float).max(), r.bootstrap_high) + .25, i, f"{r.mean_points:+.1f}".replace("-", "−"), va="center", size=6.5)
    ax.axvline(0, c=INK, lw=.6); ax.set_yticks(range(8), NAMES.values()); ax.invert_yaxis(); ax.set(xlabel="Gain, mean of five offsets (points)", xlim=(-1, 14.6)); f.tight_layout(pad=.3); save(f, "fig_ablation")
def timing():
    g = rd(f"{P5}/elastic_ball_gain_by_timing.csv"); g = g[g.match_id == "mean of matches"]; E = rd(f"{P5}/synchronisation_error_analysis.csv"); f, A = plt.subplots(1, 2, figsize=(3.35, 1.75), sharey=False); a = g[g.window_ends == "all"]
    for k, n, c, m in (("databallpy", "DataBallPy frame", R, "^"), ("own", "our frame", B, "o")): d = a[a.anchor == k]; A[0].plot(d.offset_s, d.gain, c=c, marker=m, ms=3.3, label=n)
    d = a[a.anchor == "own"]; A[0].plot(d.offset_s, d.same_passes_reference_window_gain, c=INK, ls="--", marker="s", ms=2.8, label="human reference"); o = g[g.anchor == "own"]
    for k, n, c, m in (("after the reference", "ends after it", R, "^"), ("at or before the reference", "ends at or before it", B, "o")): d = o[o.window_ends == k]; A[1].plot(d.offset_s, d.gain, c=c, marker=m, ms=3.3, label=n)
    for ax, t, y in zip(A, ("(a) By event frame", "(b) Our frame, by window end\nrelative to the reference"), ((-1.2, 11), (-5, 62))): ax.set_title(t, size=6.8); ax.axhline(0, c=LIGHT, lw=.7, zorder=0); ax.set_xticks([0, .4, .8, 1.2]); ax.set_xlabel("Offset (s)"); ax.set_ylim(*y); ax.legend(loc="upper right", handlelength=1.5, labelspacing=.2, borderpad=0, fontsize=6)
    A[0].set_ylabel("Gain from ball input (points)"); f.tight_layout(pad=.3, w_pad=.7); save(f, "fig_timing")
def zones():
    Z = rd(f"{P5}/manuscript/supplement/zones.csv"); f, A = plt.subplots(2, 1, figsize=(3.35, 4.15))
    for ax, o, n in zip(A, (0.0, .4), "ab"):
        pitch(ax, .5); M = np.full((4, 6), np.nan); z = Z[Z.offset_s == o]
        for r in z.itertuples():
            if r.passes >= 25: M[r.row, r.column] = 100 * r.top1; ax.text((r.x_from + r.x_to) / 2, (r.y_from + r.y_to) / 2, f"{100 * r.top1:.0f}\nn = {r.passes}", ha="center", va="center", size=6.2, linespacing=1.1, color="white" if 100 * r.top1 > 65 else INK, zorder=5)
        im = ax.imshow(M, extent=(-52.5, 52.5, -34, 34), origin="lower", cmap="Blues", vmin=40, vmax=85, zorder=1, alpha=.9); ax.set_title(f"({n}) window ends {o} s before our emitted frame", size=7, pad=2)
    f.subplots_adjust(.01, .05, .83, .965, hspace=.1); c = f.colorbar(im, cax=f.add_axes([.855, .2, .025, .6])); c.set_label("Top-1 accuracy (%)"); c.outline.set_visible(False); f.text(.42, .015, "direction of attack  →", ha="center", size=6.5, color=MUT); save(f, "fig_zones")
if __name__ == "__main__":
    for n in sys.argv[1:] or ["architecture", "frames", "example", "cross", "masking", "sweep", "topk", "ablation", "timing", "zones"]: globals()[n]()
