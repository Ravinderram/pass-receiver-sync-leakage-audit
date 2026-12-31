"""Figures of Phase 5B, from saved tables only. Greyscale, 300 dpi PNG and PDF, in external_validation_figures."""
from p5core import *
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False, "axes.linewidth": .8}); K, G, L_ = "black", "0.45", "0.72"; D_ = f"{ROOT}/external_validation_figures"; os.makedirs(D_, exist_ok=True); rd = lambda n: pd.read_csv(f"{ROOT}/{n}", encoding="utf-8-sig"); OX = "Offset before the event frame (s)"
def save(f, n): [f.savefig(f"{D_}/{n}.{e}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.05) for e in ("png", "pdf")]; plt.close(f); print(n, flush=True)
def below(f, ax, ncol=3, y=-.01): h, l = ax.get_legend_handles_labels(); f.legend(h, l, loc="upper center", bbox_to_anchor=(.5, y), ncol=ncol, fontsize=10)


def f1():
    E = rd("results/elastic/errors_per_pass.csv"); f, A = plt.subplots(3, 1, figsize=(6.6, 5.6), sharex=True); b = np.arange(-16, 17)
    for ax, (k, n) in zip(A, (("own", "Own synchroniser"), ("databallpy", "DataBallPy"), ("provider", "Provider event time"))):
        v = E[f"error_{k}"].clip(-16, 16); h = np.array([(v == i).mean() for i in b]) * 100; ax.bar(b, h, .8, color=[L_ if abs(i) == 16 else K if i == 0 else G for i in b]); ax.set_title(n, fontsize=11, loc="left"); ax.set_ylabel("Passes (%)"); ax.set_ylim(0, 48); [ax.text(i, h[j] + 1, f"{h[j]:.0f}%", ha="center", fontsize=9) for i, j in ((-16, 0), (16, -1))]; ax.axvspan(-2.5, 2.5, color="0.93", zorder=0)
    A[2].set_xticks([-16, -10, -5, -2, 0, 2, 5, 10, 16], ["< −15", "−10", "−5", "−2", "0", "2", "5", "10", "> 15"]); A[2].set_xlabel("Emitted frame minus reference frame (frames of 40 ms); shaded: within 2 frames"); f.tight_layout(); save(f, "figure_1_timing_errors")
def f2():
    W = rd("elastic_timestamp_validation.csv"); W = W[W.match_id == "mean of matches"]; f, ax = plt.subplots(figsize=(5.6, 3.4))
    for n, s in (("Provider event time", dict(c=L_, marker="^")), ("DataBallPy", dict(c=G, marker="s")), ("Own synchroniser", dict(c=K, marker="o"))): q = W[W.source == n]; ax.plot(q.offset_s, 100 * q.window_ends_after_reference, lw=1.5, ms=6, label=n, **s)
    ax.set_xticks(OFFSETS); ax.set(xlabel=OX, ylabel="Windows that end after\nthe reference (%)", ylim=(0, 100)); ax.legend(fontsize=10); save(f, "figure_2_windows_after_reference")
def f3():
    A = rd("ball_profiles.csv"); A["g"] = np.where(A.data.str.startswith("Metrica"), "Metrica", "Bundesliga"); Q = A.groupby(["g", "anchor", "frame_from_event"])[["direction_raw", "direction_nine", "nearest", "median_speed_raw"]].mean(); f, B = plt.subplots(2, 2, figsize=(7.4, 5), sharex=True, sharey="row"); S = (("Bundesliga", "reference", "Bundesliga, ELASTIC reference"), ("Metrica", "provider", "Metrica, provider frame"))
    for j, (g, a, n) in enumerate(S):
        q = Q.loc[(g, a)].loc[-25:12]; x = q.index * 40; ax = B[0, j]; ax.plot(x, 100 * q.direction_raw, c=K, lw=1.5, label="Ball direction, no filter"); ax.plot(x, 100 * q.direction_nine, c=K, lw=1.3, ls="--", label="Ball direction, nine-frame filter"); ax.plot(x, 100 * q.nearest, c=G, lw=1.3, ls=":", label="Nearest team-mate"); ax.set_title(n, fontsize=11); B[1, j].plot(x, q.median_speed_raw, c=K, lw=1.5); [z.axvline(0, c=L_, lw=.8) for z in B[:, j]]; B[1, j].set_xlabel("Time from the event frame (ms)")
    B[0, 0].set(ylabel="Receiver found (%)", ylim=(0, 85)); B[1, 0].set(ylabel="Median ball speed (m/s)", ylim=(0, 18)); f.tight_layout(); below(f, B[0, 0]); save(f, "figure_3_ball_around_the_event")
def f4():
    C = rd("ball_reconstruction_check.csv"); f, A = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True); y = np.arange(len(C))
    for ax, c, t in zip(A, ("flight_straight_2mm", "between_straight_10mm"), ("During passes (limit 2 mm)", "Between passes (limit 10 mm)")): v = 100 * C[c]; ax.barh(y, v, .62, color=[K if d.startswith("Metrica") else L_ for d in C.data]); [ax.text(a + 1.5, i, f"{a:.0f}", va="center", fontsize=10) for i, a in enumerate(v)]; ax.set_title(t, fontsize=11); ax.set_xlim(0, 108)
    A[0].set_yticks(y, C.data); A[0].invert_yaxis(); f.supxlabel("Frames in which the ball moves on exactly straight and evenly (%)", fontsize=11); f.tight_layout(); save(f, "figure_4_reconstructed_ball")
def f5():
    P = rd("external_per_match_results.csv"); P = P[P.reading != "averaged probabilities"]; f, A = plt.subplots(1, 3, figsize=(7.6, 3.2), sharey=True)
    for ax, (m, n) in zip(A, (("full", "Full network"), ("R1", "R1, no ball"), ("GB2", "GB2, boosting with ball"))):
        for d, a, s, l in (("Bundesliga", "own", dict(c=G, marker="o", ls="-"), "Bundesliga (7 matches)"), ("Metrica", "own", dict(c=K, marker="s", ls="-"), "Metrica, own synchroniser"), ("Metrica", "provider", dict(c=K, marker="^", ls="--", mfc="white"), "Metrica, provider frame")):
            q = P[(P.data == d) & (P.anchor == a) & (P.model == m)]; t = 100 * q.pivot_table(index="offset_s", columns="match", values="top1"); d == "Bundesliga" and ax.fill_between(t.index, t.min(axis=1), t.max(axis=1), color="0.9", lw=0, label="Bundesliga, lowest to highest match"); ax.plot(t.index, t.mean(axis=1), lw=1.5, ms=5, label=l, **s)
        t = 100 * P[(P.data == "Metrica") & (P.anchor == "own") & (P.model == "nearest_teammate")].groupby("offset_s").top1.mean(); ax.plot(t.index, t, c=L_, ls=":", lw=1.5, label="Metrica, nearest team-mate"); ax.set_title(n, fontsize=11); ax.set_xticks(OFFSETS, ["0", ".2", ".4", ".8", "1.2"])
    A[0].set(ylabel="Top-1 accuracy (%)", ylim=(0, 85)); A[1].set_xlabel(OX); f.tight_layout(); below(f, A[0], 2); save(f, "figure_5_external_accuracy")
def f6():
    P = rd("external_per_match_results.csv"); P = P[(P.reading != "averaged probabilities") & (P.data == "Metrica")]; f, A = plt.subplots(1, 3, figsize=(7.4, 3), sharey=True)
    for ax, g in zip(A, sorted(P.match.unique())):
        for m, s, l in (("full", dict(c=K, marker="o"), "Full network"), ("R1", dict(c=K, marker="s", ls="--", mfc="white"), "R1, no ball"), ("GB2", dict(c=G, marker="D"), "GB2"), ("ball_direction", dict(c=L_, marker="x", ls="-."), "Ball direction rule"), ("nearest_teammate", dict(c=L_, marker="+", ls=":"), "Nearest team-mate")): q = P[(P.match == g) & (P.anchor == "own") & (P.model == m)].sort_values("offset_s"); ax.plot(q.offset_s, 100 * q.top1, lw=1.4, ms=5, label=l, **s)
        ax.set_title(g, fontsize=11); ax.set_xticks(OFFSETS, ["0", ".2", ".4", ".8", "1.2"])
    A[0].set(ylabel="Top-1 accuracy (%)", ylim=(0, 85)); A[1].set_xlabel(OX); f.tight_layout(); below(f, A[0]); save(f, "figure_6_external_per_match")
def f7():
    T = rd("elastic_reference_models.csv"); T = T[T.match_id == "mean of matches"]; f, A = plt.subplots(1, 3, figsize=(7.6, 3.2), sharey=True)
    for ax, (m, n) in zip(A, (("full", "Full network"), ("R1", "R1, no ball"), ("ball_direction", "Ball direction rule"))):
        for a, s, l in (("reference", dict(c=K, marker="o"), "ELASTIC reference"), ("own", dict(c=G, marker="s", ls="--"), "Own synchroniser"), ("databallpy", dict(c=L_, marker="^", ls="-."), "DataBallPy")): q = T[(T.model == m) & (T.anchor == a)].sort_values("offset_s"); ax.plot(q.offset_s, 100 * q.top1, lw=1.5, ms=5, label=l, **s)
        ax.set_title(n, fontsize=11); ax.set_xticks(OFFSETS, ["0", ".2", ".4", ".8", "1.2"])
    A[0].set(ylabel="Top-1 accuracy (%)", ylim=(0, 85)); A[1].set_xlabel("Offset before the frame named in the legend (s)"); f.tight_layout(); below(f, A[0]); save(f, "figure_7_reference_windows")
if __name__ == "__main__": [globals()[n]() for n in (sys.argv[1:] or [f"f{i}" for i in range(1, 8)])]
