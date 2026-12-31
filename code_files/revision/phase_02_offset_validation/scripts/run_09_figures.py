"""All figures, from saved results only. Greyscale, 300 dpi PNG and vector PDF."""
from p2core import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False, "axes.linewidth": .8})
K_, G, L = "black", "0.45", "0.75"
def save(f, n):
    for e in ("png", "pdf"): f.savefig(f"{FIGS}/{n}.{e}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.05)
    plt.close(f)
rd = lambda n: pd.read_csv(f"{ROOT}/{n}", encoding="utf-8-sig"); R, E, M = rd("offset_probe_results.csv"), rd("offset_excess_accuracy.csv"), rd("match_level_offset_results.csv"); S = rd("independent_offset_selection.csv"); st = rd("offset_selection_stability.csv")
fine, prim, back = (lambda d: d[d.population.str.startswith("exploratory")]), (lambda d: d[d.population.str.startswith("primary")]), (lambda d: d[d.population.str.startswith("background")]); XL = "Offset before the emitted frame (s)"
# 1 nested structure
f, ax = plt.subplots(figsize=(7.2, 4.3)); ax.axis("off"); ax.set(xlim=(-1.9, 7.1), ylim=(-7.9, 2.0))
fill = {"dev": "white", "val": "0.75", "test": "0.15"}
def row(y, lab, kinds):
    ax.text(-.12, y + .4, lab, ha="right", va="center", fontsize=9.5)
    for j, k in enumerate(kinds): ax.add_patch(Rectangle((j, y), .94, .8, fc=fill[k], ec=K_, lw=.8))
for j, m in enumerate(MATCHES): ax.text(j + .47, 1.0, m, ha="center", fontsize=9)
row(0, "Outer fold 1", ["test"] + ["dev"] * 6)
for i in range(6): row(-1.55 - .95 * i, f"Inner split 1.{i + 1}", ["test"] + ["val" if j == i else "dev" for j in range(6)])
for x, k, t in ((0, "dev", "used to select the offset"), (2.75, "val", "inner validation"), (4.75, "test", "outer test, never used in this fold")): ax.add_patch(Rectangle((x - .9, -7.75), .3, .45, fc=fill[k], ec=K_, lw=.8)); ax.text(x - .5, -7.53, t, va="center", fontsize=9.5)
ax.text(3.5, 1.7, "Repeated for each of the 7 outer test matches: 7 outer folds, 42 inner splits", ha="center", fontsize=10); save(f, "fig01_nested_validation")
# 2 ball direction
def line(ax, d, c, ls, mk, lab, band=None): d = d.sort_values("offset_s"); ax.plot(d.offset_s, 100 * d.macro_accuracy, c=c, ls=ls, marker=mk, ms=4, mfc="white" if mk in "s^D" else c, lw=1.4, label=lab); band and ax.fill_between(d.offset_s, 100 * d.ci_low, 100 * d.ci_high, color=c, alpha=.13, lw=0)
f, ax = plt.subplots(figsize=(6.4, 3.4)); q = fine(R); line(ax, q[q.probe == "ball_direction"], K_, "-", "", "every 0.04 s (exploratory)", True); z = prim(R); z = z[z.probe == "ball_direction"]; ax.plot(z.offset_s, 100 * z.macro_accuracy, "o", c=K_, ms=6, label="five primary offsets"); ax.set(xlabel=XL, ylabel="Receiver found (%)", ylim=(20, 46)); ax.legend(); save(f, "fig02_ball_direction")
# 3 probes
f, ax = plt.subplots(figsize=(6.4, 3.8))
for p, c, ls, mk, lab in (("ball_direction", K_, "-", "o", "ball direction"), ("passer_direction", K_, "--", "s", "passer direction"), ("nearest_teammate", G, "-", "^", "nearest team-mate"), ("random", G, ":", "", "random"), ("most_advanced", G, "-.", "D", "most advanced")): line(ax, prim(R)[prim(R).probe == p], c, ls, mk, lab)
ax.set(xlabel=XL, ylabel="Receiver found (%)", ylim=(0, 45)); ax.legend(ncol=2, fontsize=9.5, loc="center", bbox_to_anchor=(.55, .37)); save(f, "fig03_probes")
# 4 excess
f, ax = plt.subplots(figsize=(6.8, 3.5)); q = fine(E).sort_values("offset_s"); ax.fill_between(q.offset_s, 100 * q.boot_low, 100 * q.boot_high, color="0.85", lw=0, label="95% interval over matches"); ax.plot(q.offset_s, 100 * q.mean_excess, c=K_, lw=1.4, label="mean excess, every 0.04 s"); z = prim(E); ax.plot(z.offset_s, 100 * z.mean_excess, "o", c=K_, ms=6, label="primary offsets"); z = back(E); z = z[z.offset_s > 1.3]; ax.errorbar(z.offset_s, 100 * z.mean_excess, yerr=[100 * (z.mean_excess - z.boot_low), 100 * (z.boot_high - z.mean_excess)], fmt="s", mfc="white", mec=K_, ecolor=G, ms=6, capsize=3, label="background offsets"); ax.axhline(0, c=G, lw=.9, ls="--"); ax.set(xlabel=XL, ylabel="Ball direction − nearest\n(percentage points)"); ax.legend(fontsize=9.5); save(f, "fig04_excess")
# 5 matches
f, axs = plt.subplots(2, 4, figsize=(7.4, 3.9), sharex=True, sharey=True); q = fine(E).sort_values("offset_s")
for a, m in zip(axs.flat, MATCHES): a.plot(q.offset_s, 100 * q[f"excess_{m}"], c=K_, lw=1.2); a.axhline(0, c=G, lw=.8, ls="--"); a.set_title(m, fontsize=10.5); a.set_xticks([0, .4, .8, 1.2])
axs[1, 3].plot(q.offset_s, 100 * q.mean_excess, c=K_, lw=2); axs[1, 3].axhline(0, c=G, lw=.8, ls="--"); axs[1, 3].set_title("Mean of the matches", fontsize=10.5, weight="bold"); f.supxlabel(XL, fontsize=11); f.supylabel("Excess (percentage points)", fontsize=11); f.tight_layout(); save(f, "fig05_matches")
# 6 heat map
f, ax = plt.subplots(figsize=(7.2, 3.1)); H = 100 * np.array([[q[f"excess_{m}"][q.offset_frames == l].iloc[0] for l in FINE] for m in MATCHES]); im = ax.imshow(H, cmap="Greys", aspect="auto", vmin=0, vmax=18); ax.set_yticks(range(7), MATCHES); ax.set_xticks(range(0, 31, 5), [f"{l / 25:.1f}" for l in range(0, 31, 5)]); ax.set_xlabel(XL)
for i, j in zip(*np.where(H <= 0)): ax.text(j, i, "−", ha="center", va="center", fontsize=9)
f.colorbar(im, ax=ax, label="Excess (points)", extend="both", pad=.02); ax.text(0, 1.03, "“−” marks an excess of zero or below", transform=ax.transAxes, fontsize=9.5); save(f, "fig06_heatmap")
# 7 selections
f, ax = plt.subplots(figsize=(7.2, 2.9)); ax.set(xlim=(0, 7), ylim=(0, 5)); ax.invert_yaxis(); TL = [0, 1, 2, 3, 5]
for i, t in enumerate(TL):
    for j, m in enumerate(MATCHES): v = S[(S.tolerance_pp.round(6) == t) & (S.held_out == m)].selected_offset.iloc[0]; n = v == NONE; ax.add_patch(Rectangle((j, i), 1, 1, fc="white" if n else "0.85", ec=K_, lw=.8)); ax.text(j + .5, i + .5, "none" if n else f"{float(v):.1f} s", ha="center", va="center", fontsize=10, color=G if n else K_)
ax.set_xticks(np.arange(7) + .5, MATCHES); ax.set_yticks(np.arange(5) + .5, ["primary rule (0)"] + [f"tolerance {t} point" + "s" * (t > 1) for t in TL[1:]]); ax.tick_params(length=0); ax.set_xlabel("Held-out match"); [s.set_visible(False) for s in ax.spines.values()]; save(f, "fig07_outer_selection")
# 8 stability
f, ax = plt.subplots(figsize=(6.6, 2.9)); hat = {"0.20": ("0.35", ""), "0.80": ("0.65", ""), "1.20": ("0.85", ""), NONE: ("white", "")}
for i, t in enumerate(TL):
    x = 0
    for k, (c, h) in hat.items():
        n = st[(st.level == "inner") & (st.tolerance_pp.round(6) == t) & (st.selected_offset.astype(str).map(lambda v: v if v == NONE else f"{float(v):.2f}") == k)].folds.sum()
        if n: ax.barh(i, n, left=x, color=c, ec=K_, lw=.8, height=.62); ax.text(x + n / 2, i, str(n), ha="center", va="center", fontsize=9.5, color="white" if c == "0.35" else K_); x += n
ax.set_yticks(range(5), ["primary rule (0)"] + [f"tolerance {t} point" + "s" * (t > 1) for t in TL[1:]]); ax.invert_yaxis(); ax.set(xlabel="Inner splits (of 42)", xlim=(0, 42)); ax.legend([Rectangle((0, 0), 1, 1, fc=c, ec=K_, lw=.8) for c, _ in hat.values()], ["0.2 s", "0.8 s", "1.2 s", "no offset"], ncol=4, loc="lower center", bbox_to_anchor=(.45, 1.0), fontsize=9.5); save(f, "fig08_inner_stability")
# 9 filters
W = rd("preprocessing_sensitivity.csv"); f, ax = plt.subplots(figsize=(6.6, 3.6))
for i, (m, c, ls, mk, lab) in enumerate((("causal7", G, "-", "^", "quadratic, 7 frames"), ("causal9", K_, "-", "o", "quadratic, 9 frames (primary)"), ("causal13", G, "--", "s", "quadratic, 13 frames"), ("cutoff_aware", G, ":", "D", "cutoff-aware 1 Hz filter"), ("raw_backward", K_, "--", "v", "raw backward difference"))): z = W[W.method == m]; x = z.offset_s + (i - 2) * .012; ax.plot(x, 100 * z.excess_macro, c=c, ls=ls, marker=mk, ms=5, mfc=c if mk == "o" else "white", lw=1.2, label=lab)
ax.axhline(0, c=G, lw=.8, ls="--"); ax.set(xlabel=XL, ylabel="Excess (percentage points)", ylim=(-1, 16)); ax.legend(fontsize=9.5); save(f, "fig09_filters")
# 10 synchronisers
c = pd.read_csv(f"{RES}/sync_curves.csv"); f, ax = plt.subplots(1, 2, figsize=(7.4, 3.3))
for n, col, ls, lab in (("databallpy", K_, "-", "DataBallPy"), ("own", G, "--", "own synchroniser")):
    z = c[c.synchroniser == n].groupby("lead")[["excess", "ball_speed"]].mean(); ax[0].plot(z.index / 25, 100 * z.excess, c=col, ls=ls, marker="o", ms=3, lw=1.3, label=lab); ax[1].plot(z.index / 25, z.ball_speed, c=col, ls=ls, marker="o", ms=3, lw=1.3, label=lab)
ax[0].axhline(0, c=L, lw=.8); ax[0].set(xlabel="Offset before each emitted frame (s)", ylabel="Excess (percentage points)"); ax[1].set(xlabel="Offset before each emitted frame (s)", ylabel="Median ball speed (m/s)", ylim=(0, 8)); ax[0].legend(fontsize=9.5); f.tight_layout(); save(f, "fig10_synchronisers")
# 11 published against selected
f, ax = plt.subplots(figsize=(7.0, 3.3)); z = lambda t: S[S.tolerance_pp.round(6) == t].set_index("held_out").loc[MATCHES]; x = np.arange(7)
ax.plot(x - .15, 100 * z(0).heldout_at_0p4_excess, "o", c=K_, ms=7, label="published 0.4 s"); ax.plot(x, 100 * z(3).heldout_at_selected_excess, "s", mfc="white", mec=K_, ms=7, label="selected with 3-point tolerance"); ax.plot(x + .15, 100 * z(5).heldout_at_selected_excess, "^", c=G, ms=7, label="selected with 5-point tolerance")
ax.axhline(0, c=G, lw=.9, ls="--"); ax.set_xticks(x, MATCHES); ax.set(ylabel="Held-out excess (points)", xlabel="Held-out match", ylim=(-5, 16)); ax.legend(fontsize=9.5, loc="upper left"); ax.text(.99, .97, "Primary rule: no offset in any fold,\nso there is nothing to plot for it", transform=ax.transAxes, ha="right", va="top", fontsize=9.5); save(f, "fig11_published_vs_selected")
# 12 intervals
f, ax = plt.subplots(figsize=(6.8, 3.4)); z = prim(E).sort_values("offset_s")
for i, r in enumerate(z.to_dict("records")): y = i; ax.plot([100 * r["boot_low"], 100 * r["boot_high"]], [y - .1] * 2, c=K_, lw=2.4, label="bootstrap over matches" if not i else None); ax.plot([100 * r["t_low"], 100 * r["t_high"]], [y + .1] * 2, c=G, lw=1.4, label="t interval, 6 degrees of freedom" if not i else None); ax.plot(100 * r["mean_excess"], y, "D", c=K_, ms=6, label="mean of seven matches" if not i else None); ax.plot([100 * r[f"excess_{m}"] for m in MATCHES], [y + .28] * 7, "o", mfc="white", mec=G, ms=4, label="single matches" if not i else None)
ax.axvline(0, c=G, lw=.9, ls="--"); ax.set_yticks(range(5), [f"{v:.1f} s" for v in z.offset_s]); ax.invert_yaxis(); ax.set(xlabel="Excess (percentage points)", ylabel="Offset", ylim=(5.75, -.5)); ax.legend(fontsize=9, ncol=2, loc="lower center"); save(f, "fig12_intervals")
# 13 sudden movement
f, ax = plt.subplots(1, 2, figsize=(7.4, 3.4)); T_, k0 = 300, 200; t = (np.arange(T_) - k0) / 25; x = np.where(t <= 0, 0, 15 * t)[:, None, None] * np.array([1.0, 0.0]); sty = {"causal7": (G, "-"), "causal9": (K_, "-"), "causal13": (G, "--"), "cutoff_aware": (G, ":"), "raw_backward": (L, "-")}; nm = {"causal7": "7 frames", "causal9": "9 frames (primary)", "causal13": "13 frames", "cutoff_aware": "cutoff-aware", "raw_backward": "raw difference"}
for m, (c_, ls) in sty.items():
    v = smooth(x, m)[1][:, 0, 0] if m != "cutoff_aware" else np.r_[np.zeros(100), [PP.velocity_original(PP.filter_original(x[:e + 1]))[-1, 0, 0] for e in range(100, T_)]]; ax[0].plot(t, v, c=c_, ls=ls, lw=2.6 if m == "raw_backward" else 1.3, label=nm[m], zorder=1 if m == "raw_backward" else 2)
ax[0].set(xlim=(-.4, 1.2), xlabel="Time from a simulated 15 m/s kick (s)", ylabel="Ball speed (m/s)", ylim=(0, 24)); ax[0].text(0, 1.03, "(a) Simulated kick", transform=ax[0].transAxes, fontsize=10.5); ax[0].legend(fontsize=8.5, loc="lower right")
sp = pd.concat([pd.read_csv(f"{RES}/speed_profile_{m}.csv.gz") for m in MATCHES]); sp = sp[sp.anchor == "dbp_frame"]
for m in ("raw_backward", "causal7", "causal9", "causal13"): g = sp[sp.method == m].groupby("k").speed.agg(lambda s: np.nanmedian(np.concatenate([np.array(v.split(";"), float) for v in s]))); ax[1].plot(g.index / 25, g, c=sty[m][0], ls=sty[m][1], lw=2.6 if m == "raw_backward" else 1.3, zorder=1 if m == "raw_backward" else 2)
ax[1].set(xlim=(-.6, 1.0), xlabel="Time from the DataBallPy frame (s)", ylabel="Median ball speed (m/s)", ylim=(0, 24)); ax[1].text(0, 1.03, "(b) Real passes, median", transform=ax[1].transAxes, fontsize=10.5); f.tight_layout(); save(f, "fig13_velocity")
