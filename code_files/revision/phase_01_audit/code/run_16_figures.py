"""All report figures, black and grey on white, drawn only from saved results."""
from preprocessing import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False, "hatch.linewidth": .6})
K, G, L = "black", "0.45", "0.75"
def save(f, n): f.savefig(f"{FIGS}/{n}.png", facecolor="white"); plt.close(f)
T = f"{DATA}/tests"; rd = lambda n: pd.concat([pd.read_csv(f"{T}/{n}_{m}.csv.gz", low_memory=False) for m in C.MATCHES], ignore_index=True)

# 1 pipelines
f, ax = plt.subplots(figsize=(7.2, 3.9)); ax.axis("off"); ax.set(xlim=(-.05, 10.1), ylim=(0, 6))
def row(y, title, boxes):
    ax.text(0, y + 1.62, title, weight="bold", fontsize=11)
    w = 1.86
    for i, (t, bad) in enumerate(boxes):
        x = i * 2.04; ax.add_patch(plt.Rectangle((x, y), w, 1.4, fc="0.88" if bad else "white", ec=K, lw=1.8 if bad else .9)); ax.text(x + w / 2, y + .7, t, ha="center", va="center", fontsize=8)
        if i: ax.annotate("", (x, y + .7), (x - .22, y + .7), arrowprops=dict(arrowstyle="->", lw=.9))
row(3.6, "Original pipeline", [("Raw positions\n25 Hz", 0), ("Butterworth 1 Hz\nforward + backward\nover the whole half", 1), ("Central difference\nvelocity", 1), ("Window ends at\ncutoff − 1 frame", 0), ("Tensor\n13 × 23 × 11", 1)])
row(.9, "Corrected pipeline (mode “causal”)", [("Raw positions\n25 Hz", 0), ("Quadratic fitted to\nthe last 9 frames:\nposition", 0), ("Slope of the\nsame fit:\nvelocity", 0), ("Window ends at\nthe cutoff frame", 0), ("Tensor\n13 × 23 × 11", 0)])
ax.text(0, .25, "Grey boxes with thick borders contain information from frames after the cutoff.", fontsize=9)
save(f, "fig1_pipelines")

# 2 timeline
f, ax = plt.subplots(figsize=(7.2, 2.7)); ax.set(xlim=(-54, 48), ylim=(-.6, 3.5)); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("Frames relative to the emitted synchronised frame (25 frames = 1 s), offset 0.4 s")
o, c = np.arange(-37, 0, 3) - 10, np.arange(-36, 1, 3) - 10
ax.plot(o, [2.2] * 13, "o", c=K, ms=5); ax.plot(c, [.7] * 13, "o", mfc="white", mec=K, ms=5)
ax.plot([-11, 48], [2.2, 2.2], c=G, lw=5, alpha=.5, solid_capstyle="butt"); ax.text(20, 2.42, "future frames mixed in by the filter", ha="center", fontsize=9)
ax.text(-54, 2.5, "Original window", fontsize=10); ax.text(-54, 1.0, "Corrected window", fontsize=10); ax.text(1.5, .6, "nothing after the cutoff is read", fontsize=9)
for x, t, s in ((-10, "intended cutoff", "--"), (0, "emitted frame", "-")): ax.axvline(x, c=K, lw=1, ls=s, ymax=.86); ax.text(x + (-.6 if x else .6), 3.15, t, ha="right" if x else "left", fontsize=9.5)
save(f, "fig2_timeline")

# 3 dependency
imp = pd.read_csv(f"{DATA}/filter_impulse_response.csv"); s = rd("sweep"); f, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax[0].plot(imp.future_offset_frames, imp.velocity_weight, c=K); ax[0].axvline(1, ls="--", c=K, lw=.9); ax[0].axvline(11, c=G, lw=.9); ax[0].axhline(0, c=L, lw=.7)
ax[0].text(0, 1.03, "(a) Weight of each raw frame in one velocity value", transform=ax[0].transAxes, fontsize=9.5); ax[0].set(xlabel="Raw frame relative to the last window frame", ylabel="Weight (1/s)")
ax[0].annotate("cutoff", (1, -.30), (-28, -.32), fontsize=9, arrowprops=dict(arrowstyle="-", lw=.6)); ax[0].annotate("emitted frame", (11, .14), (19, .17), fontsize=9, arrowprops=dict(arrowstyle="-", lw=.6))
q = s[(s.kind == "single frame") & (s.lead_s == .4)]
for m, st, lab in (("original", dict(c=K), "original"), ("causal", dict(c=G, ls="--"), "corrected")): g = q[(q["mode"] == m) & (q.k <= 60)].groupby("k").last_ball_velocity.median(); ax[1].plot(g.index, g.values, label=lab, **st)
ax[1].text(0, 1.03, "(b) Ball speed change when one later frame moves 1 m", transform=ax[1].transAxes, fontsize=9.5); ax[1].set(xlabel="Frames after the cutoff", ylabel="Change (m/s)"); ax[1].legend(fontsize=9)
f.tight_layout(w_pad=2.5); save(f, "fig3_future_dependency")

# 4 synthetic
c_ = pd.read_csv(f"{DATA}/synthetic_curves.csv"); f, ax = plt.subplots(figsize=(6.2, 2.9)); x = c_.frame_minus_kick / 25
ax.plot(x, c_["ORIGINAL: forward-backward Butterworth 1 Hz + central difference"], c=K, label="original filter"); ax.plot(x, c_["CORRECTED: trailing 9-frame quadratic"], c=K, ls="--", label="corrected filter"); ax.plot(x, np.where(x > 0, 15, 0), c=L, lw=3, zorder=0, label="true speed")
ax.axvline(0, c=G, lw=.8); ax.text(-.02, 24.3, "kick", ha="right", fontsize=9.5); ax.set(xlabel="Time relative to the kick (s)", ylabel="Ball speed (m/s)", xlim=(-1.2, 1), ylim=(-.5, 26)); ax.legend(fontsize=9.5, loc="center left"); save(f, "fig4_synthetic_kick")

# 5 real pass, chosen by rule: the J03WMX pass whose truncation effect at 0.4 s is the median one
det = rd("detail"); b = det[(det["mode"] == "original") & det.test.str.startswith("B")]
z = b[(b.match == "J03WMX") & (b.lead_s == 0.0)]; z = z.assign(d=(z.last_ball_velocity - b[b.lead_s == 0.0].last_ball_velocity.median()).abs()).sort_values("d").iloc[0]; pid = int(z.pass_row)
raw = load_raw("J03WMX"); r = load_passes("J03WMX").loc[pid]; ps = PassSlice(raw, r); co, cc = smooth(ps.raw, "original"), smooth(ps.raw, "causal")
i = np.arange(ps.fl - 40, ps.fl + 16); t = (i - ps.fl) / 25; f, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
rawp = ps.raw["Ball"][:, 0]; base = rawp[ps.fl - 40]
for a, fn, yl in ((ax[0], lambda p, v: np.linalg.norm(p[i, 0] - base, axis=1), "Ball displacement (m)"), (ax[1], lambda p, v: np.linalg.norm(v[i, 0], axis=1), "Ball speed (m/s)")):
    a.plot(t, fn(ps.raw["Ball"], velocity_backward(ps.raw["Ball"])), c=L, lw=2.5, label="raw"); a.plot(t, fn(*co["Ball"]), c=K, label="original"); a.plot(t, fn(*cc["Ball"]), c=K, ls="--", label="corrected"); a.axvline(0, c=G, lw=.8); a.set(xlabel="Time from the emitted frame (s)", ylabel=yl)
ax[0].legend(fontsize=9); f.tight_layout(); save(f, "fig5_real_pass"); print("figure 5 pass row", pid, "sync frame", ps.f, r.half)

# 6 features
grp = [("ball_position", "Ball position (m)"), ("player_position", "Player position (m)"), ("nearest_opponent_distance", "Nearest opponent (m)"), ("distance_to_ball", "Distance to ball (m)"), ("ball_velocity", "Ball velocity (m/s)"), ("player_velocity", "Player velocity (m/s)"), ("role_and_presence_flags", "Role and presence flags")]
rows = []
for m in ("original", "causal", "cutoff_aware"):
    q = det[(det["mode"] == m) & det.test.str.startswith("B") & (det.lead_s == .4)]
    for g, lab in grp: rows.append(dict(mode=m, feature=lab, passes=len(q), percent_affected=100 * (q[f"max_{g}"] > TOL).mean(), median_change_last_step=q[f"last_{g}"].median(), p95_change_last_step=q[f"last_{g}"].quantile(.95), max_change_any_step=q[f"max_{g}"].max()))
fd = pd.DataFrame(rows); fd.to_csv(f"{DATA}/feature_leakage.csv", index=False); print(fd.round(4).to_string())
f, ax = plt.subplots(figsize=(6.6, 3.1)); y = np.arange(len(grp))[::-1]; a_, b_ = fd[fd["mode"] == "original"], fd[fd["mode"] == "causal"]
ax.barh(y + .19, a_.median_change_last_step, .34, color="0.3", label="original"); ax.barh(y - .19, b_.median_change_last_step, .34, color="white", edgecolor=K, label="corrected (all exactly 0)")
for yy, v in zip(y, a_.median_change_last_step): ax.text(v + .012, yy + .19, f"{v:.2f}", va="center", fontsize=9)
ax.set_yticks(y, [l for _, l in grp]); ax.set_xlabel("Median change at the last step when later frames are removed"); ax.legend(fontsize=9.5, loc="lower right"); save(f, "fig6_features")

# 7 per match
f, ax = plt.subplots(1, 2, figsize=(7.2, 2.7)); ms = list(C.MATCHES); x = np.arange(7); q = det[det.test.str.startswith("B") & (det.lead_s == .4)]
for k, (m, fc, lab) in enumerate((("original", "0.3", "original"), ("causal", "white", "corrected"))):
    g = q[q["mode"] == m].groupby("match"); ax[0].bar(x + (k - .5) * .38, [100 * (g.get_group(n).max_abs > TOL).mean() for n in ms], .34, color=fc, edgecolor=K, label=lab); ax[1].bar(x + (k - .5) * .38, [g.get_group(n).last_ball_velocity.median() for n in ms], .34, color=fc, edgecolor=K)
ax[0].set_ylabel("Affected passes (%)"); ax[1].set_ylabel("Median ball velocity\nchange (m/s)"); ax[0].legend(fontsize=9, loc="upper center", bbox_to_anchor=(.5, 1.2), ncol=2)
for a in ax: a.set_xticks(x, ms, rotation=45, ha="right", fontsize=9)
f.tight_layout(); save(f, "fig7_matches")

# 8 probe
p = pd.read_csv(f"{DATA}/agg_probes.csv"); f, ax = plt.subplots(figsize=(6.2, 3))
for m, c0, st, mk, lab in (("original", "ball_dir", "-", "o", "ball direction, original"), ("causal", "ball_dir", "--", "s", "ball direction, corrected"), ("causal", "nearest", ":", "^", "nearest team-mate")):
    g = p[p["mode"] == m]; ax.plot(g.lead_s, 100 * g[c0], ls=st, marker=mk, c=G if c0 == "nearest" else K, mfc="white" if m == "causal" else K, label=lab, ms=5)
ax.set(xlabel="Window end before the emitted frame (s)", ylabel="Receiver found (%)", ylim=(15, 65)); ax.legend(fontsize=9.5); save(f, "fig8_probe")
# 9 checkpoints
g = pd.read_csv(f"{DATA}/inference_pooled.csv"); f, ax = plt.subplots(figsize=(6.2, 2.9)); x = np.arange(5)
for k, (m, fc, h, lab) in enumerate((("original", "0.3", "", "original inputs"), ("original_truncated", "0.75", "", "same filter, later frames removed"), ("causal", "white", "////", "corrected inputs"))):
    q = g[g.inputs == m]; ax.bar(x + (k - 1) * .27, 100 * q.top1_mean, .25, yerr=100 * q.top1_sd, color=fc, edgecolor=K, hatch=h, label=lab, error_kw=dict(lw=.8, capsize=2))
ax.set_xticks(x, [f"{l:.1f}" for l in LEADS]); ax.set(xlabel="Training and test offset (s)", ylabel="Top-1 accuracy (%)", ylim=(0, 105)); ax.legend(fontsize=9, ncol=1, loc="upper right"); save(f, "fig9_checkpoints")
