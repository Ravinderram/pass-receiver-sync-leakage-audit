"""Tests A, B and C on every pass of one match at all five offsets.

    python run_03_leakage_tests.py J03WMX [max_passes]

A  anchor held fixed, raw frames AFTER the prediction cutoff altered
B  raw frames after the cutoff removed
C  raw frames after the cutoff altered and the ORIGINAL synchroniser re-run
Everything is recomputed from raw coordinates in memory; no cached feature is read.
"""
import time
from preprocessing import *
from audit_core import _per_segment

mid = sys.argv[1]
cap = int(sys.argv[2]) if len(sys.argv) > 2 else None
t0 = time.time()
raw = load_raw(mid); raw.pop("_match")
P_ = load_passes(mid)
if cap:
    P_ = P_.iloc[:cap]
rng = np.random.default_rng(20261229 + list(C.MATCHES).index(mid))
shift = {}
for h in HALVES:
    s = load_passes(mid); s = s[s.half == h]
    shift[h] = S3.constant_offset(raw[h]["Ball"][:, 0], s.naive_frame.values, s.ev_x.values, s.ev_y.values)[0]
B3 = sps.butter(3, 3.0, fs=FPS)
det, win, syn, prob = [], [], [], []
store = {(m, l): dict(X=[], y=[], pass_row=[], mates=[]) for l in LEADS for m in ("original_truncated", "causal", "cutoff_aware")}


def seg_end(a, k):
    """last index of the NaN-free run containing k (the filter runs over that run)"""
    bad = np.where(np.isnan(a[k:]))[0]
    return k + (bad[0] - 1 if len(bad) else len(a) - k - 1)


def rec(row, lead, mode, test, A, B):
    d = compare(A, B); d.update(match=mid, pass_row=row, lead_s=lead, mode=mode, test=test)
    det.append(d)


def mirror_after(a, k):
    """point reflection of the future path about its position at frame k: the object
    leaves in exactly the opposite direction at the same speed"""
    b = a.copy(); b[k + 1:] = 2 * a[k:k + 1] - a[k + 1:]
    return b


for row, r in P_.iterrows():
    ps = PassSlice(raw, r)
    H = raw[ps.half]
    R = ps.raw
    base = {"original": smooth(R, "original"), "causal": smooth(R, "causal")}
    ref_p = _per_segment(R["Ball"], lambda x: sps.filtfilt(B3[0], B3[1], x, axis=0), MIN_SEG)
    ref_v = velocity_original(ref_p)
    noise = {k: rng.normal(0, 0.5, R[k].shape) for k in R}
    start = int(np.clip(r.naive_frame + shift[ps.half], 0, ps.T - 1)) - ps.lo
    for lead in LEADS:
        L = lead_frames(lead); cut = ps.fl - L
        X0, y0, m0, st = sample(ps, lead, "original", clean=base["original"])
        w = dict(match=mid, pass_row=row, half=ps.half, lead_s=lead, synchronised_frame=ps.f,
                 intended_cutoff=ps.f - L, original_first_frame=ps.f - L - BACK, original_last_frame=ps.f - L - 1,
                 corrected_first_frame=ps.f - L - 36, corrected_last_frame=ps.f - L,
                 status_original=st, n_frames_half=ps.T)
        if cut >= 0:
            mine, theirs = R[ps.mine][:, :, 0], R[ps.theirs][:, :, 0]
            on = [(ps.mine, j) for j in np.where(~np.isnan(mine[ps.fl]))[0]] + [(ps.theirs, j) for j in np.where(~np.isnan(theirs[ps.fl]))[0]]
            w["lineup_same_at_cutoff_and_anchor"] = bool((np.isnan(mine[ps.fl]) == np.isnan(mine[cut])).all() and (np.isnan(theirs[ps.fl]) == np.isnan(theirs[cut])).all())
            w["side_past_only"] = ps.sign_at(cut)[ps.mine]; w["side_whole_half"] = ps.sign[ps.mine]
            full = [(H[k][:, j, 0]) for k, j in on] + [H["Ball"][:, 0, 0]]
            w["latest_raw_frame_formal"] = int(max(seg_end(a, max(ps.f - L - 1, 0)) for a in full)) if row % 25 == 0 else ps.T - 1
        for md in ("causal", "cutoff_aware"):
            w[f"status_{md}"] = "early" if cut < 0 else None
        win.append(w)
        if cut < 1:
            continue
        # ---- corrected modes, unperturbed
        Xm = {"original": (X0, y0, m0, st)}
        for md in ("causal", "cutoff_aware"):
            Xm[md] = sample(ps, lead, md, clean=base.get(md))
            w[f"status_{md}"] = Xm[md][3]
        # ---- Test B, truncation
        cutraw = {k: R[k][:cut + 1] for k in R}
        tr = smooth(cutraw, "original")
        ext = ps.fl - cut                      # repeat the last row so the line-up can be read at the anchor
        tr = {k: tuple(np.concatenate([z, np.repeat(z[-1:], ext, 0)]) for z in tr[k]) for k in tr}
        if X0 is not None:
            Xt = sample(ps, lead, "original", clean=tr)
            if Xt[0] is not None and len(Xt[2]) == len(m0) and (Xt[2] == m0).all():
                rec(row, lead, "original", "B truncation at cutoff", X0, Xt[0])
                s = store[("original_truncated", lead)]
                s["X"].append(Xt[0]); s["y"].append(y0); s["pass_row"].append(row); s["mates"].append(np.r_[m0, [-1] * (10 - len(m0))])
        ps_t = ps
        for md in ("causal", "cutoff_aware"):
            Xc, yc, mc, sc = Xm[md]
            if Xc is None:
                continue
            Xt = sample(ps, lead, md, raw=cutraw)
            rec(row, lead, md, "B truncation at cutoff", Xc, Xt[0])
            s = store[(md, lead)]
            s["X"].append(Xc); s["y"].append(yc); s["pass_row"].append(row); s["mates"].append(np.r_[mc, [-1] * (10 - len(mc))])
        # ---- Test A, perturbation with the anchor fixed
        def noisy(k0):
            return {k: np.concatenate([R[k][:k0 + 1], R[k][k0 + 1:] + noise[k][k0 + 1:]]) for k in R}
        frozen = R["Ball"].copy(); frozen[cut + 1:] = R["Ball"][cut]
        cases = {
            "A1 ball path reversed after cutoff": {"Ball": mirror_after(R["Ball"], cut)},
            "A2 player paths reversed after cutoff": {k: mirror_after(R[k], cut) for k in ("Home", "Away")},
            "A3 0.5 m noise on all objects after cutoff": noisy(cut),
            "A4 ball stopped at cutoff": {"Ball": frozen},
            "A5 ball path reversed after emitted anchor": {"Ball": mirror_after(R["Ball"], ps.fl)},
        }
        for name, ch in cases.items():
            for md in ("original", "causal"):
                if Xm[md][0] is None:
                    continue
                c2 = dict(base[md]); c2.update(smooth(ch, md, keys=tuple(ch)))
                Xp = sample(ps, lead, md, clean=c2)[0]
                rec(row, lead, md, name, Xm[md][0], Xp)
            if Xm["cutoff_aware"][0] is not None and name[:2] in ("A1", "A3"):
                Xp = sample(ps, lead, "cutoff_aware", raw={**R, **ch})[0]
                rec(row, lead, "cutoff_aware", name, Xm["cutoff_aware"][0], Xp)
        # ---- probes at the last step
        gt = ref_v[cut, 0]
        for md, (Xq, yq) in {"original": (X0, y0), "original_truncated": ((Xt_ := sample(ps, lead, "original", clean=tr))[0], y0),
                             "causal": Xm["causal"][:2], "cutoff_aware": Xm["cutoff_aware"][:2]}.items():
            if Xq is None:
                continue
            d = last_step_probes(Xq[None], np.array([yq])).iloc[0].to_dict()
            sg = ps.sign[ps.mine]
            d["ball_v_err_vs_3hz"] = float(np.linalg.norm(Xq[-1, BALL, 2:4] * sg - (gt if md in ("causal", "cutoff_aware") else ref_v[cut - 1, 0])))
            d.update(match=mid, pass_row=row, lead_s=lead, mode=md)
            prob.append(d)
        # ---- Test C, the synchroniser re-run on altered data
        for name, R2 in (("C1 ball path reversed after cutoff", {**R, "Ball": mirror_after(R["Ball"], cut)}),
                         ("C2 0.5 m noise on all objects after cutoff", noisy(cut)),
                         ("C3 ball path reversed after emitted anchor", {**R, "Ball": mirror_after(R["Ball"], ps.fl)})):
            if name[:2] == "C3" and lead > 0:
                continue                       # identical for every lead: anchor does not depend on it
            b = R2["Ball"][:, 0]; bv = common.velocity(R2["Ball"])[:, 0]
            f2 = S3.refine_one(b, bv, start, R2[ps.mine][:, int(r.passer_slot)], r.ev_x, r.ev_y)
            q = dict(match=mid, pass_row=row, lead_s=lead, test=name, original_anchor=ps.f, new_anchor=f2 + ps.lo,
                     anchor_change_frames=f2 - ps.fl, cutoff_change_frames=f2 - ps.fl,
                     latest_raw_frame_read=min(start + 62 + 10, ps.T - 1 - ps.lo) + ps.lo,
                     tensor_max_abs_window_shift_only=np.nan)
            if f2 != ps.fl and X0 is not None:
                # effect of moving the window alone: tensor rebuilt from UNALTERED data at the new anchor
                X2 = sample(ps, lead, "original", clean=base["original"], anchor=f2)[0]
                if X2 is not None:
                    q["tensor_max_abs_window_shift_only"] = float(np.abs(X2 - X0).max())
            elif X0 is not None:
                q["tensor_max_abs_window_shift_only"] = 0.0
            syn.append(q)

out = f"{DATA}/tests"; os.makedirs(out, exist_ok=True)
for n, x in (("detail", det), ("window", win), ("sync", syn), ("probes", prob)):
    pd.DataFrame(x).to_csv(f"{out}/{n}_{mid}.csv.gz" if not cap else f"{out}/try_{n}_{mid}.csv.gz", index=False)
if not cap:
    for (md, l), s in store.items():
        a = dict(X=np.stack(s["X"]), y=np.array(s["y"]), pass_row=np.array(s["pass_row"]), mate_slots=np.array(s["mates"], np.int16))
        if md == "original_truncated":         # a diagnostic, not a preprocessing mode: own folder
            p = os.path.join(CACHE, "diagnostic_original_truncated", f"lead{l:.1f}_{mid}.npz"); os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez(p, **a)
        else:
            save_cache(md, l, mid, **a)
d = pd.DataFrame(det)
print(mid, len(P_), "passes", round(time.time() - t0), "s")
print(d.assign(aff=d.max_abs > TOL).groupby(["mode", "test", "lead_s"]).agg(n=("aff", "size"), affected=("aff", "sum"), mx=("max_abs", "max"), med=("max_abs", "median")).round(6).to_string())
