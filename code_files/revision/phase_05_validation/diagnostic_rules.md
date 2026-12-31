# The temporal-shape diagnostic: exact rules

Everything is taken from the submitted code. The function was not changed.

| Item | Source |
|---|---|
| Rule | `probes.py`, `flatness_diagnostic`, line 172; constants in lines 166 to 169 |
| Probe accuracy at every step | `probes.py`, `temporal_curve` |
| Callers | `step17_leadsweep.py:98`, `step26_flatness_validation.py:163` and `:190`, `step28_masella_probe.py:110`, `check_leakage.py:80` |

**Input.** T = 13 steps, oldest first, 0.12 s apart. a(t) is the top-1 accuracy of the probe at step t and b(t) that of the nearest-team-mate rule on the same passes. Both are shares between 0 and 1, so 0.03 means 3 percentage points.

**Quantities.**

- excess e(t) = a(t) − b(t)
- k = max(1, min(3, ⌊T/4⌋)) = 3
- head H = mean of e at steps 1 to 3
- end E = e at step 13
- s = round(0.75 · (T − 1)) = 9 as an index from 0, which is step 10; pre-tail P = mean of e at steps 8, 9 and 10 (indices 7 to 9)
- total rise R = E − H; tail rise = E − P
- share of the final quarter L = (E − P) / R, calculated only when R > 0.03

**Order of the branches.**

```
if R > 0.03:
    if L >= 0.70:  "localised_rise"
    else:          "gradual_rise"          (unresolved)
elif R < -0.03:    "falling"
elif mean(e) > 0.04: "flat_above_yardstick"
else:              "flat_at_yardstick"
```

A runnable copy is `pseudo_rule` in `scripts/diagnostic.py`. It gave the same label as the original in every case we ran.

**Equality and denominators.** R = 0.03 exactly is not a rise; R = −0.03 exactly is not a fall; mean excess = 0.04 exactly is not "above"; L = 0.70 exactly is localised. L is never calculated for R ≤ 0.03, so the denominator is always positive. L can be below 0 or above 1 when the curve is not monotone. Numbers such as 0.33 − 0.30 are slightly above 0.03 in floating-point arithmetic and then count as a rise.

**Older rule (kept apart).** "leak" if a(13) − a(1) > 0.10 or e(13) > 0.12, otherwise "ok".

**What the labels cannot show.** The rule describes the shape of a curve inside one window. A player who turns slowly towards the target and a leak that grows slowly give the same shape. A step inside the window is not the same as an offset of the window end: step 13 lies at the window end, whatever offset was chosen. The labels do not prove leakage and do not measure the time of the kick.
