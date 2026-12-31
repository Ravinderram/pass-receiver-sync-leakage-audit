# Preprocessing pipeline analysis

Order of operations in the submitted version:

1. Raw positions at 25 Hz, per half.
2. `step3_sync.py` finds the pass frame from **raw** positions.
3. `step4_clean.py` filters players and ball: Butterworth, order 3, 1 Hz, **forward and backward** (`scipy.signal.filtfilt`), over the whole half.
4. `common.velocity`: `v[t] = (x[t+1] - x[t-1]) * 25 / 2` on the filtered positions, for players and ball.
5. `step5_dataset.py` cuts 13 steps, offsets -37 ... -1 frames from the cutoff.
6. Distances to the nearest opponent and to the ball from same-frame positions.
7. Standardisation with the four fit matches.

**Where the future enters.** Step 3 happens before step 5. Each filtered value is a weighted sum of frames on both sides. For the last window frame, 40.3% of the absolute position weight and 48.8% of the velocity weight belong to frames after the cutoff. Moving one later raw frame by 1 m changes a feature by more than 0.0001 up to 65 frames (2.6 s) after the cutoff.

**What does not leak.**
- The central difference alone: the last window frame is cutoff-1, so it reads the cutoff frame and nothing later.
- Interpolation: none exists in the project or in floodlight's reader. Windows with missing values are dropped; none was dropped in this data set.
- Halves and matches: each half is filtered alone.
- Smoothing inside the window: a filter that uses later frames *inside* the window would be legitimate. The mode `cutoff_aware` does this.

**Read from later frames, without effect.** The line-up is read at the emitted frame and the attacking side from the whole half. Past-only rules gave the same answer in every window.

Details: `temporal_leakage_audit.csv`, `feature_dependency_analysis.csv`, `window_boundary_verification.csv`.
