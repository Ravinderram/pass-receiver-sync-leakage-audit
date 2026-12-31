# Phase 5B plan for Metrica and ELASTIC

Written after the files were inspected for format and before any accuracy, probe or timing error was computed on them. The Phase 5 protocol (section B1 and B2) stays as it is; this plan makes it concrete for the two data sets that Ranjit Singh named on 30-Dec-2026.

## A. Metrica (three anonymous matches)
1. Source: github.com/metrica-sports/sample-data, commit e706dd506b360d69d9d123d5b8026e7294b13996.
2. Coordinates: x = (x01 - 0.5) * 105 m, y = (0.5 - y01) * 68 m. 25 frames per second. Past-only nine-frame quadratic filter, 13 steps, inputs built by the same code as for the Bundesliga.
3. Eligible: PASS events (Metrica files a failed pass as BALL LOST) with a passer and a receiver of the same team, in open play. Not open play: subtype GOAL KICK, and the first event of the same player directly after a SET PIECE event. All other rules are those of build_window. Every excluded pass is counted with its reason.
4. Two anchors, always reported apart. "Own synchroniser": the function of step3_sync.py, unchanged, started from the provider frame; this is the main reading because the models were trained on frames of this synchroniser. "Provider": the start frame in Metrica's event file. Neither is a measured contact time.
5. One group of passes per match: usable at all five offsets with both anchors.
6. Models: the 70 frozen networks of an offset for the full model and R1, the 70 frozen GB2 models (7 folds x 10 seeds), each with the standardisation of its own training data. No fitting of any kind on Metrica.
7. Aggregation: the score of each of the 70 models is computed in a match; their mean is the result of the match; the mean of the three matches is the result. Second reading: probabilities averaged over the 70 models.
8. Measures: top-1 (main), top-3, top-5, MRR, log loss, Brier score, ECE. Rules: nearest teammate, ball direction, passer direction, random.
9. Three matches: every match is shown, with no interval and no test (the smallest possible two-sided sign-flip p-value is 0.25).
10. Main questions: (a) top-1 at every offset compared with the Bundesliga; (b) full minus R1 at every offset; (c) fall from 0.0 s to 1.2 s.
11. Ball reconstruction: share of frames with exactly straight and even ball movement during passes and between them, distance between ball and event position, ball speed and ball direction around the provider frame, the same for the Bundesliga.

## B. ELASTIC (J03WMX, J03WN1, J03WPY)
1. Source: github.com/hyunsungkim-ds/elastic, commit 004b45a9ca850ee91a296f43df887c7d46502ec3. The reference is the median of three annotators who used an animation of the tracking data. It is an independent human reference based on tracking, not a contact time seen on video.
2. Matching: exact original event time (UTC) and match half, then the player. Row numbers are never used. Passes without a partner are counted by reason. If ELASTIC corrected the player, the pass is reported but left out of the main group.
3. Reference frame number: frame_id - 10000 in the first and - 100000 in the second half. This is checked without our synchroniser.
4. The reference is read only after all emitted frames were fixed in Phases 1 and 2. It is not used to change a synchroniser, an offset or a model.
5. Error = emitted frame minus reference frame. Positive: too late. Compared: own synchroniser, DataBallPy, provider time (match clock x 25). Main group: passes for which all three have a frame.
6. Measures: signed mean and median, mean and median absolute error, RMSE, in frames and ms; within 1, 2 and 5 frames; share early, exact and late; all per match and as the mean of matches.
7. For every offset: share of windows whose last frame lies after the reference, and more than two frames after it.
8. Main conclusions: ball-direction probe and frozen models with windows that end 0.0, 0.2, 0.4, 0.8 and 1.2 s before the reference frame, next to the same passes with windows before our emitted frame. Only the fold in which the match was held out is used (ten seeds).
9. Three matches: descriptive, no test.
