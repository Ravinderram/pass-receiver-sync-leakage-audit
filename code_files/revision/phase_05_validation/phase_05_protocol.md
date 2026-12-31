# Phase 5 protocol

- title: Phase 5: remaining ablations, diagnostic, filter check and independent validation
- manuscript: Access-2026-57296
- written: 2026-12-30T23:09:59
- written before: any Phase 5 model was evaluated on a held-out match

## source files sha256

- phase 03 protocol: 09f7989565ce014197abe461d11d9e711879c11c43368d0a20f0a0734d79299f
- phase 04 protocol: c13deda41adc903715b629f6e0cc49188d9be6d26013489f0c93d5843fd753e1
- phase 03 manifest: d88190403764d2eb675cf6cff3862c68920d8aedb1a7f259b9b6e2832606970c
- phase 04 filter tensors: c96248a07c4ef6de2ce5e5a11e536ccbe03b89101fed4c6f88e18f73a5f6de0c
- eligible passes: 695aacd3ee9fc6018f12bca240e97ac3f2033b16e562080d15bb34fa16ec7e1a
- probes.py: e2cb5ed189c0fd9338ba61803b6a63375c6dd1b76fb9e3a0a4fc3ba1204b0e12
- step12 ablation.py: 9c0b22fa2091a812175f8df02683e1b788e3602ce8ba4dc25e537f8671788815
- step30 size curve.py: 90b9d2b00bcf9adce2c7cc54b4b203111f2a45b9306a004093846c4492a3f25a
- step26 flatness validation.py: a070cec262cdb553cf2fff90734ea18e2580589a98f70910bbb131df2927be37
- step7 baselines.py: f2d29e4072d7322f806a5b0922866fb62872db1cd6e3075d587719d4f4b8dbcb
- step8 model.py: 0435136ae4b2c8769e0ba1ca1190352741517db170f21651bfce8881f9cc73ab
- known before this protocol: ["Phase 3 and 4 results are known, so the results of 'everything' (Phase 3 full model), of GB2 with the nine-frame filter and of the network with every filter are not new.", "The submitted Tables 8, 10 and 11 are known.", "During the smoke test only validation accuracies of fold 1 at 0.4 s were seen."]

## data

- matches: ["J03WPY", "J03WOH", "J03WQQ", "J03WOY", "J03WR9", "J03WMX", "J03WN1"]
- passes: 4226
- frame rate hz: 25
- offsets s: [0.0, 0.2, 0.4, 0.8, 1.2]
- window: 13 steps, 0.12 s apart, 1.44 s, ending at the cutoff
- main filter: quadratic through the last nine frames
- folds: [{"fold": 1, "training_matches": ["J03WQQ", "J03WOY", "J03WR9", "J03WMX", "J03WN1"], "validation_match": "J03WOH", "test_match": "J03WPY"}, {"fold": 2, "training_matches": ["J03WPY", "J03WOY", "J03WR9", "J03WMX", "J03WN1"], "validation_match": "J03WQQ", "test_match": "J03WOH"}, {"fold": 3, "training_matches": ["J03WPY", "J03WOH", "J03WR9", "J03WMX", "J03WN1"], "validation_match": "J03WOY", "test_match": "J03WQQ"}, {"fold": 4, "training_matches": ["J03WPY", "J03WOH", "J03WQQ", "J03WMX", "J03WN1"], "validation_match": "J03WR9", "test_match": "J03WOY"}, {"fold": 5, "training_matches": ["J03WPY", "J03WOH", "J03WQQ", "J03WOY", "J03WN1"], "validation_match": "J03WMX", "test_match": "J03WR9"}, {"fold": 6, "training_matches": ["J03WPY", "J03WOH", "J03WQQ", "J03WOY", "J03WR9"], "validation_match": "J03WN1", "test_match": "J03WMX"}, {"fold": 7, "training_matches": ["J03WOH", "J03WQQ", "J03WOY", "J03WR9", "J03WMX"], "validation_match": "J03WPY", "test_match": "J03WN1"}]
- anchor: emitted frame of the project's own synchroniser; an offline estimate, not a measured kick time

## A1 ablation


### settings

- plain: {"mirror_train": false, "tta": false, "space": false, "edge": false, "pretrain": false, "pertype": false}
- mirror: {"mirror_train": true, "tta": false, "space": false, "edge": false, "pretrain": false, "pertype": false}
- tta: {"mirror_train": false, "tta": true, "space": false, "edge": false, "pretrain": false, "pertype": false}
- both: {"mirror_train": true, "tta": true, "space": false, "edge": false, "pretrain": false, "pertype": false}
- space: {"mirror_train": false, "tta": false, "space": true, "edge": false, "pretrain": false, "pertype": false}
- edge: {"mirror_train": false, "tta": false, "space": false, "edge": true, "pretrain": false, "pertype": false}
- pretrain: {"mirror_train": false, "tta": false, "space": false, "edge": false, "pretrain": true, "pertype": false}
- pertype: {"mirror_train": false, "tta": false, "space": false, "edge": false, "pretrain": false, "pertype": true}
- everything: {"mirror_train": true, "tta": true, "space": true, "edge": true, "pretrain": true, "pertype": true}

### training runs

- plain: ('plain', 'tta')
- mirror: ('mirror', 'both')
- space: ('space',)
- edge: ('edge',)
- pretrain: ('pretrain',)
- pertype: ('pertype',)
- selection rule: Test-time averaging is part of validation and testing of a setting only if the setting has it. It never changes a training step, so plain and tta share one training run with two selected epochs, and so do mirror and both.
- inference only: As a second reading, the plain and the mirror checkpoints are tested with averaging without a new selection (tta_frozen, both_frozen).
- everything: Taken from Phase 3 (350 models) after its checkpoints are verified; no new training.
- pretraining: Own encoders for the input of the setting. The submitted code gave the plain model an encoder that was trained with other inputs (space features and edge attention on); this row therefore differs from the submitted one.
- seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
- planned networks: 2100
- planned encoders: 350

## A1 training size

- settings: ["plain", "space", "mirror", "pretrain", "everything"]
- sizes in matches: [1, 2, 3, 4, 5]
- order: the first n matches in the order of training_matches of each fold, as frozen in Phase 3
- validation and test: fixed
- scaling and pretraining: only the n matches of the subset; 20,000 windows requested, at most 5,000 per match, so 5,000, 10,000, 15,000, 20,000 and 20,000 windows are requested
- size 5: the ablation runs and Phase 3
- seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
- planned networks: 7000
- planned encoders: 2800
- limit: Match identity changes with size. No scaling law is claimed.

## A2 diagnostic

- rule: probes.flatness_diagnostic, unchanged thresholds

### thresholds

- rise tolerance: 0.03
- margin: 0.04
- localisation: 0.7
- tail fraction: 0.25
- legacy rule: kept separate
- synthetic: four cases and the sensitivity sweep of step26, with the original sample size of 3,000 and 200 fixed random seeds each; the submitted script used hash() of a text as seed for the four cases, which changes in every Python process
- real: ball direction, passer direction and nearest team-mate at all 13 steps, five offsets, seven matches; labels for the equal-weight mean of the matches and for each match
- role: descriptive

## A3 filters

- model: GB2 of Phase 4
- filters: ["causal7", "causal13", "cutoff_aware", "raw_backward"]
- jobs: 140
- seed fits: 1400
- primary: network minus GB2 with the common seeds 0 to 2, also for the nine-frame reference
- ten seeds: GB2 alone is also reported with ten seeds, separately

## statistics

- unit: match; seeds are averaged inside a match, matches have equal weight
- interval: 95% paired bootstrap over matches, 10,000 samples
- test: exact two-sided sign-flip test over 128 patterns; smallest p = 0.0156
- correction: Holm inside each family
- primary metric: top1
- other metrics: ["top3", "mrr", "nll"]
- consistent: all seven matches have the same sign and the interval excludes 0; otherwise uncertain

### families

- T10 mirror: mirror minus plain; one test for each of the five offsets
- T10 tta: tta minus plain; one test for each of the five offsets
- T10 both: both minus plain; one test for each of the five offsets
- T10 space: space minus plain; one test for each of the five offsets
- T10 edge: edge minus plain; one test for each of the five offsets
- T10 pretrain: pretrain minus plain; one test for each of the five offsets
- T10 pertype: pertype minus plain; one test for each of the five offsets
- T10 everything: everything minus plain; one test for each of the five offsets
- T10 mean: the eight settings minus plain, mean of the five offsets; eight tests
- T11 space: space minus plain, mean of the five offsets; one test for each of the five sizes
- T11 mirror: mirror minus plain, mean of the five offsets; one test for each of the five sizes
- T11 pretrain: pretrain minus plain, mean of the five offsets; one test for each of the five sizes
- T11 everything: everything minus plain, mean of the five offsets; one test for each of the five sizes
- GB causal9: network minus GB2, seeds 0 to 2; one test for each of the five offsets
- GB causal7: network minus GB2, seeds 0 to 2; one test for each of the five offsets
- GB causal13: network minus GB2, seeds 0 to 2; one test for each of the five offsets
- GB cutoff aware: network minus GB2, seeds 0 to 2; one test for each of the five offsets
- GB raw backward: network minus GB2, seeds 0 to 2; one test for each of the five offsets
- power note: With seven matches Holm-corrected p-values cannot be below 0.078 in a family of five and 0.125 in a family of eight. No family can reach 0.05.
- secondary: ["training-size results at each single offset", "gain at five matches minus gain at one match", "GB2 of each filter minus the nine-frame GB2, ten seeds", "change of the network's advantage against the nine-frame reference", "own selection minus frozen weights for test-time averaging", "top3, mrr and nll"]
- exploratory: ["everything minus the sum of the individual gains", "anything added later"]

### reference checks

- full: {"0.0": 0.693, "0.4": 0.638}
- R1: {"0.0": 0.632, "0.4": 0.609}
- GB2: {"0.0": 0.651, "0.4": 0.586}
- note: rounded values to check the pipeline; nothing is tuned to them
- missing data: A failed job is tried three times. A comparison needs all seeds and folds of both sides. Incomplete experiments are reported as incomplete and get no test.
- exclusions: No pass, match, seed or offset is removed after results are seen.

## B1 external

- models: ["full (Phase 3)", "R1 (Phase 4)", "GB2 (Phase 4)", "ball direction, passer direction and nearest team-mate rules"]
- frozen: weights, standardisation, filter, candidate rules and offsets stay as they are
- aggregation: Each of the 70 models of an offset (7 folds, 10 seeds) is tested on every external match; its accuracy is averaged with equal weight inside the match. Second reading: mean probability of the 70 models. External matches are never pooled with the seven IDSSE matches.
- eligibility: completed open-play pass, passer and receiver known, 9 or 10 team-mates and 10 or 11 opponents at the cutoff, complete window. Exclusions are counted by reason.
- frame rate: 25 Hz is used directly. Other rates are resampled for each pass from frames at or before the cutoff only.
- reporting: every match separately; bootstrap over matches only with at least five matches
- no tuning: external results are never used to choose anything

## B2 contact

- definition: first frame in which the passer's foot or head visibly moves the ball for this pass
- sample: 210 passes: 15 for each match and half, spread over pass length
- second annotation: every third pass
- blinding: the annotation sheet has no emitted frame and no result; the key is a separate file
- error: emitted time minus annotated contact time; negative means early
- outputs: ["signed median", "interquartile range", "median absolute error", "shares early, within the tolerance and late", "share of cutoffs after contact at each offset"]
- not allowed: ball speed, ball distance or a synchroniser as a replacement for labels
