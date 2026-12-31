# Phase 4 protocol: feature ablation, ball dependency and shortcut analysis

The JSON file is the reference. SHA-256: `c13deda41adc903715b629f6e0cc49188d9be6d26013489f0c93d5843fd753e1`

## Manuscript

Access-2026-57296

## Version

1.0

## Frozen at

2026-12-30T11:40:32

## Manifest

- **file**: ../phase_03_model_training/phase_04_experiment_manifest.json
- **sha256**: dd04d7af06549c85a3f9dfde31384128347731cc817fa4a2017fa5a2ededa3a4

## Phase 03 protocol sha256

09f7989565ce014197abe461d11d9e711879c11c43368d0a20f0a0734d79299f

## Known before freezing

All Phase 3 results, including the held-out accuracy of the full model, the rules and gradient boosting, and the cross-offset table. The masking results of the submitted paper. No Phase 4 model had been trained and no mask had been applied to a Phase 3 model.

## Status of the data

Internal, retrospective evaluation on seven matches that were examined before. Not an external test.

## Research questions

- How accurate is the network without ball inputs?
- How much of the accuracy is associated with ball inputs?
- How much is associated with explicit ball velocity?
- How much with explicit player velocity?
- Can the network use movement from positions alone?
- What does the static ball position add?
- Do inference masking and retraining give different answers?
- Does pretraining help?
- Does the advantage over gradient boosting remain when both can use ball information?
- Does ball dependence change with the offset?
- Are results consistent over matches, seeds and filters?
- Is the accuracy loss across offsets smaller without ball features?

## Population

the same 4,226 passes as Phase 3 at every offset

## Folds

- fold: 1, test_match: J03WPY, early_stopping_match: J03WOH, training_matches: ['J03WQQ', 'J03WOY', 'J03WR9', 'J03WMX', 'J03WN1']
- fold: 2, test_match: J03WOH, early_stopping_match: J03WQQ, training_matches: ['J03WPY', 'J03WOY', 'J03WR9', 'J03WMX', 'J03WN1']
- fold: 3, test_match: J03WQQ, early_stopping_match: J03WOY, training_matches: ['J03WPY', 'J03WOH', 'J03WR9', 'J03WMX', 'J03WN1']
- fold: 4, test_match: J03WOY, early_stopping_match: J03WR9, training_matches: ['J03WPY', 'J03WOH', 'J03WQQ', 'J03WMX', 'J03WN1']
- fold: 5, test_match: J03WR9, early_stopping_match: J03WMX, training_matches: ['J03WPY', 'J03WOH', 'J03WQQ', 'J03WOY', 'J03WN1']
- fold: 6, test_match: J03WMX, early_stopping_match: J03WN1, training_matches: ['J03WPY', 'J03WOH', 'J03WQQ', 'J03WOY', 'J03WR9']
- fold: 7, test_match: J03WN1, early_stopping_match: J03WPY, training_matches: ['J03WOH', 'J03WQQ', 'J03WOY', 'J03WR9', 'J03WMX']

## Offsets s

- 0.0
- 0.2
- 0.4
- 0.8
- 1.2

## Preprocessing

Phase 3 tensors (trailing quadratic fit over 9 frames), checked by checksum. S1: causal7, causal13, cutoff_aware, raw_backward; same passes, labels, pretraining frames and pretraining targets.

## Standardisation

mean and standard deviation of x, y, vx, vy, separately for players and ball (original function), fitted on the five training matches at the offset of the run. The same numbers are used for pretraining, training, validation and test. Ablation is applied after standardisation (value 0 = training mean), except for R1 and R5, where raw values are changed first.

## Training

- **optimiser**: Adam
- **learning_rate**: 0.001
- **batch_size**: 256
- **max_epochs**: 60
- **patience**: 8
- **loss**: cross-entropy over the present team-mates
- **selection**: best validation top-1, first epoch wins ties
- **augmentation**: mirror copy of every training pass
- **test_time**: logits averaged over the pass and its mirror image (original setting, also used for validation)
- **precision**: 32-bit floating point; no mixed precision
- **scheduler**: none
- **hyperparameter_search**: none

## Pretraining

- **task**: predict the displacement of every object 1.0 s after the end of the window (original task); no receiver labels
- **inputs**: random in-play windows of the five training matches, corrected filter, the same 13-step window
- **target**: difference of filtered positions 25 frames later; used only as a target
- **windows_requested**: 20000
- **epochs**: 8
- **batch_size**: 512
- **learning_rate**: 0.001
- **window_sampling_seed**: 0
- **encoders**: new encoders for R1 to R5 and S1, one per fold, offset and seed, trained with the inputs of the experiment. The Phase 3 encoders are not used.
- **difference_from_original**: The original project used one encoder with seed 0 for all model seeds. The saved encoder file also contains the untrained scoring head, so all original seeds started from identical weights and differed only in the order of the batches. Here the pretraining seed equals the model seed, so a seed changes the start weights, the pretraining and the batch order. The seed spread is therefore more honest and may be larger.

## Model

- **source**: step8_model.PassReceiverNet, unchanged
- **parameters**: 35909

## Experiments

- **R1**: 
  - **sub**: 4A
  - **label**: no ball information
  - **ablation**: R1
  - **filter**: causal9
  - **pretraining**: True
  - **offsets**: 
    - 0.0
    - 0.2
    - 0.4
    - 0.8
    - 1.2
  - **seeds**: 
    - 0
    - 1
    - 2
    - 3
    - 4
    - 5
    - 6
    - 7
    - 8
    - 9
  - **status**: manifest
- **R2**: 
  - **sub**: 4B
  - **label**: no explicit ball velocity
  - **ablation**: R2
  - **filter**: causal9
  - **pretraining**: True
  - **offsets**: 
    - 0.0
    - 0.2
    - 0.4
    - 0.8
    - 1.2
  - **seeds**: 
    - 0
    - 1
    - 2
    - 3
    - 4
    - 5
    - 6
    - 7
    - 8
    - 9
  - **status**: manifest
- **R3**: 
  - **sub**: 4B
  - **label**: no explicit player velocity
  - **ablation**: R3
  - **filter**: causal9
  - **pretraining**: True
  - **offsets**: 
    - 0.0
    - 0.2
    - 0.4
    - 0.8
    - 1.2
  - **seeds**: 
    - 0
    - 1
    - 2
    - 3
    - 4
    - 5
    - 6
    - 7
    - 8
    - 9
  - **status**: manifest
- **R4**: 
  - **sub**: 4B
  - **label**: no explicit velocity
  - **ablation**: R4
  - **filter**: causal9
  - **pretraining**: True
  - **offsets**: 
    - 0.0
    - 0.2
    - 0.4
    - 0.8
    - 1.2
  - **seeds**: 
    - 0
    - 1
    - 2
    - 3
    - 4
    - 5
    - 6
    - 7
    - 8
    - 9
  - **status**: manifest
- **R5**: 
  - **sub**: 4B
  - **label**: static ball position, no ball movement
  - **ablation**: R5
  - **filter**: causal9
  - **pretraining**: True
  - **offsets**: 
    - 0.0
    - 0.2
    - 0.4
    - 0.8
    - 1.2
  - **seeds**: 
    - 0
    - 1
    - 2
    - 3
    - 4
    - 5
    - 6
    - 7
    - 8
    - 9
  - **status**: manifest
- **R6**: 
  - **sub**: 4C
  - **label**: full input, no pretraining
  - **ablation**: none
  - **filter**: causal9
  - **pretraining**: False
  - **offsets**: 
    - 0.0
    - 0.2
    - 0.4
    - 0.8
    - 1.2
  - **seeds**: 
    - 0
    - 1
    - 2
    - 3
    - 4
    - 5
    - 6
    - 7
    - 8
    - 9
  - **status**: manifest
- **S1_causal7**: 
  - **sub**: 4D
  - **label**: full input, filter causal7
  - **ablation**: none
  - **filter**: causal7
  - **pretraining**: True
  - **offsets**: 
    - 0.0
    - 0.2
    - 0.4
    - 0.8
    - 1.2
  - **seeds**: 
    - 0
    - 1
    - 2
  - **status**: manifest
- **S1_causal13**: 
  - **sub**: 4D
  - **label**: full input, filter causal13
  - **ablation**: none
  - **filter**: causal13
  - **pretraining**: True
  - **offsets**: 
    - 0.0
    - 0.2
    - 0.4
    - 0.8
    - 1.2
  - **seeds**: 
    - 0
    - 1
    - 2
  - **status**: manifest
- **S1_cutoff_aware**: 
  - **sub**: 4D
  - **label**: full input, filter cutoff_aware
  - **ablation**: none
  - **filter**: cutoff_aware
  - **pretraining**: True
  - **offsets**: 
    - 0.0
    - 0.2
    - 0.4
    - 0.8
    - 1.2
  - **seeds**: 
    - 0
    - 1
    - 2
  - **status**: manifest
- **S1_raw_backward**: 
  - **sub**: 4D
  - **label**: full input, filter raw_backward
  - **ablation**: none
  - **filter**: raw_backward
  - **pretraining**: True
  - **offsets**: 
    - 0.0
    - 0.2
    - 0.4
    - 0.8
    - 1.2
  - **seeds**: 
    - 0
    - 1
    - 2
  - **status**: manifest

## Feature rules

- **R1**: ball object absent, all its features 0, distance to ball 0 for every object; no ball in the pretraining input or loss
- **R2**: ball vx, vy 0
- **R3**: player vx, vy 0
- **R4**: R2 and R3
- **R5**: R2, and the ball position of the last step at all 13 steps
- **R6**: full input, random start weights
- **S1**: full input, other filter

## Clarification of r5

The distance to the ball of the 12 earlier steps would still show how the ball moved. In R5 it is computed again with the static ball position. The manifest names R5 'ball position without any ball movement' but does not mention this feature. Decided before training.

## Wording

R2 to R4 are 'without explicit velocity features', never 'without movement information'. R1 is 'without ball-derived model inputs, conditional on the same retrospectively identified passes'.

## Inference masks

- **I1**: rule R1 on the frozen Phase 3 models
- **I2**: rule R2
- **I3**: rule R4

## Metrics

- **primary**: top-1 accuracy: mean over the ten seeds inside each held-out match, then the unweighted mean of the seven matches
- **secondary**: 
  - top-2
  - top-3
  - top-5
  - MRR
  - mean and median rank
  - cross-entropy
  - Brier score (sum over candidates, 0 to 2)
  - ECE, 10 equal-width bins, top-1 probability
- **descriptive**: 
  - candidate ROC-AUC
  - candidate average precision
  - pass-weighted accuracy
  - seed ensemble (mean probability), reported separately

## Ball information gap

full model minus R1, top-1, percentage points; negative values are kept

## Masking vs retraining

masking drop = full - masked; retraining gap = full - retrained; difference = retrained - masked; only for equal rules: I1/R1, I2/R2, I3/R4

## Cross offset

every frozen model at all five offsets with its own standardisation. Drop = accuracy at the training offset minus accuracy at the test offset. Main case: trained 0.0 s, tested 0.4 s.

## Statistics

- **unit**: match; seeds are averaged first
- **bootstrap**: 10,000 resamples of the seven matches, paired, percentile 95%
- **test**: exact two-sided sign-flip over 128 patterns
- **smallest_p**: 0.015625
- **correction**: Holm inside each family
- **families**: 
  - **A**: full minus R1, top-1, 0.0, 0.2, 0.4, 0.8, 1.2 s
  - **B**: full minus R2, top-1, 0.0, 0.2, 0.4, 0.8, 1.2 s
  - **C**: R1 minus I1 (retrained minus masked), top-1, 0.0, 0.2, 0.4, 0.8, 1.2 s
  - **D**: full minus R6, top-1, 0.0, 0.2, 0.4, 0.8, 1.2 s
  - **E**: full minus GB2 (amendment 1), top-1, 0.0, 0.2, 0.4, 0.8, 1.2 s
  - **F**: cross-offset drop (0.0 to 0.4 s) of the full model minus the drop of R1, of R2 and of R5: three tests
- **exploratory**: everything else, without correction
- **family_average**: for A to E also one test on the mean over the five offsets, reported without correction across families
- **secondary**: 
  - full minus R3, minus R4, minus R5
  - R2 minus R4 (player velocity when ball velocity is absent)
  - I2 against R2, I3 against R4
  - R1 minus GB1, minus nearest team-mate, minus passer direction, minus ball direction
  - GB2 minus GB1
  - cross-offset drops of R3, R4, R6 and of the other test offsets
  - R6 against full in top-3, MRR, epochs and seed spread
  - S1 minus the 9-frame model with the same three seeds
- **smallest_possible**: The smallest exact p-value with seven matches is 2/128 = 0.0156. In a family of five tests the smallest adjusted value is 0.078, in F 0.047. Families A to E can therefore not fall below 0.05. This is a limit of the number of matches; it says nothing about the size of an effect.
- **reading**: A difference is called consistent if all seven matches have the same sign and the bootstrap interval excludes 0. Otherwise it is called uncertain. A small or uncertain difference is not evidence of no effect.

## Checkpoint selection

best validation top-1, first epoch wins ties

## Test access

held-out matches are read only by the evaluation scripts for models with a checksum. A sub-phase is evaluated when its training is complete; no later setting depends on the result.

## Expected runs

- **supervised**: 6 x 350 = 2,100 and S1 420
- **encoders**: 5 x 350 = 1,750 and S1 420

## Missing data

No imputation. A pass without a prediction stops the evaluation.

## Failures

a failed run is repeated at most twice from its last checkpoint; every failure is logged and reported; no seed is dropped

## Order

- audit
- 4A
- 4B
- 4C
- 4D

## Amendments

numbered files in configurations/; this file is never edited

# Amendment 1

SHA-256: `9645701b11a968d230a60c9ce3d937f678b69af975883c5ce240cc8d1ee42f91`

- **amendment**: 1
- **date**: 2026-12-30T11:40:32
- **base_protocol_sha256**: c13deda41adc903715b629f6e0cc49188d9be6d26013489f0c93d5843fd753e1
- **reason**: Experiments that the Phase 4 request asks for or that close a gap found in the feature audit, but that are not in the manifest. Written before any Phase 4 training.
- **GB2**: 
  - **status**: primary family E
  - **what**: gradient boosting with the original eight features, player velocity features and 16 ball features; original hyperparameters; same training matches, passes and ten seeds
  - **runs**: 35 jobs with ten fits each
- **GB1V**: 
  - **status**: supplementary
  - **what**: the same without the 16 ball features. GB2 minus GB1V shows the ball features alone; R1 minus GB1V compares two methods that both have no ball information
  - **runs**: 35 jobs with ten fits each
- **R1R**: 
  - **status**: supplementary
  - **what**: rule R1 without pretraining. Pretraining windows are chosen with the ball, and the nearest player to the ball gets the passer place. R1R does not have this path.
  - **offsets**: 
    - 0.0
    - 0.2
    - 0.4
    - 0.8
    - 1.2
  - **seeds**: 
    - 0
    - 1
    - 2
- **S2**: 
  - **status**: supplementary
  - **what**: rule R1 with the four other filters, to see whether the ball information gap depends on the filter
  - **offsets**: 
    - 0.0
    - 0.4
  - **seeds**: 
    - 0
    - 1
    - 2
- **masks**: 
  - **I4**: ball object absent, distance to ball kept: the ball token mask of the submitted paper (called I1 in the Phase 4 request)
  - **I5**: ball object absent, distance to ball = mean of the training matches: the second mask of the submitted paper (called I2 in the request)
  - **I6**: rule R3
  - **I7**: rule R5
- **S1_masks**: I1 on the S1 models
- **mask_names**: 
  - **request I1**: I4
  - **request I2**: I1 (zero, matches R1) and I5 (training mean)
  - **request I3**: I2
- **analysis**: 
  - **supplementary**: 
    - R1R minus R1 (three seeds)
    - GB2 minus GB1V
    - R1 minus GB1V
    - I4 and I5 drops
    - S2 gaps against the 9-frame gap with the same three seeds
