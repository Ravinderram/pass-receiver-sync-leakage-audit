# Phase 2 protocol: independent offset selection and match-level cross-validation

Readable copy of `phase_02_protocol.json`. SHA-256 of that file: `28ed120dd9723bc819169191d37443d00f8aa59cce76b4083769e809bfad74b9`

## Manuscript

Access-2026-57296

## Protocol version

1.0

## Configuration id

phase2-causal9-v1

## Frozen at

2026-12-29T19:01:37+01:00

## Status of the data

Retrospective, internally validated revision study. All seven matches were examined before, in the original research and in Phase 1. They are not an untouched external test set.

## Known before freezing

Phase 1 had already computed ball-direction and nearest-team-mate accuracy with the causal filter at 0.0, 0.2, 0.4, 0.8 and 1.2 s, pooled AND per match. In those numbers the mean excess was above zero at every offset. The selection rule and the tolerances were given in the Phase 2 task. Freezing the protocol prevents later changes; it does not make the analysis blind. New at the time of freezing: the 0.04 s sweep, passer-direction and most-advanced probes under the corrected filter, folds, filter sensitivity, id-matched synchroniser comparison and all inferential statistics.

## Research questions

- **RQ1:** How does the information in ball movement change as the window moves earlier?
- **RQ2:** Is 0.4 s still justified after the correction?
- **RQ3:** Can an offset be selected without the outer test match?
- **RQ4:** Is the selected offset the same across matches?
- **RQ5:** How sensitive are the findings to the causal filter?
- **RQ6:** Is the ball-direction rule consistently better than the nearest team-mate?
- **RQ7:** One universal offset, or several lead times?

## Matches

J03WPY, J03WOH, J03WQQ, J03WOY, J03WR9, J03WMX, J03WN1

## Fps

25

## Offset definition

whole frames counted backwards from the emitted synchronised frame; not time before ball contact

## Primary offsets frames

0, 5, 10, 20, 30

## Exploratory offsets frames

0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30

## Background offsets frames

40, 50, 75, 100

## Background offsets note

exploratory only; shows how large the excess is long before the emitted frame, so that a small excess can be interpreted. Never used for selection.

## Window

- **steps:** 13
- **stride frames:** 3
- **last input frame:** cutoff
- **history s:** 1.44

## Primary method

causal9

## Methods

- **causal7:** trailing quadratic, 7 frames
- **causal9:** trailing quadratic, 9 frames (Phase 1 correction)
- **causal13:** trailing quadratic, 13 frames
- **cutoff aware:** 1 Hz zero-phase Butterworth on data cut at the cutoff
- **raw backward:** raw position, v[t] = (x[t] - x[t-1]) * 25

## Eligibility

completed open-play pass (Play_Pass, Play_Cross); one XML event; window inside the half; 9 or 10 team-mates and 10 or 11 opponents (config.py); receiver on the pitch at the cutoff; no missing value in the window

## Populations

- **primary:** passes eligible at all five primary offsets with the method in question
- **exploratory:** passes eligible at all 31 offsets
- **all eligible:** every eligible pass at each offset, reported separately
- **method comparison:** passes eligible with all five methods at all five offsets

## Candidates

team-mates on the pitch at the cutoff, passer excluded; the same list for every probe; metres and metres per second, before standardisation

## Probes

- **ball direction:** team-mate with the largest cosine between the ball velocity and the vector from ball to team-mate
- **nearest teammate:** team-mate closest to the passer
- **passer direction:** largest cosine between the passer velocity and the vector from passer to team-mate
- **most advanced:** largest x after rotation so that the passing team attacks +x (side from past goalkeeper positions)
- **random:** 1 / number of candidates, expected value

## Undefined direction

speed below 0.01 m/s: the direction probe answers with the nearest team-mate, so it adds nothing to the excess; frequency reported; accuracy on defined passes reported separately. A team-mate at zero distance gets cosine 0.

## Tie breaking

lowest teamsheet slot

## Missing data

no imputation; a window with a missing value is not eligible; counts reported

## Duplicates

All events are kept in the primary population. Sensitivity 1 removes the 16 passes that share passer and emitted frame with another pass. Sensitivity 2 removes every pass that shares its emitted frame with any other pass (108).

## Excess

D(m,t) = B(m,t) - N(m,t): ball-direction accuracy minus nearest-team-mate accuracy on the same passes of match m

## Primary selection rule

On the development matches, take the unweighted mean of D(m,t). Select the smallest primary offset t for which the mean is <= 0 at t and at every larger primary offset. Otherwise: NO QUALIFYING OFFSET.

## No offset

Report NO QUALIFYING OFFSET. No fallback to 0.4 s or to the largest offset.

## Secondary tolerances pp

1, 2, 3, 5

## Tolerance note

sensitivity only; none is a definition of leakage; no favourite is chosen

## Decision statements

- **0.4 s justified:** only if the primary rule selects 0.4 s
- **universal offset supported:** only if the primary rule selects the same offset in all seven outer folds

## Outer folds

leave one match out (7)

## Inner folds

within the six development matches, leave one out (6 per outer fold, 42 in all); the outer selection uses all six development matches

## Fixed reference

0.4 s is evaluated in every fold as the published setting, not as a selection

## Original split

- **train:** J03WPY, J03WOH, J03WQQ, J03WOY
- **validation:** J03WR9
- **test:** J03WMX, J03WN1

## Statistics

- **unit:** match
- **bootstrap:** 10,000 resamples of the seven matches with replacement, paired, percentile 95% interval
- **exact test:** two-sided sign-flip test over all 128 sign patterns of the seven match differences; assumes differences symmetric around zero under the null
- **t interval:** 95% t interval with 6 degrees of freedom, as a second view
- **smallest possible p:** 2/128 = 0.0156, so after Holm over five offsets no primary comparison can fall below 0.078. Effect sizes, intervals and match counts carry the evidence.
- **correction:** Holm within each family
- **families:** 
  - **primary:** D at the five primary offsets, causal9
  - **secondary A:** D(t) - D(0.4 s) at the other four offsets
  - **secondary B:** passer-direction and most-advanced minus nearest, five offsets each
  - **secondary C:** DataBallPy minus own synchroniser, and D for both, at the emitted frame
  - **exploratory:** D at the 31 offsets
- **fold dependence:** outer folds share development matches; summaries over folds are descriptive

## Filter choice note

The 9-frame filter was chosen in Phase 1 on J03WPY, J03WOH, J03WQQ and J03WOY with signal criteria only. Sensitivity: in every outer fold choose the window among 5, 7, 9, 11, 13, 15 frames by the smallest player-velocity error against a 3 Hz zero-phase reference on the six development matches, then repeat the selection.

## Synchronisers

DataBallPy frames mapped to the same raw arrays; labels joined by XML event id only; no matching by time

## Random seeds

- **bootstrap:** 20261230
- **perturbation:** 20261231

## Amendments

numbered files; this file is never edited

## Software

- **python:** 3.12.12
- **numpy:** 2.2.6
- **scipy:** 1.18.1
- **pandas:** 2.3.3
- **matplotlib:** 3.11.1
- **floodlight:** 1.2.0
- **databallpy:** 0.8.1
