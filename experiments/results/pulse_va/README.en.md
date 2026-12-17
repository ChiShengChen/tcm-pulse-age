# Predicting chronological age from TCM pulse-diagnosis waveforms: results for the EMBC 2027 submission

> **Translation.** This is an English translation of [`README.md`](README.md), made on
> 2026-12-17. The Traditional Chinese file is the document that was actually written and
> used, and it is authoritative: where the two differ, `README.md` wins. Nothing was
> added, dropped or softened; every number, interval and date is as in the original.
> Links into `pulse_embc_paper/review/` and `pulse_embc_paper/main.pdf` do not resolve
> in the public repository, which does not contain the manuscript or the reviews.

2026-12-07, with the post-review sensitivity analyses added on 2026-12-08. The analysis
follows a [protocol fixed in advance](../../pulse_va/protocol.md)
([English](../../pulse_va/protocol.en.md)), written before the main analysis — but a
pilot had been run on the three-hospital release before the protocol was written (see
the end of this file), so the directions of C1 and C3 were known in advance. C4 was
added only after C2 had been seen, C5 only after C1–C4, and the sensitivity analyses
(amendment 6) and the random-weight controls for the general models (amendment 7) only
after every result had been seen. The protocol's amendment log records each of these.

**Framing.** This is a study of digital TCM pulse diagnosis. The Hunan data were
collected by Hunan University of Chinese Medicine at three affiliated TCM hospitals,
with a pulse-diagnosis device from the China Academy of Chinese Medical Sciences that
measures the radial pulse at the wrist with a pressure sensor. We use the waveform to
predict chronological age, asking how much information it carries beyond blood
pressure, BMI and sex. Pulse-type recognition (結脈, 代脈 and so on) would need a pulse
label for each waveform, which these data do not have, so it is out of scope here. The
released files hold a single channel, and the original paper states neither the pulse
position (cun, guan or chi) nor the hold-down pressure (fu, zhong or chen).

## Findings

![Three main results](summary.png)

- **C1 holds: the waveform does carry information beyond the covariates.** SBP, DBP,
  BMI and sex alone give MAE 9.12 years and R² 0.36. Adding the mean beat brings this
  down to 7.77 years and R² 0.50. The MAE difference is −1.34 years, 95% interval
  [−2.11, −0.59].
- **C2 fails: the PPG foundation model did not help.**
  - PaPaGei-S with covariates, against the randomly initialised same architecture, is
    +0.24 years [−0.31, +0.83] — no better than random initialisation.
  - PaPaGei-S with covariates, against the mean beat, is +0.88 years [+0.13, +1.62] —
    worse than the mean beat.
  - Without covariates, PaPaGei-S is 0.59 years worse than random initialisation
    [+0.11, +1.12].
- **C3: the dataset authors' split inflates the score.** With the same pipeline
  (handcrafted features plus a random forest), splitting pulse cycles at random 70/30
  gives R² 0.65 and MAE 5.45 years; splitting by subject 70/30 gives R² 0.17 and MAE
  9.09 years. Under the cycle-level split, 96% of the test cycles come from people who
  also appear in training.
- **C4 is uninformative and cannot serve as a positive control (rewritten in amendment
  6).** On PulseDB's fingertip PPG, PaPaGei-S against random initialisation differs by
  only +0.06 years [−0.27, +0.37]. But in those data the covariates reach R² 0.10 and
  the mean beat adds nothing either, so there is no detectable age signal at all, and
  the control cannot distinguish "the pipeline cannot extract PaPaGei's benefit" from
  "the task itself is too hard". The paper drops the inference from C4 that "C2 cannot
  be attributed to signal type" and says only that PaPaGei did not help on these
  pulse-diagnosis data.
- **The general time-series foundation models tie with the mean beat.** MOMENT and
  Mantis with covariates both give 7.51 years; against the mean beat that is −0.27
  years, with an interval crossing 0.
- **C5: only C5a holds — pressure-wave pretraining beat random initialisation, but it
  did not beat PPG pretraining, and it did not beat the mean beat.** On the secondary
  feature layer, PPG pretraining is in fact better than pressure-wave pretraining. See
  the C5 section below.
- **The post-hoc sensitivity analyses (amendment 6) flipped nothing.** With heart rate
  added to the covariates, the mean beat's gain is still −1.39 years [−2.16, −0.62];
  with the robust read-out, all six C1–C5 decisions are unchanged. They also showed that
  the dataset authors' pipeline reaches R² 0.37 under a cycle-level split using SBP and
  sex alone, with no waveform at all. See the sensitivity section.
- **The data audit found four problems**, in the next section.

## Data audit (226-subject version)

The raw numbers are in [audit.json](audit.json).

| Problem | What it is | What we did |
|---|---|---|
| Sampling rate | The paper states a 1000 Hz device and about 30 s per recording; the released files hold 2001 samples per person, with a median of 152 samples per beat. At 1000 Hz that is 395 bpm over a 2-second segment. At 200 Hz it is 79 bpm over 10 seconds (2001 = 200 × 10 + 1). The number of beats in a segment (median about 12) does not depend on the assumed sampling rate, so it cannot be used to infer it | Treat as 200 Hz; also run PaPaGei at 150 and 250 Hz |
| Duplicate waveform | 0015797 and 0015798 have raw waveforms identical sample for sample, but different ages (31 versus 20) and different blood pressures | Both excluded |
| Inconsistent labels | 0016661 is 58 years, BMI 29, 140/88 in the raw file, and 47 years, BMI 24, 117/86 in the cycle file | Excluded |
| Cycle file | One waveform among the 1,364 cycles is a duplicate; the paper's abstract says 1,364 while its Data Records section says 2,365 | Described only |

The three-hospital release (472 subjects) has inconsistent licence information: the
licence field on its Figshare page is empty, while the DataCite record says CC BY 4.0.
The authors should be asked before it is used; this submission does not use it. It has
two further problems: its 2,365 cycles are really 1,184 cycles each appearing twice, and
they come from only 151 people.

## Age prediction (Hunan, n = 223)

Subject-level 5-fold cross-validation stratified by age quintile, repeated 10 times;
the read-out is ridge; MAE is the mean ± SD over the 10 repeats. The complete numbers
are in [metrics_age_main.csv](metrics_age_main.csv).

| Input | Alone, MAE | Alone, R² | +covariates, MAE | +covariates, R² |
|---|---|---|---|---|
| Training-fold median age | 11.68 ± 0.03 | −0.05 | — | — |
| SBP and DBP only | 10.67 ± 0.05 | 0.15 | — | — |
| Covariates (SBP, DBP, BMI, sex) | 9.12 ± 0.06 | 0.36 | — | — |
| Mean beat (256-d) | 9.21 ± 0.15 | 0.29 | **7.77 ± 0.17** | **0.50** |
| The authors' 15 handcrafted features | 9.04 ± 0.13 | 0.29 | 8.04 ± 0.69 | −0.07 |
| MOMENT-1-large | 8.51 ± 0.14 | 0.36 | **7.51 ± 0.10** | **0.50** |
| Mantis-8M | 8.71 ± 0.16 | 0.34 | **7.51 ± 0.10** | **0.51** |
| Chronos-Bolt-base | 8.92 ± 0.15 | 0.33 | 7.88 ± 0.14 | 0.48 |
| Randomly initialised ResNet (PaPaGei-S architecture, 3 seeds) | 9.44 ± 0.12 | 0.27 | 8.42 ± 0.17 | 0.41 |
| PaPaGei-S | 10.03 ± 0.16 | 0.20 | 8.66 ± 0.29 | 0.39 |
| PaPaGei-P | 9.83 ± 0.13 | 0.24 | 8.81 ± 0.14 | 0.36 |
| PaPaGei-S, assuming 150 Hz | 9.91 ± 0.12 | 0.22 | 8.86 ± 0.11 | 0.35 |
| PaPaGei-S, assuming 250 Hz | 10.36 ± 0.13 | 0.14 | 8.95 ± 0.17 | 0.35 |

- The negative R² of the handcrafted features with covariates comes almost entirely from
  one person (0019716): the ratio features take extreme values there and extrapolate to
  an error of 59 years. The protocol did not predefine any outlier handling, so this is
  reported as it stands. The post-hoc robust read-out clips predictions to the training
  fold's age range, which brings R² back to 0.48.
- Sensitivity analysis with all 226 people: the three pre-registered comparisons move by
  at most 0.02 years, and every comparison by at most 0.17 years. The conclusions do not
  change ([metrics_age_all226.csv](metrics_age_all226.csv)).
- Systolic blood pressure (the secondary target): no waveform representation beat age,
  BMI and sex alone (MAE 8.55). The mean beat is in fact 0.50 years worse
  [+0.12, +0.89]. The waveforms in this release are in arbitrary units and carry no
  absolute pressure information, so this was expected.

Paired comparisons (each person's absolute error is first averaged over the 10 repeats,
then bootstrapped over subjects 2,000 times):

| Comparison | MAE difference (years) | 95% interval |
|---|---|---|
| Mean beat+covariates − covariates (C1) | −1.34 | [−2.11, −0.59] |
| PaPaGei-S+covariates − random init+covariates (C2a) | +0.24 | [−0.31, +0.83] |
| PaPaGei-S+covariates − mean beat+covariates (C2b) | +0.88 | [+0.13, +1.62] |
| PaPaGei-S − random init (alone) | +0.59 | [+0.11, +1.12] |
| MOMENT+covariates − mean beat+covariates | −0.27 | [−0.91, +0.36] |
| Mantis+covariates − mean beat+covariates | −0.27 | [−0.85, +0.28] |

## How the data are split (C3)

The dataset authors' pipeline: 15 handcrafted features per cycle plus SBP and sex, with
`RandomForestRegressor(100, max_depth=25, random_state=42)`. The complete numbers are in
[leakage.csv](leakage.csv).

| Data | Split | MAE | R² | Test cycles whose subject is also in training |
|---|---|---|---|---|
| 226 people (the authors' data) | Cycle-level 70/30, 20 times | 5.45 ± 0.21 | 0.65 ± 0.04 | 96% |
| 226 people | The authors' own single run (random_state 42) | 5.39 | 0.62 | — |
| 226 people | By subject 70/30, 20 times | 9.09 ± 0.68 | 0.17 ± 0.13 | 0% |
| 223 people | Cycle-level 70/30, 20 times | 5.35 ± 0.27 | 0.66 ± 0.04 | 97% |
| 223 people | By subject 70/30, 20 times | 9.17 ± 0.89 | 0.19 ± 0.14 | 0% |

Three papers in the literature use these data, and validate as follows:

- The original data paper: pulse cycles split at random 70/30.
- ICCE 2026: R² 0.93 for men, using cycle-level validation.
- Frontiers 2026: subject-level 5-fold on the 452-subject version, MAE 7.14 years. But
  its age-bias correction coefficients are fitted on the test fold's actual ages; before
  correction it is 7.85 years. Its set of subjects differs from ours, so it cannot be
  compared head to head with this table.

**Age-bias correction (secondary).** On these data, the (prediction − b)/a correction
makes MAE worse by 2.5–5.8 years for all three models
([bias_correction.csv](bias_correction.csv)). The reason is that predictions here are
compressed more, and dividing by a small slope amplifies the error. Fitting on the test
fold is 0.3–0.9 years better than fitting on the training fold; that gap is exactly the
optimistic bias introduced by fitting the correction on test labels.

## The PulseDB positive control (C4)

300 people were drawn at random from the VitalDB part of PulseDB v2.0, with one 10-second
window each carrying both fingertip PPG and radial arterial catheter pressure (ABP). The
sample is aged 8–92 years, mean 58.7, all patients under surgical anaesthesia. The
complete numbers are in [pulsedb_metrics.csv](pulsedb_metrics.csv).

| Input | PPG +covariates, MAE | PPG R² | ABP +covariates, MAE | ABP R² |
|---|---|---|---|---|
| Covariates only | 10.72 | 0.10 | 10.72 | 0.10 |
| Mean beat | 10.84 | −0.05 | 10.53 | 0.09 |
| Randomly initialised ResNet | 11.26 | 0.05 | 11.05 | 0.08 |
| PaPaGei-S | 11.32 | 0.05 | 11.41 | 0.01 |
| Mantis-8M | 10.31 | 0.18 | 9.52 | 0.26 |

- PaPaGei-S against random initialisation: PPG +0.06 [−0.27, +0.37], ABP
  +0.36 [−0.01, +0.70]. The difference between the two (PPG minus ABP) is
  −0.30 [−0.72, +0.14].
- In this anaesthetised population the age signal in a 10-second window is weak to begin
  with: the covariates reach only R² 0.10, and the mean beat does not beat the
  covariates on either signal (PPG +0.12 [−0.61, +0.92]). So C4 does not pass, and it
  cannot tell apart "the task itself is too hard" from "the pipeline cannot extract
  PaPaGei's benefit". After the review (amendment 6) C4 was renamed an "uninformative
  control", and the paper no longer infers anything about C2 from it.
- For contrast: Brag (arXiv 2603.14030) shows that on 906 PulseDB patients, frozen PPG
  model embeddings plus ridge can indeed predict age. So "there is no age signal in
  PulseDB" holds only for this setting of 300 people with one 10-second window each.
- PaPaGei's pretraining data include VitalDB PPG, so the PPG side here is in-domain.

## Pressure-wave pretraining (C5)

Protocol amendment 3: added after C1–C4 were seen, and fixed before any pretraining was
run.

**Setup**
- Architecture: PaPaGei-P's ResNet1D, 5.0M parameters.
- Method: contrastive learning, with two windows from the same person as positives.
- Data: 1,000 people and 35,363 windows from PulseDB VitalDB, disjoint from C4.
- ABP and PPG each trained with 3 seeds, 4,000 steps each. `gq` job 6982; the six runs
  took 1 hour 56 minutes in total.

Check that training had not broken: top-1 same-person window matching on the 100 people
held out from PulseDB (98 of whom could actually be paired), where chance is 0.010. At
the final step, ABP reaches 0.214–0.235 and PPG 0.173–0.194.

**The two feature layers**
- Primary (o1, `outputs[1]`): the time-average pooled features after the last ReLU.
- Secondary (o0, `outputs[0]`): the linear layer that follows the pooled features, which
  is where the loss is computed.

The o0 layer matters. In the main analysis, the public PaPaGei-S/-P models and their
randomly initialised controls were all read at `model(...)[0]`, that is, this layer,
which is also PaPaGei's officially exported embedding. PaPaGei-S (ResNet1DMoE) and
PaPaGei-P (ResNet1D) have the same structure up to this layer and the same seeds, so
their randomly initialised o0 features are identical (largest difference 2×10⁻⁴). The
"randomly initialised ResNet" of the main analysis is therefore the same thing as C5's
random initialisation at o0. `paper_numbers.py` asserts this.

The protocol made o1 the primary layer, which is not the layer the main analysis used.
This inconsistency was not noticed when the protocol was written; the decisions still
use o1, and the paper's Fig. 2 shows both layers side by side.

**Results**

The complete numbers are in [c5_metrics.csv](c5_metrics.csv) and
[c5_comparisons.json](c5_comparisons.json). The table below is MAE with covariates,
averaged over the 3 seeds.

| Encoder | o1 MAE | o1 R² | o0 MAE | o0 R² |
|---|---|---|---|---|
| Randomly initialised | 8.99 ± 0.23 | 0.28 | 8.42 ± 0.17 | 0.41 |
| PPG-pretrained | 8.68 ± 1.19 | −2.14 | **7.44 ± 0.14** | **0.53** |
| ABP-pretrained | 8.12 ± 0.20 | 0.31 | 7.93 ± 0.14 | 0.47 |
| Mean beat (reference) | 7.77 ± 0.17 | 0.50 | same | same |

| Comparison (all with covariates) | o1 (primary) | o0 (secondary) |
|---|---|---|
| ABP − random init (**C5a**) | **−0.87 [−1.48, −0.21], holds** | −0.49 [−0.97, +0.02] |
| ABP − PPG-pretrained (**C5b**) | −0.55 [−1.89, +0.49], fails | +0.49 [+0.10, +0.87] |
| ABP − mean beat (**C5c**) | +0.35 [−0.31, +1.05], fails | +0.16 [−0.38, +0.69] |
| PPG − random init | −0.31 [−1.44, +1.07] | −0.97 [−1.49, −0.46] |
| PPG − mean beat (descriptive) | +0.90 [−0.22, +2.31] | −0.33 [−0.89, +0.24] |
| Random init − mean beat (descriptive) | +1.21 [+0.48, +1.92] | +0.64 [−0.03, +1.27] |
| ABP − covariates only | −0.99 [−1.88, −0.06] | −1.18 [−1.96, −0.38] |

**Why PPG's o1 is unstable (post-hoc diagnostic, done after the results were seen;
it affects no decision)**

The script is [c5_diag.py](../../pulse_va/c5_diag.py) and its output is in
[c5_diag.json](c5_diag.json).

- Some o1 channels are 0 after the ReLU for almost everyone, and non-zero for only 1–5
  people:
  - PPG-pretrained: 7–12 such channels;
  - randomly initialised: 10–12;
  - ABP-pretrained: 0–2.
- In 5 of the 9 runs, the worst subject's error exceeds 70 years: ABP seed 1 reaches 123
  years; the three PPG seeds reach 334, 167 and 105 years; random initialisation seed 1
  reaches 78 years.
- In each of those 5 runs, the channel with the largest z-value for the worst subject is
  non-zero for only 2–5 people.
- The o0 layer has no such channels; across every run its worst single-subject error is
  34 years.

**How this is written up**

The protocol set out only three cases in advance:
- C5c holds;
- only C5a and C5b hold;
- none holds.

What happened is "only C5a holds", which is not among them, so the paper reports the
three items one by one as they came out: pressure-wave pretraining beat random
initialisation, but it did not beat PPG pretraining and it did not beat the mean beat.

On the secondary layer C5a's advantage shrinks and the interval touches 0, and PPG
pretraining is in fact better than pressure-wave pretraining. The paper's conclusion is
that pretraining on the same physical quantity as the pulse-diagnosis device (arterial
pressure) was not better than pretraining on PPG, and that no neural network beat the
mean beat.

One more note: the graphical abstract's headline claim was written before the results
came in, and for "C5a alone holds" it originally read "Pretraining beat random weights,
but not the mean beat". But PPG pretraining did not beat random initialisation either,
so it was changed to "Pressure pretraining beat random weights, not PPG pretraining or
the mean beat". The branch the result fell into did not change; only the wording became
more precise.

## Post-hoc sensitivity analyses (protocol amendment 6)

Added on 2026-12-08 after the internal pre-submission review
([pulse_embc_paper/review/](../../../pulse_embc_paper/review/)). What was to be run was
written into the protocol before running it, but every C1–C5 result had already been
seen, so all of this is post hoc and changes no decision. The scripts are
[sensitivity.py](../../pulse_va/sensitivity.py) (S1, S2, S4, S5) and
[leakage_cov.py](../../pulse_va/leakage_cov.py) (S3); the outputs are in
[sens_metrics.csv](sens_metrics.csv), [sens_comparisons.json](sens_comparisons.json),
[leakage_cov.csv](leakage_cov.csv) and
[leakage_cov_summary.json](leakage_cov_summary.json).

**S1 heart rate.** The data carry no cuff heart rate, so heart rate is taken from the
pulse itself (the median beat period, converted at 200 Hz).

| Comparison | MAE difference (years) | 95% interval |
|---|---|---|
| Mean beat+covariates − covariates (the original C1) | −1.34 | [−2.11, −0.59] |
| Mean beat+covariates+heart rate − covariates+heart rate | −1.39 | [−2.16, −0.62] |
| Mean beat (heart-rate column removed)+covariates − covariates | −1.27 | [−2.03, −0.49] |
| Covariates+heart rate − covariates | +0.05 | [+0.03, +0.07] |

Heart rate is almost unrelated to age here (r = −0.08, R² −0.01 on its own). The
condition written into the protocol (the second row's upper bound < 0) holds, so the
paper writes "beyond BP, BMI, sex and heart rate".

**S2 robust read-out.** Three changes applied together, all decided inside the training
fold: covariates fitted by unpenalised least squares with the representation fitting the
residual by ridge; features non-zero for fewer than 5% of the people in the training
fold dropped; predictions clipped to the training fold's age range.

| Comparison (all with covariates) | Original read-out | Robust read-out | Decision |
|---|---|---|---|
| C1 mean beat − covariates | −1.34 [−2.11, −0.59] | −1.63 [−2.20, −1.03] | holds, unchanged |
| C2a PaPaGei-S − random init | +0.24 [−0.31, +0.83] | +0.24 [−0.10, +0.62] | fails, unchanged |
| C2b PaPaGei-S − mean beat | +0.88 [+0.13, +1.62] | +0.58 [+0.14, +1.03] | fails, unchanged |
| C5a ABP-pretrained − random init (o1) | −0.87 [−1.48, −0.21] | −0.40 [−0.77, −0.04] | holds, unchanged |
| C5b ABP − PPG-pretrained (o1) | −0.55 [−1.89, +0.49] | +0.06 [−0.18, +0.30] | fails, unchanged |
| C5c ABP-pretrained − mean beat (o1) | +0.35 [−0.31, +1.05] | −0.05 [−0.34, +0.23] | fails, unchanged |

- Under the robust read-out, covariates alone give MAE 9.07 and the mean beat with
  covariates 7.44 (R² 0.52).
- PPG-pretrained o1 goes from R² −2.14 back to 0.54, and the handcrafted features with
  covariates from −0.07 back to 0.48. Both negative R² values were artefacts of the
  read-out.
- C5a still holds, but its gap shrinks from 0.87 to 0.40 years. Part of the original gap
  came from those near-all-zero channels in the randomly initialised o1.
- No encoder clearly beat the mean beat. The lowest interval lower bound against the
  mean beat is −0.44 (PPG-pretrained o0, −0.17 [−0.44, +0.12]); MOMENT is
  −0.10 [−0.43, +0.22].
- On o0, ABP pretraining is worse than PPG pretraining by +0.34 [+0.08, +0.59], the same
  direction as under the original read-out.

**S3 the authors' pipeline with SBP and sex only.** The same random forest as C3, with X
keeping only SBP and sex and the 15 cycle features removed.

| Data | Split | MAE | R² |
|---|---|---|---|
| 226 people | Cycle-level 70/30, 20 times | 7.76 ± 0.26 | 0.37 ± 0.04 |
| 226 people | By subject 70/30, 20 times | 10.94 ± 0.66 | −0.17 ± 0.18 |
| 223 people | Cycle-level 70/30, 20 times | 7.68 ± 0.28 | 0.38 ± 0.03 |
| 223 people | By subject 70/30, 20 times | 11.19 ± 1.19 | −0.18 ± 0.22 |

SBP and sex are identical across all of one person's cycles. Under a cycle-level split
the random forest can recognise which person a test cycle belongs to from those values
alone, which is why it reaches R² 0.37 without looking at the waveform at all. A
substantial part of the authors' pipeline's R² 0.65 is this recognition of people, not
waveform information. This is the content of Fig. 3b.

**S4 waveform alone (no covariates) against the mean beat.**

| Representation − mean beat | MAE difference (years) | 95% interval |
|---|---|---|
| MOMENT | −0.70 | [−1.28, −0.17] |
| Mantis | −0.50 | [−1.17, +0.12] |
| Chronos | −0.30 | [−0.85, +0.24] |
| Handcrafted features | −0.18 | [−0.75, +0.38] |
| Randomly initialised ResNet | +0.23 | [−0.38, +0.78] |
| PaPaGei-P | +0.61 | [+0.03, +1.22] |
| PaPaGei-S | +0.82 | [+0.03, +1.62] |

Without covariates MOMENT beats the mean beat; with them the two tie
(−0.27 [−0.91, +0.36]). So what MOMENT picks up overlaps with the covariates.

**S5 per-seed point differences for C5** (with covariates, original read-out).

| Comparison | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| o1: ABP − random init | −0.93 | −0.55 | −1.12 |
| o1: ABP − PPG-pretrained | −1.22 | +0.15 | −0.60 |
| o0: ABP − PPG-pretrained | +0.31 | +0.64 | +0.51 |

C5a points the same way in all three seeds. On o1 the direction of ABP against PPG flips
with the seed; on o0 all three seeds favour PPG pretraining.

## Each encoder against its own random weights (protocol amendment 7)

Added on 2026-12-09 while redrawing Fig. 2. Every result had already been seen, so this
is descriptive post-hoc work: no thresholds, no decision changed.

- **Method:** MOMENT-1-large, Mantis-8M and Chronos-Bolt-base are built from the same
  configuration files as the released weights but without loading them, so every
  parameter keeps its own architecture's initialisation, with seeds 0, 1 and 2. The
  input and the way it is cropped are identical to `embed.py`. The script
  [embed_random_fm.py](../../pulse_va/embed_random_fm.py) checks that the random
  versions' parameter names and shapes match the released versions exactly.
- **PaPaGei-P:** its random-weight version and the main analysis's random ResNet are the
  same set of embeddings (verified in amendment 5), so they are compared directly.
- **Evaluation:** [random_fm_eval.py](../../pulse_va/random_fm_eval.py), identical to the
  main analysis. The outputs are in [random_fm_metrics.csv](random_fm_metrics.csv) and
  [random_fm_comparisons.json](random_fm_comparisons.json).

| Released weights − random weights (with covariates) | MAE difference (years) | 95% interval | Random weights + covariates, MAE |
|---|---|---|---|
| MOMENT-1-large | −0.85 | [−1.54, −0.22] | 8.36 |
| Mantis-8M | +0.14 | [−0.29, +0.53] | 7.37 |
| Chronos-Bolt-base | +0.11 | [−0.58, +0.79] | 7.77 |
| PaPaGei-P | +0.39 | [−0.24, +0.99] | 8.42 |
| PaPaGei-S (C2a, already present) | +0.24 | [−0.31, +0.83] | 8.42 |

- Only MOMENT's pretraining is better than its own random weights; without covariates
  the gap is larger, −1.45 [−2.16, −0.77].
- The random-weight Mantis with covariates gives 7.37 years, lower than the released
  Mantis (7.51). Against the mean beat it is −0.40 [−0.96, +0.13], an interval crossing
  0.
- So the finding that "the general models tie with the mean beat" cannot be traced to
  pretraining, at least for Mantis and Chronos; the architecture plus ridge gets there
  on its own.

## Limitations

- A single channel, with the position (cun, guan, chi) and the hold-down pressure (fu,
  zhong, chen) unknown; the sampling rate is inferred and should be confirmed with the
  original authors.
- The sample skews young (median 35 years among the 223 people, range 20–69) and comes
  entirely from Hunan; there is no medical history.
- Only the 226-subject CC BY 4.0 version is used. The 472-subject three-hospital
  release has inconsistent licence information (see the data audit) and the authors
  should be asked before it is used.
- One recording of about 10 seconds per person; no hospital-site labels.
- The foundation models are used only as frozen embeddings with ridge, without
  fine-tuning.
- The pilot was run before the protocol was written; C4 was designed after C2 was seen;
  C5 after C1–C4; the sensitivity analyses after every result. C5's pretraining uses a
  single untuned configuration.
- C5's primary feature layer (o1) is not the layer the main analysis used for the public
  models (o0); see the C5 section.
- The pretraining used invasive arterial catheter pressure, which is not the same kind of
  measurement as a contact sensor at the wrist.

## Status of the EMBC submission (2026-12-08)

- The manuscript is at [pulse_embc_paper/main.pdf](../../../pulse_embc_paper/main.pdf):
  4 pages of body text, with page 5 holding references only (20 of them); no Type 3
  fonts. The deadline is 2027-01-24 (AoE).
- The four pre-submission reviews and their summary are in
  [pulse_embc_paper/review/](../../../pulse_embc_paper/review/) (`SUMMARY_zh.md` is the
  Chinese summary). The category-A errors have been fixed, and the category-B analyses
  are amendment 6 above.
- **The code and the protocol are public** (created 2026-12-17):
  <https://github.com/ChiShengChen/tcm-pulse-age>, which is the URL given in the paper's
  Acknowledgment. It holds every script in `experiments/pulse_va/`, the protocol and its
  amendments (Chinese and English), this README (Chinese and English), and the plotting
  scripts for the paper's three figures and for the graphical abstract. The datasets, the
  `.npz` embeddings, the manuscript itself and the pre-submission reviews are not
  included; the code is MIT and the documents are CC BY 4.0, and files derived from
  PulseDB cannot be included because of its CC BY-NC-SA licence.
- `\pending` slots still left to the authors (updated 2026-12-17): only "rewrote and
  verified" in the AI disclosure, which cannot be filled until the authors have actually
  rewritten the text. The authors and affiliations were filled on 2026-12-09; the code
  repository URL was filled on 2026-12-17 as the public repository above; the model used
  for the Codex illustration was filled on 2026-12-17 as GPT-6 Sol.
- EMBC's AI policy does not allow any section to be produced entirely by an LLM, so the
  authors must rewrite the text themselves; a draft disclosure is already in the
  Acknowledgment.
- **Checked on 2026-12-07: PaPaGei's own age evaluation.** The original paper runs age
  regression on three pretraining datasets (VitalDB, MESA, MIMIC-III), with a
  subject-level split and a ridge linear probe as the read-out, exactly as here. Its
  reported MAE is inconsistent with itself: 7.78 years in the main text, 8.78
  [8.47–8.09] in appendix table 16. The original paper does not compare age against a
  "randomly initialised same architecture" or against "covariates only".

## Reproducing

Run from `experiments/pulse_va/`, with physio-scale's venv
(`/home/meow/projects/physio-scale/work/venv/bin/python`, written `$PY` below). The
PaPaGei code and weights are in `/media/meow/Data_B/eeg_fm_survey_cache/papagei/`
(Zenodo 13983110, MD5 verified). **These paths are the original authors' mount points;
change them to your own.**

```bash
$PY data.py --out ../results/pulse_va                                   # audit + preprocessing, seconds
HF_HUB_OFFLINE=1 gq run --cpu-only -c 8 -m 12 -- $PY -u embed.py --prep ../results/pulse_va/prep.npz --out ../results/pulse_va/emb.npz
gq run --cpu-only -c 4 -m 6 -- $PY -u evaluate.py --res ../results/pulse_va   # C1, C2 and the secondary analyses
gq run --cpu-only -c 4 -m 6 -- $PY -u leakage.py --res ../results/pulse_va    # C3
gq run --cpu-only -c 2 -m 6 -- $PY -u pulsedb_extract.py --out ../results/pulse_va/pulsedb_raw.npz   # reads about 15 GB from the NAS
HF_HUB_OFFLINE=1 gq run --cpu-only -c 8 -m 12 -- $PY -u pulsedb_eval.py --res ../results/pulse_va  # C4
$PY fig.py --res ../results/pulse_va
# C5: pretraining windows -> 6 pretraining runs and feature extraction (GPU, about 2 hours) -> evaluation -> post-hoc diagnostic
gq run --cpu-only -c 2 -m 8 -- $PY -u pretrain_extract.py --c4 ../results/pulse_va/pulsedb_raw.npz --out /media/meow/Data_B/eeg_fm_survey_cache/pulse_va/pretrain_windows.npz   # reads from the NAS, about 15 minutes
gq submit -g 8G -c 4 -n c5-pretrain -- $PY -u ssl_pretrain.py --windows /media/meow/Data_B/eeg_fm_survey_cache/pulse_va/pretrain_windows.npz --prep ../results/pulse_va/prep.npz --ckpt-dir /media/meow/Data_B/eeg_fm_survey_cache/pulse_va/ckpt --out ../results/pulse_va/c5_emb.npz
gq run --cpu-only -c 4 -m 6 -- $PY -u c5_eval.py --res ../results/pulse_va
gq run --cpu-only -c 4 -m 6 -- $PY -u c5_diag.py --res ../results/pulse_va
# The post-hoc sensitivity analyses of amendment 6 (every result above must exist first)
gq run --cpu-only -c 4 -m 6 -- $PY -u sensitivity.py --res ../results/pulse_va   # S1, S2, S4, S5
gq run --cpu-only -c 4 -m 6 -- $PY -u leakage_cov.py --res ../results/pulse_va   # S3
# Amendment 7: random-weight versions of the general models (CPU, about 15 minutes) -> evaluation
HF_HUB_OFFLINE=1 gq run --cpu-only -c 8 -m 12 -- $PY -u embed_random_fm.py --prep ../results/pulse_va/prep.npz --out ../results/pulse_va/emb_random_fm.npz
gq run --cpu-only -c 4 -m 6 -- $PY -u random_fm_eval.py --res ../results/pulse_va
# Graphical abstract: run export_ga_data.py then make_ga.py in pulse_embc_paper/graphical_abstract/
# Paper: in pulse_embc_paper/, run in order paper_numbers.py, fig_overview.py (Fig. 1, reads ga_data.json, so the line above must run first), fig2_forest.py (Fig. 2, forest plot: (a) minus the mean beat, (b) minus the same architecture's random weights), fig3_split.py (Fig. 3, dumbbell plot of the authors' pipeline split by person and by cycle, including SBP and sex only). The three figures share paperstyle.py (Tinos, metric-compatible with the body text's Times, embedded as TrueType). paper_numbers.py asserts that the decisions under the robust read-out match the originals
# Finally pdflatex -> bibtex -> pdflatex x2
# Overleaf: run make_overleaf.sh, which writes embc2027_overleaf.zip (main.tex, numbers.tex, refs.bib, IEEEtran.cls/.bst and the three figures) and test-compiles it once in an empty folder
```

`gq` is this workstation's job scheduler; drop that prefix to run the commands directly.

The manuscript uses the IEEE conference template (IEEEtran V1.8b in conference mode,
byte-for-byte the version on CTAN). The EMBC 2027 author guidelines link the full-paper
template to IEEE's template page and state that altering the template's margins or fonts
leads straight to desk rejection. Once the zip is uploaded to Overleaf, the `main.tex`
there becomes the master copy; if `paper_numbers.py` is rerun locally, the new
`numbers.tex` must be uploaded again.

The pilot ([`../../pulse_pilot/`](../../pulse_pilot/)) used the 471-subject
three-hospital release. It served only as exploration before the protocol was written
and does not go into the paper.
