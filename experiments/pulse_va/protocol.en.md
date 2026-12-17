# Estimating age from the radial pressure pulse: an analysis protocol fixed in advance

> **Translation.** This is an English translation of [`protocol.md`](protocol.md),
> made on 2026-12-17. The Traditional Chinese file is the document that was actually
> written and used, and it is authoritative: where the two differ, `protocol.md` wins.
> Nothing was added, dropped or softened in translation; thresholds, numbers, seeds and
> dates are as in the original.

Fixed on 2026-12-07, before any of the main analysis was run. Every later change is
appended to the "Amendment log" at the end; the original text is never edited.

## What had already been seen (stated up front)

Before this protocol was written, a pilot had already been run on the **471-subject
three-hospital release** ([`../pulse_pilot/`](../pulse_pilot/)), which contains the 226
people used here. What the pilot showed: with subject-level 5-fold cross-validation,
blood pressure + BMI + sex alone gave MAE 9.30 years, R² 0.23; the mean beat together
with those covariates gave MAE 7.88, R² 0.41; and a cycle-level 70/30 split inflated R²
from 0.18 to 0.71 in the 226-subject version. The directions of **C1 and C3 were
therefore known when this protocol was written: they are confirmations, not
predictions.** C2 (PPG foundation models) had no result of any kind at that point.

## Data

- `tcm_pulse_vascular_age` (Figshare 10.6084/m9.figshare.28287185.v1, CC BY 4.0), the
  *Scientific Data* 2025 release: 226 people, one 2001-sample radial pressure waveform
  each, plus 1,364 segmented pulse cycles.
- **The 472-subject three-hospital release is not used:** it states no licence.
- **Exclusions (main analysis n = 223):**
  - 0015797 and 0015798: their raw waveforms are identical sample for sample, but their
    ages and blood pressures differ, so there is no way to tell which record is right.
  - 0016661: the raw file (58 years, BMI 29, 140/88) and the cycle file (47 years,
    BMI 24, 117/86) disagree on the labels.
- Sensitivity analysis: all 226 people, labels taken from the raw file.

## Sampling rate

The dataset paper states a 1000 Hz device and about 30 s per recording, but does not
give the sampling rate of the released files. Each released record has 2001 samples and
the paper says it holds about 10 cycles; the median beat is 152 samples. At 1000 Hz
that is a heart rate of 395 bpm, which is impossible. The main analysis therefore
**treats the records as 200 Hz** (about 10 s, median heart rate about 79 bpm). For
PaPaGei, two further sampling-rate assumptions, 150 Hz and 250 Hz, are run as a
sensitivity analysis.

## Preprocessing

- Band-pass 0.5–12 Hz (Chebyshev type II, 4th order, zero-phase), matching PaPaGei's
  PPG preprocessing.
- Resampled to 125 Hz (main analysis: 2001 samples → 1250 samples, exactly PaPaGei's
  10-second input), then z-scored over the whole segment.
- Mean beat: peaks are found on the 200 Hz filtered signal (minimum spacing 0.33 s);
  each beat is taken from 0.25 s before to 0.55 s after its peak, min–max normalised,
  interpolated to 128 samples, and the beats are averaged. Features = the 128 samples +
  their 127 first differences + heart rate.

## Targets

- **Primary: chronological age.** The paper calls it "age", not "vascular age".
- Secondary: systolic blood pressure (SBP), with age, BMI and sex as covariates and
  without DBP. Descriptive only; no threshold is set.

## Feature sets

| Code | Contents |
|---|---|
| M0 | Median age of the training fold (no features) |
| COV | SBP, DBP, BMI, sex |
| BP | SBP, DBP |
| HC | The dataset authors' 15 handcrafted features (as defined in their `Predictive Model.py`), averaged over each person's released cycles |
| TPL | Mean beat (the 256 dimensions above) |
| PPG-S | PaPaGei-S frozen embedding (`outputs[0]`, 512-d) |
| PPG-P | PaPaGei-P frozen embedding (`outputs[0]`, 512-d) |
| RND-S | Same architecture as PaPaGei-S, randomly initialised (3 seeds, results averaged) |
| CHR / MOM / MAN | Chronos-Bolt-base, MOMENT-1-large and Mantis-8M frozen embeddings; the 125 Hz record is cut into three 512-sample crops (starting at 0, 369 and 738) and their embeddings are averaged |

Every waveform feature set (HC, TPL, PPG-\*, RND-S, CHR, MOM, MAN) is run both alone and
with the covariates ("+COV").

## Evaluation

- Subject-level 5-fold cross-validation, stratified by age quintile, repeated 10 times
  (seeds 0–9).
- Read-out: ridge on standardised features, with α chosen by `RidgeCV` inside the
  training fold (leave-one-out, α over 10^[-2, 5] at 36 points).
- Metrics: MAE (primary) and R² (uncorrected). The main analysis applies **no**
  age-bias correction.
- Paired comparisons: each person's absolute error is first averaged over the 10
  repeats; the two methods are then subtracted and the difference is bootstrapped over
  subjects 2,000 times, reporting a 95% interval.

## Decisions (the thresholds are fixed here)

- **C1 — the waveform contributes beyond the covariates:** for TPL+COV versus COV, the
  upper bound of the 95% interval on the MAE difference is < 0.
- **C2 — PPG pretraining transfers to pressure waves.** Both parts must hold:
  - (a) PPG-S+COV better than RND-S+COV (upper bound of the 95% interval < 0);
  - (b) PPG-S+COV better than TPL+COV by at least 0.3 years, with the upper bound of the 95% interval < 0.
  - If only (a) holds, this is written as "the pretrained representation is better than
    random features, but did not beat the simple mean beat". If neither holds, it is
    reported as a negative result, as it stands.
- **C3 — cycle-level splitting inflates the score:** the dataset authors' own pipeline
  (their 15 handcrafted features + SBP + sex, `RandomForest(100, max_depth 25,
  random_state 42)`, cycle-level `train_test_split(test_size=0.3, random_state=42)`) is
  compared with the same pipeline split by subject instead (`GroupShuffleSplit` 70/30,
  20 times). Descriptive; no threshold. Reported both for all 226 people (the authors'
  own data) and for 223.
- Secondary descriptive analyses: age-bias correction (y − b)/a, fitted once on the
  training fold (out-of-fold predictions) and once on the test fold (the approach taken
  by Frontiers 2026); the Chronos, MOMENT and Mantis results; the SBP task; and
  PaPaGei's sampling-rate sensitivity.

## Amendment log

**1. (2026-12-07, while computing the embeddings)** The released `papagei_p.pt` holds
only the `dense` head and no projection head, so PaPaGei-P is built as
`ResNet1D(use_projection=False)`; the output is taken at `outputs[0]` as the protocol
specifies.

**2. (2026-12-07, added after the C1–C3 results were seen)** Both parts of C2 fail:
PaPaGei-S did not beat the randomly initialised version of its own architecture, and it
also lost to the mean beat. There are two possible readings — either what PaPaGei
learned does not apply to pressure waves, or this pipeline cannot extract PaPaGei's
benefit at all. C4 is added to separate them. **C4 was designed after C2 was seen, and
the write-up must say so.**

- **Data:** the VitalDB part of PulseDB v2.0 (CC BY-NC-SA 4.0). The same 10-second
  window carries both a fingertip PPG and a radial arterial catheter pressure (ABP)
  signal, at 125 Hz.
- **Sampling:** 300 people drawn at random with seed 20261207 from the 2,938 subject
  files. For each, the middle window among those with `IncludeFlag = 1`.
- **Signals:** `PPG_Raw` and `ABP_Raw`, preprocessed exactly as in the main analysis
  (band-pass 0.5–12 Hz, z-score; the mean beat by the same rules, at 125 Hz).
- **Covariates:** that segment's SBP and DBP (computed from the ABP trace), BMI and sex.
  The target is age.
- **Feature sets:** TPL, PPG-S, RND-S (3 seeds), CHR, MOM and MAN, each alone and +COV;
  the two signals are run separately. Evaluation as in the main analysis.
- **C4 decision:** if, on PPG, the MAE difference between PPG-S+COV and RND-S+COV has an
  upper bound of the 95% interval < 0, the positive control passes. Only then is the
  same comparison on ABP interpreted. If it does not pass, that means the pipeline
  cannot extract PaPaGei's benefit, and C2's negative result cannot be attributed to the
  type of signal.
- **Known limitations:** PaPaGei's pretraining data includes VitalDB PPG, so the PPG
  side is in-domain for it and may even share patients. The ABP and PPG signals come
  from the same people over the same period, so the only difference between them is the
  type of signal.

**3. (2026-12-07, added after C1–C4 were seen, and fixed before any pretraining was
run)** C5: pretraining in the pressure-wave domain. C4 did not pass, which leaves the
question of whether pretraining or signal type is what matters. The same method and the
same windows are used to pretrain separately on radial arterial catheter pressure (ABP)
and on fingertip PPG, with everything else held identical.

- **Pretraining data:** the VitalDB part of PulseDB v2.0. After excluding the 300 people
  used in C4, 1,000 people are drawn at random with seed 20261208; for each, up to 40
  evenly spaced windows among those with `IncludeFlag = 1`. The ABP and PPG signals are
  taken from the same windows. Preprocessing as in the main analysis (band-pass
  0.5–12 Hz, z-score, 125 Hz, 10 s). No labels are used.
- **Architecture:** PaPaGei-P's ResNet1D (base_filters 32, 18 blocks, 512-d, kernel 3,
  stride 2), about 5M parameters.
- **Objective:** NT-Xent contrastive learning (temperature 0.1); the positives are two
  different windows from the same person, that is, PaPaGei-P's same-patient positive
  pairs. Each window is additionally augmented: a random 8-second crop, amplitude
  scaling 0.8–1.2, and Gaussian noise with σ 0.05.
- **Training:** batches of 256 people (512 windows), 4,000 steps, AdamW (learning rate
  1e-3, weight decay 1e-4), cosine decay after 200 warm-up steps, bf16. Seeds 0, 1 and
  2, three runs for each of the two signals, six in total.
- **No tuning:** the hyperparameters above are fixed here, and nothing is tuned on the
  Hunan data. During pretraining, the only thing watched is top-1 same-person window
  matching on a held-out 10% of the PulseDB subjects, as a check that training has not
  broken; it is not used for early stopping or model selection.
- **Embeddings:** the primary features are the pooled backbone features (`outputs[1]`,
  512-d); `outputs[0]` is reported as secondary. The randomly initialised version of the
  same architecture (seeds 0, 1, 2) is also taken at `outputs[1]` as the control. The
  Hunan input is the same as for PaPaGei (200 Hz → 125 Hz, whole-segment z-score).
  Evaluation as in the main analysis, averaging the three seeds.
- **C5 decisions** (n = 223, age, all with covariates):
  - **C5a — pretraining helps:** ABP-pretrained versus the randomly initialised same
    architecture, upper bound of the 95% interval < 0.
  - **C5b — the matched signal type is better:** ABP-pretrained versus PPG-pretrained,
    upper bound of the 95% interval < 0.
  - **C5c — it beats the mean beat:** ABP-pretrained versus the mean beat, MAE
    difference ≤ −0.5 years and upper bound of the 95% interval < 0.
  - How each outcome is to be written: only if C5c holds is the pretraining written up
    as a methodological contribution; if only C5a and C5b hold, it is written as
    "pretraining with the matched signal type is better, but did not beat the simple
    model"; if none holds, it is written as "even pretraining on the same physical
    quantity does not help".

**4. (2026-12-07, before any C5 result existed)** Three descriptive comparisons are
added for the paper's Fig. 2. They set no thresholds and affect none of the C1–C5
decisions: randomly initialised ResNet+COV versus mean beat+COV (main analysis,
`evaluate.py`), PPG-pretrained+COV versus mean beat+COV, and randomly initialised same
architecture+COV versus mean beat+COV (`c5_eval.py`). After the main analysis was
rerun, every pre-existing comparison and decision matched exactly (the bootstrap seed is
fixed).

**5. (2026-12-07, after the C5 results; recorded post hoc, changing no decision)**

- C5 decision: **C5a holds; C5b and C5c do not.** This combination is not one of the
  three cases set out in amendment 3, so the paper reports the three items one by one as
  they came out.
- The PPG-pretrained `o1` features are unstable (R² −2.14). A post-hoc diagnostic
  `c5_diag.py` was added for this. It only describes the cause; it does not change the
  read-out and recomputes no decision. The cause is a handful of pooled channels that
  are non-zero for only 1–5 people, which gives a single subject an error of up to 334
  years.
- While writing the results README it emerged that the main analysis read the public
  PaPaGei models and their randomly initialised control at `outputs[0]`, whereas
  amendment 3 had made `outputs[1]` C5's primary layer. The `outputs[0]` features of the
  two random initialisations are identical (same seeds, same structure). The decisions
  stay on `outputs[1]`; the paper shows both layers side by side and notes that
  `outputs[0]` is the layer shared with the public models.

**6. (2026-12-08, added after the internal pre-submission review; every C1–C5 result had
already been seen, so everything below is post hoc and changes no decision)** The
reviews are in `pulse_embc_paper/review/`. What follows was written before it was run,
and the paper labels all of it as post hoc:

- **S1 heart rate.** Heart rate is taken from the pulse itself (the median beat period,
  converted at the inferred 200 Hz). The data carry no cuff heart rate, so this stands
  in for the pulse rate a cuff would report. Two parts: (a) the covariates become BP,
  BMI, sex and heart rate, comparing mean beat+covariates+heart rate against
  covariates+heart rate; (b) the mean beat with its heart-rate column removed (255
  dimensions) + covariates, against covariates. No threshold is set; only if (a)'s upper
  bound is < 0 does the paper write "beyond BP, BMI, sex and heart rate", otherwise it
  is reworded.
- **S2 robust read-out.** Every representation row (alone and with covariates; the main
  analysis's tpl, hc, chr, mom, man, ppg_s, ppg_p and rnd_s, plus all 18 C5 embeddings)
  is rerun with a different read-out. Three changes are applied together, all decided
  inside the training fold:
  1. drop features that are non-zero (|x| > 1e-6) for fewer than 5% of the people in the
     training fold, or that have zero variance;
  2. where there are covariates, leave the covariates unpenalised: first fit
     age ~ covariates by least squares in the training fold, then fit the residual with
     the representation using the original `RidgeCV` (same alphas, standardised), and
     add the two predictions. With covariates alone this is just least squares;
  3. clip predictions to the minimum and maximum age of the training fold.

  The folds, the number of repeats and the bootstrap seeds are unchanged. The median
  absolute error is also reported. The C1, C2a, C2b, C5a, C5b and C5c comparisons are
  recomputed with this read-out; the decisions still follow the original protocol, and
  **if any of them flips, the paper must say so (including in the abstract).**
- **S3 the authors' pipeline with covariates only.** The same random forest as C3, but X
  keeps only the SBP and sex columns of the authors' X (dropping the 15 cycle features),
  split by cycle and by subject 20 times each, for both 223 and 226 people.
- **S4 waveform-alone paired intervals.** Each representation alone against the mean
  beat alone (chr, mom, man, ppg_s, ppg_p, rnd_s, hc), using the existing subject errors
  and the same bootstrap.
- **S5 numbers already computed but not yet in the paper:** C3's 223-person version
  (which protocol C3 required anyway), PaPaGei's sampling-rate sensitivity (150 and
  250 Hz), the mean beat's interval on PulseDB, and C5's per-seed point differences.
- **C4's write-up changes.** In C4's data the covariates reach R² 0.10 and the mean beat
  adds nothing, so there is no detectable age signal and it cannot serve as a positive
  control. The paper renames it an "uninformative control" and deletes the sentence that
  inferred from it that "C2 cannot be attributed to signal type". C4 is not redesigned.
- **The pilot analysis.** The "what had already been seen" section at the top of this
  protocol must be disclosed in the paper's Methods, and the abstract no longer says
  "protocol fixed before analysis".

**Results of amendment 6 (2026-12-08, recorded after running; no decision changed).**
The numbers are in `results/pulse_va/sens_comparisons.json` and
`leakage_cov_summary.json`, with full tables in the results README.

- **S1:** mean beat+covariates+heart rate against covariates+heart rate is
  −1.39 [−2.16, −0.62]; the upper bound is < 0, so the paper writes "beyond BP, BMI, sex
  and heart rate". Removing the heart-rate column gives −1.27 [−2.03, −0.49]. Heart rate
  against age is r = −0.08.
- **S2:** under the robust read-out, C1 holds, C2a fails, C2b fails, C5a holds, C5b
  fails and C5c fails — all six identical to the original decisions, and
  `paper_numbers.py` asserts this. C5a's gap shrinks from −0.87 to −0.40 [−0.77, −0.04].
- **S3:** with SBP and sex only, the 226-person cycle-level split gives R² 0.37 ± 0.04
  and the subject-level split −0.17 ± 0.18; for 223 people, 0.38 and −0.18.
- **S4:** without covariates, MOMENT against the mean beat is −0.70 [−1.28, −0.17];
  PaPaGei-S is +0.82 [+0.03, +1.62] and PaPaGei-P +0.61 [+0.03, +1.22].
- **S5:** C5a points the same way in all three seeds (−0.93, −0.55, −1.12); on `o1` the
  direction of ABP against PPG flips with the seed.
- While writing the Methods, C5's data split was confirmed from the training logs: 900
  of the 1,000 people for training and 100 held out (matching the "10%" of amendment 3),
  with 31,729 training windows.

**7. (2026-12-09, added while redrawing the paper's Fig. 2; every result had already
been seen, so this is descriptive post-hoc work that sets no thresholds and changes no
decision)** The redrawn Fig. 2(b) shows "encoder minus the same architecture with random
weights", a control that previously existed only for PaPaGei-S (C2a) and for C5. To give
every encoder one:

- **PaPaGei-P minus random weights.** PaPaGei-P (ResNet1D) and PaPaGei-S (ResNet1DMoE)
  have the same structure up to `outputs[0]` and the same seeds, and their random-weight
  `outputs[0]` features are identical (checked in amendment 5), so the main analysis's
  `rnd_s` (3 seeds) is used directly.
- **Random-weight versions of MOMENT-1-large, Mantis-8M and Chronos-Bolt-base.** Each
  model is built from the same configuration file as the released weights but without
  loading them, so every parameter keeps its own architecture's initialisation (MOMENT:
  construct `MOMENTPipeline`, with the T5 encoder going through the Hugging Face
  initialiser; Chronos-Bolt: construct `ChronosBoltModelForForecasting`, going through
  Hugging Face's `post_init`/`_init_weights`; Mantis: construct `Mantis8M` without
  calling `from_pretrained`, that is, PyTorch's default initialisation).
  `torch.manual_seed` is set before construction, with seeds 0, 1 and 2. The input, the
  three 512-sample crops, the z-scoring and the averaging over crops are all identical to
  `embed.py`.
- **Evaluation:** as in the main analysis (subject-level 5-fold stratified by age
  quintile, 10 repeats, ridge), once alone and once with covariates; each seed is
  evaluated separately and the subject errors are averaged (as for `rnd_s`). The
  comparisons are X+COV minus random X+COV, X minus random X (X being MOMENT, Mantis,
  Chronos or PaPaGei-P), and random X+COV minus mean beat+COV; the bootstrap is the same
  as the main analysis (2,000 resamples, seed 0). 223 people are primary, 226 are
  computed as well.
- Used only for Fig. 2(b) and the description in the text. Scripts:
  `embed_random_fm.py` (embeddings) and `random_fm_eval.py` (evaluation).

**Results of amendment 7 (2026-12-09, recorded after running; descriptive, no decision
changed).** The numbers are in `results/pulse_va/random_fm_comparisons.json` and
`random_fm_metrics.csv`. The parameter names and shapes of the random-weight models
match the released versions (for Mantis, only two fixed scale constants also share their
values), and the embeddings have no constant dimensions. With covariates, 223 people:

- Released weights minus random weights: MOMENT −0.85 [−1.54, −0.22]; Mantis
  +0.14 [−0.29, +0.53]; Chronos-Bolt +0.11 [−0.58, +0.79]; PaPaGei-P
  +0.39 [−0.24, +0.99]. **Only MOMENT's pretraining helps** (alone:
  −1.45 [−2.16, −0.77]).
- MAE of the random-weight versions with covariates: MOMENT 8.36, Mantis 7.37, Chronos
  7.77. Random Mantis against the mean beat is −0.40 [−0.96, +0.13].
