"""Quick pilot on the public Hunan radial-tonometry data (472 subjects, 2 s at 1 kHz).

Questions:
  1. How much of age is predictable from cuff BP + BMI + sex alone (no waveform)?
  2. How much does the waveform add, with subject-level CV?
  3. How much does a cycle-level random split inflate the score (published protocol)?
  4. How much does fitting the age-bias correction on test labels inflate MAE?
"""
import json, sys, hashlib, collections, time
T0 = time.time()
import numpy as np
from scipy.signal import find_peaks, butter, sosfiltfilt
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, GroupKFold, train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

B = '/mnt/nas_eeg/EEG-FM-Bench/downloads/physiology'
raw = json.load(open(f'{B}/tcm_pulse_wave_hunan/files/Original_DataSet.json'))
post226 = json.load(open(f'{B}/tcm_pulse_vascular_age/files/Post-Processing_DataSet.json'))
postH = json.load(open(f'{B}/tcm_pulse_wave_hunan/files/Figshare/Post-Processing_DataSet.json'))

# ---- data audit -------------------------------------------------------------
h = collections.defaultdict(list)
for r in raw:
    h[hashlib.md5(json.dumps(r['signal']).encode()).hexdigest()].append(r['signal_id'])
dups = [v for v in h.values() if len(v) > 1]
print('raw subjects', len(raw), 'duplicate-signal groups', dups)
for g in dups:
    for r in raw:
        if r['signal_id'] in g:
            print('   ', r['signal_id'], {k: r[k] for k in ('age', 'Sex', 'BMI', 'SBP', 'DBP')})
drop = {g[1] for g in dups}  # keep the first of each duplicate group
raw = [r for r in raw if r['signal_id'] not in drop]

# ---- waveform features from the 2-s raw signal ------------------------------
FS = 200  # inferred: ~10 cycles in 2001 samples; the paper's 1000 Hz is the device rate
sos = butter(3, [0.5, 30], btype='band', fs=FS, output='sos')
NB = 128


def beat_template(sig):
    x = np.asarray(sig, float)
    x = sosfiltfilt(sos, x - x.mean())
    x = (x - x.mean()) / (x.std() + 1e-12)
    pk, _ = find_peaks(x, distance=int(0.33 * FS), prominence=0.5)
    beats, ibis = [], np.diff(pk) / FS
    for p in pk:
        a, b = p - int(0.25 * FS), p + int(0.55 * FS)
        if a < 0 or b > len(x):
            continue
        seg = x[a:b]
        seg = (seg - seg.min()) / (seg.max() - seg.min() + 1e-12)
        beats.append(np.interp(np.linspace(0, len(seg) - 1, NB), np.arange(len(seg)), seg))
    if not beats:
        return None, None, len(pk)
    hr = 60 / ibis.mean() if len(ibis) else np.nan
    return np.mean(beats, 0), hr, len(pk)


W, HR, keep, npk = [], [], [], []
for r in raw:
    t, hr, n = beat_template(r['signal'])
    npk.append(n)
    if t is None:
        continue
    W.append(t); HR.append(hr); keep.append(r)
W = np.array(W); HR = np.array(HR)
print('peaks per 2-s record', collections.Counter(npk).most_common(), '| usable', len(keep), 'of', len(raw))
age = np.array([r['age'] for r in keep], float)
cov = np.array([[r['SBP'], r['DBP'], r['BMI'], r['Sex'] == 'Male'] for r in keep], float)
hr_ok = ~np.isnan(HR)
HRf = np.where(hr_ok, HR, np.nanmedian(HR))
dW = np.diff(W, axis=1) * NB
wave = np.hstack([W, dW, HRf[:, None]])
print(f'age mean {age.mean():.1f} sd {age.std():.1f} median {np.median(age):.0f}; HR available {hr_ok.sum()}')


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))


def cv_eval(X, y, reps=5, correct=None):
    maes, r2s = [], []
    for rep in range(reps):
        pred = np.zeros_like(y)
        trainfit = []
        for tr, te in KFold(5, shuffle=True, random_state=rep).split(X):
            if isinstance(X, str):
                pred[te] = np.median(y[tr]); continue
            m = ridge().fit(X[tr], y[tr])
            p = m.predict(X[te])
            if correct == 'test':      # Frontiers protocol: y_pred = a*age + b fitted on the test fold
                a, b = np.polyfit(y[te], p, 1); p = (p - b) / a
            elif correct == 'train':   # same correction, fitted on out-of-fold train predictions
                ptr = np.zeros(len(tr))
                for tr2, va2 in KFold(5, shuffle=True, random_state=99).split(tr):
                    ptr[va2] = ridge().fit(X[tr][tr2], y[tr][tr2]).predict(X[tr][va2])
                a, b = np.polyfit(y[tr], ptr, 1); p = (p - b) / a
            pred[te] = p
        maes.append(mean_absolute_error(y, pred)); r2s.append(r2_score(y, pred))
    return np.mean(maes), np.std(maes), np.mean(r2s)


def cv_eval_median(y, reps=5):
    maes, r2s = [], []
    for rep in range(reps):
        pred = np.zeros_like(y)
        for tr, te in KFold(5, shuffle=True, random_state=rep).split(y):
            pred[te] = np.median(y[tr])
        maes.append(mean_absolute_error(y, pred)); r2s.append(r2_score(y, pred))
    return np.mean(maes), np.std(maes), np.mean(r2s)


print('\n== Age, subject-level 5-fold x5, n =', len(age))
rows = [('median of train ages', 'none'), ('BP+BMI+sex only', cov), ('BP only', cov[:, :2]),
        ('waveform only', wave), ('waveform + sex', np.hstack([wave, cov[:, 3:]])),
        ('waveform + BP+BMI+sex', np.hstack([wave, cov]))]
for name, X in rows:
    m, s, r2 = cv_eval_median(age) if isinstance(X, str) else cv_eval(X, age)
    print(f'  {name:26s} MAE {m:5.2f} ± {s:.2f}  R2 {r2:5.3f}   [{time.time()-T0:.0f}s]', flush=True)
for name, X in [('BP+BMI+sex only', cov), ('waveform + BP+BMI+sex', np.hstack([wave, cov]))]:
    for c in ('train', 'test'):
        m, s, r2 = cv_eval(X, age, correct=c)
        print(f'  {name:26s} bias-corr fit on {c:5s}: MAE {m:5.2f}  R2 {r2:5.3f}')

# ---- cycle-level vs subject-level split on the released cycles --------------
for tag, data in [('226 release (1364 cycles)', post226), ('477 release (2365 rows)', postH)]:
    X = np.array([np.interp(np.linspace(0, len(d['signal_Normalized']) - 1, NB),
                            np.arange(len(d['signal_Normalized'])), d['signal_Normalized']) for d in data])
    C = np.array([[d['SBP'], d['DBP'], d['BMI'], d['Sex'] == 'Male'] for d in data], float)
    y = np.array([d['age'] for d in data], float)
    g = np.array([d['signal_id'].split('_')[0] for d in data])
    print(f'\n== {tag}: {len(set(g))} subjects; RandomForest(100), waveform + BP+BMI+sex')
    XX = np.hstack([X, C])
    res = {}
    for split in ('cycle-level 70/30 (authors)', 'subject-level 5-fold'):
        maes, r2s = [], []
        for rep in range(3):
            if split.startswith('cycle'):
                tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=rep)
                folds = [(tr, te)]
            else:
                subj = np.unique(g); fold_of = dict(zip(np.random.default_rng(rep).permutation(subj),
                                                          np.arange(len(subj)) % 5))
                f = np.array([fold_of[s] for s in g])
                folds = [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(5)]
            yt, pt = [], []
            for tr, te in folds:
                m = RandomForestRegressor(100, max_depth=25, random_state=rep, n_jobs=4).fit(XX[tr], y[tr])
                yt.append(y[te]); pt.append(m.predict(XX[te]))
            yt, pt = np.concatenate(yt), np.concatenate(pt)
            maes.append(mean_absolute_error(yt, pt)); r2s.append(r2_score(yt, pt))
        print(f'  {split:30s} MAE {np.mean(maes):5.2f}  R2 {np.mean(r2s):5.3f}')
