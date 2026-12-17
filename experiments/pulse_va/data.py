"""Load the 226-subject release, audit it, and build per-subject inputs.

Writes  <out>/prep.npz   per-subject arrays (all 226; `keep` marks the 223 of the main analysis)
        <out>/cycles.npz per-cycle handcrafted features for the leakage analysis
        <out>/audit.json data-quality findings
Usage:  python data.py --out ../results/pulse_va
"""
import argparse, collections, hashlib, json
from pathlib import Path

import numpy as np
from scipy.integrate import simpson
from scipy.signal import cheby2, find_peaks, resample_poly, sosfiltfilt

SRC = Path('/mnt/nas_eeg/EEG-FM-Bench/downloads/physiology/tcm_pulse_vascular_age/files')
EXCLUDE = {'0015797': 'identical waveform to 0015798, different labels',
           '0015798': 'identical waveform to 0015797, different labels',
           '0016661': 'labels differ between raw and processed files'}
FS_MAIN, FS_TARGET, NB = 200, 125, 128


def bandpass(x, fs):
    sos = cheby2(4, 20, [0.5, 12], btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, x - x.mean())


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def to_125(x, fs):
    """Filtered, z-scored record resampled to 125 Hz (PaPaGei's input rate)."""
    from fractions import Fraction
    fr = Fraction(FS_TARGET, fs).limit_denominator(100)
    y = resample_poly(zs(bandpass(np.asarray(x, float), fs)), fr.numerator, fr.denominator)
    n = int(np.floor(len(x) * FS_TARGET / fs))
    return zs(y[:n]).astype(np.float32)


def template(x, fs=FS_MAIN):
    """Peak-aligned mean beat (128 points, min-max per beat) + first difference + heart rate."""
    y = zs(bandpass(np.asarray(x, float), fs))
    pk, _ = find_peaks(y, distance=int(0.33 * fs), prominence=0.5)
    a, b = int(0.25 * fs), int(0.55 * fs)
    beats = []
    for p in pk:
        if p - a < 0 or p + b > len(y):
            continue
        s = y[p - a:p + b]
        s = (s - s.min()) / (s.max() - s.min() + 1e-12)
        beats.append(np.interp(np.linspace(0, len(s) - 1, NB), np.arange(len(s)), s))
    t = np.mean(beats, 0)
    hr = 60 * fs / np.median(np.diff(pk))
    return np.concatenate([t, np.diff(t) * NB, [hr]]), len(beats), hr


def authors_features(sig, fp):
    """The 15 handcrafted features of the dataset authors' `Predictive Model.py` (same formulas).

    `simps` from their script is scipy's Simpson rule (renamed `simpson` in current SciPy)."""
    sig = np.asarray(sig, float)
    fp = [int(v) for v in fp]
    L = len(sig)
    f = np.zeros(15)
    f[0] = fp[2] - fp[0]; f[1] = fp[0]; f[2] = fp[3]; f[3] = L - fp[3]
    f[4] = sig[fp[1]]; f[5] = sig[fp[2]]; f[6] = sig[fp[3]]
    f[7] = sig[fp[4]] - sig[fp[3]]
    f[8] = sig[fp[2]] / sig[fp[0]]; f[9] = sig[fp[3]] / sig[fp[0]]; f[10] = f[7] / sig[fp[0]]
    f[11] = simpson(sig, x=np.linspace(0, L, L))
    f[12] = simpson(sig[:fp[3]], x=np.linspace(0, fp[3], fp[3]))
    f[13] = simpson(sig[fp[3]:], x=np.linspace(fp[3], L, L - fp[3]))
    r = -np.abs(sig - 0.75)
    v, _ = find_peaks(r)
    if len(v) >= 2:
        top = v[np.argsort(r[v])[-2:][::-1]]
        f[14] = abs(top[0] - top[1])
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    out = Path(ap.parse_args().out); out.mkdir(parents=True, exist_ok=True)
    raw = json.load(open(SRC / 'Original_DataSet.json'))
    cyc = json.load(open(SRC / 'Post-Processing_DataSet.json'))
    ids = [r['signal_id'] for r in raw]
    lab = {r['signal_id']: r for r in raw}

    # ---- audit ----------------------------------------------------------------
    h = collections.defaultdict(list)
    for r in raw:
        h[hashlib.md5(json.dumps(r['signal']).encode()).hexdigest()].append(r['signal_id'])
    keys = ('age', 'Sex', 'BMI', 'SBP', 'DBP')
    mism = collections.defaultdict(set)
    for d in cyc:
        s = d['signal_id'].split('_')[0]
        if tuple(lab[s][k] for k in keys) != tuple(d[k] for k in keys):
            mism[s].add(tuple(d[k] for k in keys))
    hc = collections.Counter(hashlib.md5(json.dumps(d['signal']).encode()).hexdigest() for d in cyc)
    period = []
    for r in raw:
        x = np.asarray(r['signal'], float) - np.mean(r['signal'])
        ac = np.correlate(x, x, 'full')[len(x) - 1:]
        z = int(np.argmax(ac < 0)); period.append(z + int(np.argmax(ac[z:800])))
    period = np.array(period)
    aligned = 0
    for d in cyc:
        x = np.asarray(lab[d['signal_id'].split('_')[0]]['signal'])
        s, n = int(d['start_point']), len(d['signal'])
        aligned += s + n <= len(x) and np.corrcoef(x[s:s + n], d['signal'])[0, 1] > 0.99
    audit = {
        'n_subjects_raw': len(raw), 'record_length_samples': sorted({len(r['signal']) for r in raw}),
        'duplicate_raw_waveforms': [v for v in h.values() if len(v) > 1],
        'duplicate_raw_waveform_labels': {s: {k: lab[s][k] for k in keys}
                                          for v in h.values() if len(v) > 1 for s in v},
        'label_mismatch_raw_vs_cycles': {s: {'raw': [lab[s][k] for k in keys], 'cycles': [list(t) for t in v]}
                                         for s, v in mism.items()},
        'n_cycles': len(cyc), 'n_unique_cycle_waveforms': len(hc),
        'cycles_aligned_to_raw_at_start_point': int(aligned),
        'beat_period_samples_median_iqr': [float(np.median(period))] + np.percentile(period, [25, 75]).tolist(),
        'implied_median_hr_bpm': {f'{fs} Hz': round(60 * fs / float(np.median(period)), 1) for fs in (1000, 250, 200, 150)},
        'paper_states': 'device 1000 Hz, ~30 s per recording; release has ~10 cycles per subject',
        'excluded': EXCLUDE,
    }
    json.dump(audit, open(out / 'audit.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(audit, indent=1, ensure_ascii=False))

    # ---- per-subject inputs ------------------------------------------------------
    tpl, nbeat, hr = zip(*(template(r['signal']) for r in raw))
    x125 = {fs: np.stack([np.pad(v := to_125(r['signal'], fs), (0, 0)) for r in raw]) if fs == FS_MAIN else
            [to_125(r['signal'], fs) for r in raw] for fs in (150, 200, 250)}
    per = collections.defaultdict(list)
    cf, cg, cy, ccov = [], [], [], []
    for d in cyc:
        s = d['signal_id'].split('_')[0]
        f = authors_features(d['signal_Normalized'], d['feature_points'])
        per[s].append(f)
        cf.append(f); cg.append(s); cy.append(d['age'])
        ccov.append([d['SBP'], d['Sex'] == 'Male'])   # the two covariates the authors' X contains
    hcf = np.stack([np.mean(per[s], 0) for s in ids])
    cov = np.array([[r['SBP'], r['DBP'], r['BMI'], r['Sex'] == 'Male'] for r in raw], float)
    np.savez_compressed(
        out / 'prep.npz', ids=np.array(ids), keep=np.array([s not in EXCLUDE for s in ids]),
        age=np.array([r['age'] for r in raw], float), cov=cov, cov_names=np.array(['SBP', 'DBP', 'BMI', 'male']),
        tpl=np.stack(tpl), n_beats=np.array(nbeat), hr=np.array(hr), hc=hcf,
        n_cycles=np.array([len(per[s]) for s in ids]), x125_fs200=x125[200],
        x125_fs150=np.array(x125[150], dtype=object), x125_fs250=np.array(x125[250], dtype=object))
    np.savez_compressed(out / 'cycles.npz', feat=np.stack(cf), group=np.array(cg), age=np.array(cy, float),
                        cov=np.array(ccov, float))
    print('beats used per subject: min', min(nbeat), 'median', np.median(nbeat),
          '| HR median', round(float(np.median(hr)), 1), '| x125 shape', x125[200].shape)


if __name__ == '__main__':
    main()
