"""Subject-level evaluation of every feature set (protocol.md: C1, C2 and the secondary analyses).

Usage:  python evaluate.py --res ../results/pulse_va
Writes  metrics_<target>_<subset>.csv, subject_errors_<target>_<subset>.csv, comparisons.json, bias_correction.csv
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPS, ALPHAS, NBOOT = 10, np.logspace(-2, 5, 36), 2000
WAVE = ['hc', 'tpl', 'ppg_s', 'ppg_p', 'rnd_s', 'chr', 'mom', 'man', 'ppg_s_fs150', 'ppg_s_fs250']
T0 = time.time()


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def folds(y, rep):
    q = np.digitize(y, np.quantile(y, [.2, .4, .6, .8]))
    return list(StratifiedKFold(5, shuffle=True, random_state=rep).split(y, q))


def cv_predict(X, y, rep, correct=None):
    """Out-of-fold predictions for one repeat. X=None -> training-fold median."""
    p = np.zeros_like(y)
    for tr, te in folds(y, rep):
        if X is None:
            p[te] = np.median(y[tr]); continue
        pt = ridge().fit(X[tr], y[tr]).predict(X[te])
        if correct == 'test':      # Frontiers 2026: y_pred = a*y + b fitted on the test fold's own labels
            a, b = np.polyfit(y[te], pt, 1); pt = (pt - b) / a
        elif correct == 'train':   # same rescaling, fitted on out-of-fold predictions inside the training fold
            oof = np.zeros(len(tr))
            for i, j in KFold(5, shuffle=True, random_state=100 + rep).split(tr):
                oof[j] = ridge().fit(X[tr][i], y[tr][i]).predict(X[tr][j])
            a, b = np.polyfit(y[tr], oof, 1); pt = (pt - b) / a
        p[te] = pt
    return p


def evaluate(X, y, correct=None):
    P = np.stack([cv_predict(X, y, r, correct) for r in range(REPS)])
    E = np.abs(P - y)
    mae = E.mean(1)
    r2 = 1 - ((P - y) ** 2).sum(1) / ((y - y.mean()) ** 2).sum()
    return dict(mae=mae.mean(), mae_sd=mae.std(), r2=r2.mean(), r2_sd=r2.std()), E.mean(0)


def boot(diff, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.choice(diff, (NBOOT, len(diff))).mean(1)
    return float(diff.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    res = Path(ap.parse_args().res)
    d = np.load(res / 'prep.npz', allow_pickle=True)
    e = np.load(res / 'emb.npz')
    assert (e['ids'] == d['ids']).all()
    feats = {'hc': d['hc'], 'tpl': d['tpl'], 'chr': e['chr'], 'mom': e['mom'], 'man': e['man'],
             'ppg_s': e['ppg_s'], 'ppg_p': e['ppg_p'], 'ppg_s_fs150': e['ppg_s_fs150'], 'ppg_s_fs250': e['ppg_s_fs250']}
    rnd = [e[f'rnd_s{s}'] for s in range(3)]
    cov4, age = d['cov'], d['age']
    targets = {
        'age': (age, cov4, {'COV': cov4, 'BP': cov4[:, :2]}),
        'sbp': (cov4[:, 0], np.column_stack([age, cov4[:, 2:]]), {'COV': np.column_stack([age, cov4[:, 2:]])}),
    }
    comps = {}
    for subset, m in [('main', d['keep']), ('all226', np.ones(len(age), bool))]:
        for tname, (y_all, cov_all, base) in targets.items():
            y, cov = y_all[m], cov_all[m]
            rows, errs = [], {}

            def add(name, X):
                if name == 'rnd_s' or name == 'rnd_s+COV':
                    outs = [evaluate(r[m] if X == 'alone' else np.hstack([r[m], cov]), y) for r in rnd]
                    met = {k: float(np.mean([o[0][k] for o in outs])) for k in outs[0][0]}
                    err = np.mean([o[1] for o in outs], 0)
                else:
                    met, err = evaluate(X, y)
                rows.append(dict(features=name, **met)); errs[name] = err
                print(f'{subset:6s} {tname} {name:18s} MAE {met["mae"]:6.2f} ± {met["mae_sd"]:.2f}  '
                      f'R2 {met["r2"]:6.3f}   [{time.time() - T0:.0f}s]', flush=True)

            add('M0', None)
            for k, v in base.items():
                add(k, v[m])
            for w in WAVE:
                if w == 'rnd_s':
                    add('rnd_s', 'alone'); add('rnd_s+COV', 'cov')
                else:
                    add(w, feats[w][m]); add(w + '+COV', np.hstack([feats[w][m], cov]))
            pd.DataFrame(rows).to_csv(res / f'metrics_{tname}_{subset}.csv', index=False)
            pd.DataFrame(errs, index=d['ids'][m]).to_csv(res / f'subject_errors_{tname}_{subset}.csv')
            pairs = [('tpl+COV', 'COV'), ('ppg_s+COV', 'rnd_s+COV'), ('ppg_s+COV', 'tpl+COV'),
                     ('ppg_p+COV', 'tpl+COV'), ('hc+COV', 'COV'), ('ppg_s', 'rnd_s'), ('ppg_s', 'tpl')] + \
                    [(w + '+COV', 'COV') for w in WAVE if w not in ('tpl', 'hc')] + \
                    [(w + '+COV', 'tpl+COV') for w in ('chr', 'mom', 'man', 'hc', 'rnd_s')]  # rnd_s added 2026-12-07 for Fig. 2 (descriptive)
            for a_, b_ in pairs:
                comps[f'{subset}|{tname}|{a_} - {b_}'] = dict(zip(('diff', 'lo', 'hi'), boot(errs[a_] - errs[b_])))
    # ---- protocol decisions (main subset, age) --------------------------------------
    c = lambda k: comps[f'main|age|{k}']
    dec = {
        'C1 waveform adds beyond covariates (tpl+COV - COV, hi<0)': c('tpl+COV - COV')['hi'] < 0,
        'C2a PaPaGei-S beats random init (+COV, hi<0)': c('ppg_s+COV - rnd_s+COV')['hi'] < 0,
        'C2b PaPaGei-S beats template by >=0.3 y (+COV, diff<=-0.3 and hi<0)':
            c('ppg_s+COV - tpl+COV')['diff'] <= -0.3 and c('ppg_s+COV - tpl+COV')['hi'] < 0,
    }
    json.dump({'decisions': dec, 'comparisons': comps}, open(res / 'comparisons.json', 'w'), indent=1)
    for k, v in comps.items():
        if k.startswith('main|age'):
            print(f'{k:45s} {v["diff"]:+.2f} [{v["lo"]:+.2f}, {v["hi"]:+.2f}]')
    for k, v in dec.items():
        print('DECISION', k, '->', v)
    # ---- secondary: age-bias correction fitted on train vs on test --------------------
    m = d['keep']; y = age[m]; cov = cov4[m]
    rows = []
    for name, X in [('COV', cov), ('tpl+COV', np.hstack([d['tpl'][m], cov])),
                    ('ppg_s+COV', np.hstack([e['ppg_s'][m], cov]))]:
        for corr in (None, 'train', 'test'):
            met, _ = evaluate(X, y, corr)
            rows.append(dict(features=name, correction=corr or 'none', **met))
            print(f'bias-corr {name:10s} {corr or "none":5s} MAE {met["mae"]:.2f}  R2 {met["r2"]:.3f}', flush=True)
    pd.DataFrame(rows).to_csv(res / 'bias_correction.csv', index=False)


if __name__ == '__main__':
    main()
