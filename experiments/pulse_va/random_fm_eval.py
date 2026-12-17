"""Evaluate the random-weight versions of the encoders (protocol amendment 7, descriptive, no thresholds).

Same evaluation as evaluate.py (subject-level 5-fold CV stratified by age quintile, 10 repeats, ridge), alone and
with the covariates; each of the three seeds is evaluated separately and the per-subject errors are averaged
(as for rnd_s). Errors of the released encoders are read from evaluate.py's subject_errors files, and the
bootstrap is evaluate.py's (2,000 resamples, seed 0).
Usage:  python random_fm_eval.py --res ../results/pulse_va
Writes  random_fm_metrics.csv, random_fm_comparisons.json
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import boot, evaluate

MODELS = ('chr', 'mom', 'man')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    res = Path(ap.parse_args().res)
    d = np.load(res / 'prep.npz', allow_pickle=True)
    e = np.load(res / 'emb_random_fm.npz')
    assert (e['ids'] == d['ids']).all()
    age, cov4 = d['age'], d['cov']
    old = json.load(open(res / 'comparisons.json'))['comparisons']
    rows, comps = [], {}
    for subset, m in [('main', d['keep']), ('all226', np.ones(len(age), bool))]:
        y, cov = age[m], cov4[m]
        errs = pd.read_csv(res / f'subject_errors_age_{subset}.csv', index_col=0, dtype={0: str})
        assert list(errs.index) == list(d['ids'][m])                       # ids keep their leading zeros
        # the saved errors must reproduce evaluate.py's comparison exactly
        chk = boot(errs['ppg_s+COV'].values - errs['rnd_s+COV'].values)
        ref = old[f'{subset}|age|ppg_s+COV - rnd_s+COV']
        assert np.allclose(chk, (ref['diff'], ref['lo'], ref['hi']), atol=1e-9), (chk, ref)
        new = {}
        for k in MODELS:
            for mode in ('alone', 'cov'):
                outs = [evaluate(e[f'rnd_{k}{s}'][m] if mode == 'alone' else np.hstack([e[f'rnd_{k}{s}'][m], cov]), y)
                        for s in range(3)]
                met = {q: float(np.mean([o[0][q] for o in outs])) for q in outs[0][0]}
                name = f'rnd_{k}' + ('' if mode == 'alone' else '+COV')
                new[name] = np.mean([o[1] for o in outs], 0)
                rows.append(dict(subset=subset, features=name, **met))
                print(f'{subset:6s} {name:12s} MAE {met["mae"]:6.2f} ± {met["mae_sd"]:.2f}  R2 {met["r2"]:6.3f}', flush=True)
        E = {**{c: errs[c].values for c in errs.columns}, **new}
        pairs = [(f'{k}+COV', f'rnd_{k}+COV') for k in MODELS] + [(k, f'rnd_{k}') for k in MODELS] + \
                [('ppg_p+COV', 'rnd_s+COV'), ('ppg_p', 'rnd_s')] + [(f'rnd_{k}+COV', 'tpl+COV') for k in MODELS]
        for a_, b_ in pairs:
            comps[f'{subset}|age|{a_} - {b_}'] = dict(zip(('diff', 'lo', 'hi'), boot(E[a_] - E[b_])))
    pd.DataFrame(rows).to_csv(res / 'random_fm_metrics.csv', index=False)
    json.dump({'note': 'protocol amendment 7: descriptive, no decision', 'comparisons': comps},
              open(res / 'random_fm_comparisons.json', 'w'), indent=1)
    for k, v in comps.items():
        if k.startswith('main|'):
            print(f'{k:40s} {v["diff"]:+.2f} [{v["lo"]:+.2f}, {v["hi"]:+.2f}]')


if __name__ == '__main__':
    main()
