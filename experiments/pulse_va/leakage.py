"""C3: the dataset authors' protocol with a cycle-level split versus the same pipeline split by subject.

Features: the authors' 15 handcrafted cycle features + SBP + sex (their X), target age,
RandomForestRegressor(100, max_depth=25, random_state=42) as in their Predictive Model.py.
Usage:  python leakage.py --res ../results/pulse_va
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

EXCLUDE = {'0015797', '0015798', '0016661'}


def rf():
    return RandomForestRegressor(n_estimators=100, max_depth=25, random_state=42, n_jobs=-1)


def score(X, y, tr, te):
    p = rf().fit(X[tr], y[tr]).predict(X[te])
    return mean_absolute_error(y[te], p), r2_score(y[te], p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    res = Path(ap.parse_args().res)
    c = np.load(res / 'cycles.npz')
    rows = []
    for subset in ('all226', 'main'):
        m = np.ones(len(c['age']), bool) if subset == 'all226' else ~np.isin(c['group'], list(EXCLUDE))
        X = np.hstack([c['feat'][m], c['cov'][m]]); y = c['age'][m]; g = c['group'][m]
        idx = np.arange(len(y))
        # the authors' exact split, then 19 more seeds of the same cycle-level split
        for seed in [42] + list(range(19)):
            tr, te = train_test_split(idx, test_size=0.3, random_state=seed)
            mae, r2 = score(X, y, tr, te)
            shared = np.isin(g[te], g[tr]).mean()
            rows.append(dict(subset=subset, split='cycle', seed=seed, mae=mae, r2=r2,
                             test_cycles_with_subject_in_train=shared, n_cycles=len(y), n_subjects=len(set(g))))
        for k, (tr, te) in enumerate(GroupShuffleSplit(20, test_size=0.3, random_state=0).split(X, y, g)):
            mae, r2 = score(X, y, tr, te)
            rows.append(dict(subset=subset, split='subject', seed=k, mae=mae, r2=r2,
                             test_cycles_with_subject_in_train=np.isin(g[te], g[tr]).mean(),
                             n_cycles=len(y), n_subjects=len(set(g))))
    df = pd.DataFrame(rows)
    df.to_csv(res / 'leakage.csv', index=False)
    summ = {}
    for (s, sp), q in df.groupby(['subset', 'split']):
        a = q[q.seed == 42] if sp == 'cycle' else q
        summ[f'{s}|{sp}'] = dict(
            mae_mean=q.mae.mean(), mae_sd=q.mae.std(), r2_mean=q.r2.mean(), r2_sd=q.r2.std(),
            authors_seed42=dict(mae=float(a.mae.iloc[0]), r2=float(a.r2.iloc[0])) if sp == 'cycle' else None,
            shared_subjects=q.test_cycles_with_subject_in_train.mean(), n=len(q))
        print(f'{s:6s} {sp:7s} MAE {q.mae.mean():5.2f} ± {q.mae.std():.2f}  R2 {q.r2.mean():6.3f} ± {q.r2.std():.3f}'
              f'  test cycles whose subject is in train: {q.test_cycles_with_subject_in_train.mean():.3f}'
              + (f'  (seed 42: MAE {a.mae.iloc[0]:.2f}, R2 {a.r2.iloc[0]:.3f})' if sp == 'cycle' else ''))
    json.dump(summ, open(res / 'leakage_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
