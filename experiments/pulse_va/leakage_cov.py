"""Protocol amendment 6, S3 (post hoc, 2026-12-08): the C3 pipeline with covariates only.
Same random forest and splits as leakage.py, but X keeps only the two covariates in the authors' X
(SBP and sex), which are constant within a person. Shows whether cycle-level leakage needs the waveform.

Usage:  python leakage_cov.py --res ../results/pulse_va
Writes  leakage_cov.csv, leakage_cov_summary.json
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from leakage import EXCLUDE, score


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--res', required=True)
    res = Path(ap.parse_args().res)
    c = np.load(res / 'cycles.npz')
    rows = []
    for subset in ('all226', 'main'):
        m = np.ones(len(c['age']), bool) if subset == 'all226' else ~np.isin(c['group'], list(EXCLUDE))
        X = c['cov'][m]; y = c['age'][m]; g = c['group'][m]
        idx = np.arange(len(y))
        for seed in [42] + list(range(19)):
            tr, te = train_test_split(idx, test_size=0.3, random_state=seed)
            mae, r2 = score(X, y, tr, te)
            rows.append(dict(subset=subset, split='cycle', seed=seed, mae=mae, r2=r2))
        for k, (tr, te) in enumerate(GroupShuffleSplit(20, test_size=0.3, random_state=0).split(X, y, g)):
            mae, r2 = score(X, y, tr, te)
            rows.append(dict(subset=subset, split='subject', seed=k, mae=mae, r2=r2))
    df = pd.DataFrame(rows)
    df.to_csv(res / 'leakage_cov.csv', index=False)
    summ = {}
    for (s, sp), q in df.groupby(['subset', 'split']):
        summ[f'{s}|{sp}'] = dict(mae_mean=q.mae.mean(), mae_sd=q.mae.std(), r2_mean=q.r2.mean(), r2_sd=q.r2.std(), n=len(q))
        print(f'{s:6s} {sp:7s} covariates only: MAE {q.mae.mean():5.2f} ± {q.mae.std():.2f}  R2 {q.r2.mean():6.3f} ± {q.r2.std():.3f}')
    json.dump(summ, open(res / 'leakage_cov_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
