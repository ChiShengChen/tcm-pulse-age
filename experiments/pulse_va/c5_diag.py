"""POST-HOC diagnostic, written 2026-12-07 after the C5 results were seen.

Why: ppg_o1+COV had R2 -2.14 and an across-repeat MAE SD of 1.19, far wider than every other
feature set. This looks per seed at the three encoders' o1 embeddings and at which subjects carry
the error. It changes no C5 decision and no number in c5_comparisons.json.

Usage:  python c5_diag.py --res ../results/pulse_va
"""
import argparse, json
from pathlib import Path

import numpy as np

from evaluate import evaluate


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--res', required=True)
    res = Path(ap.parse_args().res)
    d = np.load(res / 'prep.npz', allow_pickle=True)
    E = np.load(res / 'c5_emb.npz')
    m = d['keep']; y = d['age'][m]; cov = d['cov'][m]
    out = {}
    for o in ('o1', 'o0'):
        for enc in ('abp', 'ppg', 'rndp'):
            for s in range(3):
                X = E[f'{enc}_s{s}_{o}'][m].astype(np.float64)
                sd = X.std(0)
                z = np.abs((X - X.mean(0)) / np.where(sd > 0, sd, 1))
                met, err = evaluate(np.hstack([X, cov]), y)
                worst = np.argsort(err)[::-1][:3]
                nz = (np.abs(X) > 1e-6).sum(0)            # people with a non-zero value, per dimension
                key = f'{enc}_s{s}_{o}'
                out[key] = dict(mae=met['mae'], mae_sd=met['mae_sd'], r2=met['r2'],
                                flat_abs=int((sd < 1e-6).sum()),
                                flat_rel=int((sd < 1e-3 * np.median(sd)).sum()),
                                dims_all_zero=int((nz == 0).sum()),
                                dims_nonzero_in_1to5_people=int(((nz >= 1) & (nz <= 5)).sum()),
                                max_abs_z=float(z.max()), n_subj_with_z_gt_8=int((z.max(1) > 8).sum()),
                                worst_subject_mean_abs_err=[float(err[i]) for i in worst],
                                worst_subject_max_z=[float(z[i].max()) for i in worst],
                                worst_subject_argmax_dim_nonzero_people=[int(nz[z[i].argmax()]) for i in worst])
                r = out[key]
                print(f'{key:12s} MAE {r["mae"]:.2f} ± {r["mae_sd"]:.2f}  R2 {r["r2"]:+.3f}  '
                      f'zero {r["dims_all_zero"]:3d}  sparse(1-5) {r["dims_nonzero_in_1to5_people"]:3d}  '
                      f'max|z| {r["max_abs_z"]:5.1f}  '
                      f'worst err {", ".join(f"{e:.1f}" for e in r["worst_subject_mean_abs_err"])}  '
                      f'its top-z dim nonzero in {r["worst_subject_argmax_dim_nonzero_people"]} people', flush=True)
    json.dump(out, open(res / 'c5_diag.json', 'w'), indent=1)
    print('wrote', res / 'c5_diag.json')


if __name__ == '__main__':
    main()
