"""C5 step 3: evaluate the pressure- and PPG-pretrained encoders on the Hunan records (protocol amendment 3).

Usage:  python c5_eval.py --res ../results/pulse_va
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import boot, evaluate


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--res', required=True)
    res = Path(ap.parse_args().res)
    d = np.load(res / 'prep.npz', allow_pickle=True)
    E = np.load(res / 'c5_emb.npz')
    m = d['keep']; y = d['age'][m]; cov = d['cov'][m]
    rows, errs = [], {}
    _, errs['COV'] = evaluate(cov, y)
    met, errs['tpl+COV'] = evaluate(np.hstack([d['tpl'][m], cov]), y)
    rows.append(dict(features='tpl+COV', **met))
    for o in ('o1', 'o0'):
        for enc in ('abp', 'ppg', 'rndp'):
            for suf in ('+COV', ''):
                outs = [evaluate(np.hstack([E[f'{enc}_s{s}_{o}'][m], cov]) if suf else E[f'{enc}_s{s}_{o}'][m], y)
                        for s in range(3)]
                met = {k: float(np.mean([r[0][k] for r in outs])) for k in outs[0][0]}
                name = f'{enc}_{o}{suf}'
                errs[name] = np.mean([r[1] for r in outs], 0)
                rows.append(dict(features=name, **met))
                print(f'{name:14s} MAE {met["mae"]:.2f} ± {met["mae_sd"]:.2f}  R2 {met["r2"]:.3f}', flush=True)
    pd.DataFrame(rows).to_csv(res / 'c5_metrics.csv', index=False)
    comps = {}
    for o in ('o1', 'o0'):
        for a_, b_ in [(f'abp_{o}+COV', f'rndp_{o}+COV'), (f'abp_{o}+COV', f'ppg_{o}+COV'),
                       (f'abp_{o}+COV', 'tpl+COV'), (f'ppg_{o}+COV', f'rndp_{o}+COV'), (f'abp_{o}+COV', 'COV'),
                       # descriptive, added 2026-12-07 before any C5 result existed, for Fig. 2; no gate uses them
                       (f'ppg_{o}+COV', 'tpl+COV'), (f'rndp_{o}+COV', 'tpl+COV')]:
            comps[f'{a_} - {b_}'] = dict(zip(('diff', 'lo', 'hi'), boot(errs[a_] - errs[b_])))
    c = lambda k: comps[k]
    dec = {
        'C5a ABP pretraining beats random init (o1, +COV, hi<0)': c('abp_o1+COV - rndp_o1+COV')['hi'] < 0,
        'C5b ABP pretraining beats PPG pretraining (o1, +COV, hi<0)': c('abp_o1+COV - ppg_o1+COV')['hi'] < 0,
        'C5c ABP pretraining beats template by >=0.5 y (o1, +COV)':
            c('abp_o1+COV - tpl+COV')['diff'] <= -0.5 and c('abp_o1+COV - tpl+COV')['hi'] < 0,
    }
    json.dump({'decisions': dec, 'comparisons': comps}, open(res / 'c5_comparisons.json', 'w'), indent=1)
    for k, v in comps.items():
        print(f'{k:32s} {v["diff"]:+.2f} [{v["lo"]:+.2f}, {v["hi"]:+.2f}]')
    for k, v in dec.items():
        print('DECISION', k, '->', v)


if __name__ == '__main__':
    main()
