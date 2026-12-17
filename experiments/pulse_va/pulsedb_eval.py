"""C4 positive control, step 2: same pipeline on PulseDB-VitalDB PPG and radial ABP of the same windows.

Usage:  HF_HUB_OFFLINE=1 python pulsedb_eval.py --res ../results/pulse_va
Writes  pulsedb_emb.npz, pulsedb_metrics.csv, pulsedb_subject_errors.csv, pulsedb_comparisons.json
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import bandpass, template, zs
from embed import CFG, ResNet1DMoE, chronos, crops, load, mantis, moment, run_papagei
from evaluate import boot, evaluate

FS = 125
T0 = time.time()


def log(msg):
    print(f'{msg}   [{time.time() - T0:.0f}s]', flush=True)


def embed_all(x):
    out = {'ppg_s': run_papagei(load(ResNet1DMoE(**CFG, n_experts=3), 'papagei_s.pt'), x)}
    for seed in range(3):
        torch.manual_seed(seed)
        out[f'rnd_s{seed}'] = run_papagei(ResNet1DMoE(**CFG, n_experts=3).eval(), x)
    c = crops(x)
    out['chr'] = chronos(c); log('  chronos')
    out['mom'] = moment(c); log('  moment')
    out['man'] = mantis(c); log('  mantis')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    res = Path(ap.parse_args().res)
    d = np.load(res / 'pulsedb_raw.npz')
    ok = np.isfinite(d['ppg']).all(1) & np.isfinite(d['abp']).all(1) & np.isfinite(d['age'])
    log(f'subjects {len(ok)}, with finite signals and age {ok.sum()}')
    y = d['age'][ok]
    cov = np.column_stack([d['sbp'], d['dbp'], d['bmi'], d['male']])[ok]
    emb_path = res / 'pulsedb_emb.npz'
    if emb_path.exists():
        E = dict(np.load(emb_path))
    else:
        E = {}
        for mod in ('ppg', 'abp'):
            x = np.stack([zs(bandpass(v.astype(float), FS)).astype(np.float32) for v in d[mod][ok]])
            E[f'{mod}_tpl'] = np.stack([template(v, FS)[0] for v in d[mod][ok]])
            for k, v in embed_all(x).items():
                E[f'{mod}_{k}'] = v
            log(f'embedded {mod}')
        np.savez_compressed(emb_path, **E)
    rows, errs = [], {}

    def add(name, X):
        if isinstance(X, list):   # random-init: average over the three seeds
            outs = [evaluate(x, y) for x in X]
            met = {k: float(np.mean([o[0][k] for o in outs])) for k in outs[0][0]}
            err = np.mean([o[1] for o in outs], 0)
        else:
            met, err = evaluate(X, y)
        rows.append(dict(features=name, **met)); errs[name] = err
        log(f'{name:18s} MAE {met["mae"]:6.2f} ± {met["mae_sd"]:.2f}  R2 {met["r2"]:6.3f}')

    add('M0', None); add('COV', cov)
    for mod in ('ppg', 'abp'):
        for w in ('tpl', 'ppg_s', 'rnd_s', 'chr', 'mom', 'man'):
            if w == 'rnd_s':
                xs = [E[f'{mod}_rnd_s{s}'] for s in range(3)]
                add(f'{mod}:rnd_s', xs); add(f'{mod}:rnd_s+COV', [np.hstack([x, cov]) for x in xs])
            else:
                add(f'{mod}:{w}', E[f'{mod}_{w}']); add(f'{mod}:{w}+COV', np.hstack([E[f'{mod}_{w}'], cov]))
    pd.DataFrame(rows).to_csv(res / 'pulsedb_metrics.csv', index=False)
    pd.DataFrame(errs, index=d['subject'][ok]).to_csv(res / 'pulsedb_subject_errors.csv')
    comps = {}
    for mod in ('ppg', 'abp'):
        for a, b in [('ppg_s+COV', 'rnd_s+COV'), ('ppg_s', 'rnd_s'), ('tpl+COV', 'COV'), ('ppg_s+COV', 'tpl+COV'),
                     ('mom+COV', 'tpl+COV'), ('man+COV', 'tpl+COV'), ('chr+COV', 'tpl+COV')]:
            ea = errs[f'{mod}:{a}']
            eb = errs[b] if b == 'COV' else errs[f'{mod}:{b}']
            comps[f'{mod}|{a} - {b}'] = dict(zip(('diff', 'lo', 'hi'), boot(ea - eb)))
    # does pretraining help more on PPG than on ABP? (same subjects, paired)
    for suf in ('+COV', ''):
        g_ppg = errs[f'ppg:ppg_s{suf}'] - errs[f'ppg:rnd_s{suf}']
        g_abp = errs[f'abp:ppg_s{suf}'] - errs[f'abp:rnd_s{suf}']
        comps[f'interaction|(ppg_s{suf} - rnd_s{suf}) on PPG minus on ABP'] = dict(zip(('diff', 'lo', 'hi'), boot(g_ppg - g_abp)))
    dec = {'C4 positive control: on PPG, PaPaGei-S+COV beats random init (hi<0)': comps['ppg|ppg_s+COV - rnd_s+COV']['hi'] < 0}
    json.dump({'n': int(ok.sum()), 'decisions': dec, 'comparisons': comps}, open(res / 'pulsedb_comparisons.json', 'w'), indent=1)
    for k, v in comps.items():
        print(f'{k:55s} {v["diff"]:+.2f} [{v["lo"]:+.2f}, {v["hi"]:+.2f}]')
    for k, v in dec.items():
        print('DECISION', k, '->', v)


if __name__ == '__main__':
    main()
