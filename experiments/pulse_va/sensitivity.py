"""Protocol amendment 6 (post hoc, written 2026-12-08 after all C1-C5 results): sensitivity analyses.
S1 heart rate, S2 robust read-out, S4 waveform-alone paired intervals, S5 C5 per-seed differences.
No C1-C5 decision changes; the paper labels all of this post hoc.

Usage:  python sensitivity.py --res ../results/pulse_va
Writes  sens_metrics.csv, sens_comparisons.json
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from evaluate import REPS, boot, evaluate, folds, ridge

T0 = time.time()
MIN_NONZERO = 0.05      # S2 (1): drop features non-zero in < 5% of the training fold


def robust_predict(R, C, y, rep):
    """S2 read-out for one repeat. R: representation or None; C: covariates or None.
    Covariates unpenalised (OLS), representation by RidgeCV on the residual, sparse or
    constant features dropped and predictions clipped to the training-fold age range,
    all decided inside the training fold."""
    p = np.zeros_like(y)
    for tr, te in folds(y, rep):
        if C is not None:
            ols = LinearRegression().fit(C[tr], y[tr])
            base_tr, base_te = ols.predict(C[tr]), ols.predict(C[te])
        else:
            base_tr, base_te = np.full(len(tr), y[tr].mean()), np.full(len(te), y[tr].mean())
        pt = base_te
        if R is not None:
            keep = ((np.abs(R[tr]) > 1e-6).mean(0) >= MIN_NONZERO) & (R[tr].std(0) > 1e-12)
            pt = base_te + ridge().fit(R[tr][:, keep], y[tr] - base_tr).predict(R[te][:, keep])
        p[te] = np.clip(pt, y[tr].min(), y[tr].max())
    return p


def robust_evaluate(R, C, y):
    P = np.stack([robust_predict(R, C, y, r) for r in range(REPS)])
    E = np.abs(P - y)
    mae = E.mean(1)
    r2 = 1 - ((P - y) ** 2).sum(1) / ((y - y.mean()) ** 2).sum()
    medae = np.median(E, 1)
    return dict(mae=mae.mean(), mae_sd=mae.std(), r2=r2.mean(), r2_sd=r2.std(), medae=medae.mean()), E.mean(0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--res', required=True)
    res = Path(ap.parse_args().res)
    d = np.load(res / 'prep.npz', allow_pickle=True)
    e = np.load(res / 'emb.npz'); c5 = np.load(res / 'c5_emb.npz')
    assert (e['ids'] == d['ids']).all()
    m = d['keep']; y = d['age'][m]; cov = d['cov'][m]; hr = d['hr'][m][:, None]
    tpl = d['tpl'][m]
    assert np.allclose(tpl[:, -1], hr[:, 0]), 'last template column should be heart rate'
    reps = {'tpl': [tpl], 'hc': [d['hc'][m]], 'chr': [e['chr'][m]], 'mom': [e['mom'][m]], 'man': [e['man'][m]],
            'ppg_s': [e['ppg_s'][m]], 'ppg_p': [e['ppg_p'][m]], 'rnd_s': [e[f'rnd_s{s}'][m] for s in range(3)]}
    for enc in ('abp', 'ppg', 'rndp'):
        for o in ('o1', 'o0'):
            reps[f'{enc}_{o}'] = [c5[f'{enc}_s{s}_{o}'][m] for s in range(3)]
    rows, comps = [], {}

    def log(readout, name, met):
        rows.append(dict(readout=readout, features=name, **met))
        print(f'{readout:8s} {name:22s} MAE {met["mae"]:6.2f} ± {met["mae_sd"]:.2f}  R2 {met["r2"]:6.3f}'
              + (f'  MedAE {met["medae"]:.2f}' if 'medae' in met else '') + f'   [{time.time() - T0:.0f}s]', flush=True)

    # ---- S1 heart rate (standard read-out) --------------------------------------------------------
    s1 = {}
    for name, X in [('COV', cov), ('COV+HR', np.hstack([cov, hr])), ('tpl+COV', np.hstack([tpl, cov])),
                    ('tpl+COV+HR', np.hstack([tpl, cov, hr])), ('tpl_noHR+COV', np.hstack([tpl[:, :-1], cov])),
                    ('tpl_noHR', tpl[:, :-1]), ('HR', hr)]:
        met, s1[name] = evaluate(X, y); log('standard', name, met)
    for a_, b_ in [('tpl+COV+HR', 'COV+HR'), ('tpl_noHR+COV', 'COV'), ('COV+HR', 'COV'), ('tpl+COV', 'COV')]:
        comps[f'S1|{a_} - {b_}'] = dict(zip(('diff', 'lo', 'hi'), boot(s1[a_] - s1[b_])))
    comps['S1|corr(HR, age)'] = float(np.corrcoef(hr[:, 0], y)[0, 1])

    # ---- S2 robust read-out ----------------------------------------------------------------------------
    s2 = {}
    met, s2['COV'] = robust_evaluate(None, cov, y); log('robust', 'COV', met)
    for name, Rs in reps.items():
        for suf, C in (('', None), ('+COV', cov)):
            outs = [robust_evaluate(R, C, y) for R in Rs]
            met = {k: float(np.mean([o[0][k] for o in outs])) for k in outs[0][0]}
            s2[name + suf] = np.mean([o[1] for o in outs], 0)
            log('robust', name + suf, met)
    pairs = [('tpl+COV', 'COV'), ('ppg_s+COV', 'rnd_s+COV'), ('ppg_s+COV', 'tpl+COV'), ('ppg_p+COV', 'tpl+COV'),
             ('rnd_s+COV', 'tpl+COV'), ('chr+COV', 'tpl+COV'), ('mom+COV', 'tpl+COV'), ('man+COV', 'tpl+COV'),
             ('hc+COV', 'tpl+COV'), ('hc+COV', 'COV')]
    for o in ('o1', 'o0'):
        pairs += [(f'abp_{o}+COV', f'rndp_{o}+COV'), (f'abp_{o}+COV', f'ppg_{o}+COV'), (f'abp_{o}+COV', 'tpl+COV'),
                  (f'ppg_{o}+COV', f'rndp_{o}+COV'), (f'ppg_{o}+COV', 'tpl+COV'), (f'rndp_{o}+COV', 'tpl+COV')]
    for a_, b_ in pairs:
        comps[f'S2|{a_} - {b_}'] = dict(zip(('diff', 'lo', 'hi'), boot(s2[a_] - s2[b_])))
    c = lambda k: comps[f'S2|{k}']
    comps['S2|decisions (same rules, robust read-out; the protocol decisions do not change)'] = {
        'C1': c('tpl+COV - COV')['hi'] < 0,
        'C2a': c('ppg_s+COV - rnd_s+COV')['hi'] < 0,
        'C2b': c('ppg_s+COV - tpl+COV')['diff'] <= -0.3 and c('ppg_s+COV - tpl+COV')['hi'] < 0,
        'C5a': c('abp_o1+COV - rndp_o1+COV')['hi'] < 0,
        'C5b': c('abp_o1+COV - ppg_o1+COV')['hi'] < 0,
        'C5c': c('abp_o1+COV - tpl+COV')['diff'] <= -0.5 and c('abp_o1+COV - tpl+COV')['hi'] < 0,
    }

    # ---- S4 waveform alone vs the mean beat alone (existing per-subject errors) -----------------
    se = pd.read_csv(res / 'subject_errors_age_main.csv', index_col=0)
    for w in ('chr', 'mom', 'man', 'ppg_s', 'ppg_p', 'rnd_s', 'hc'):
        comps[f'S4|{w} - tpl'] = dict(zip(('diff', 'lo', 'hi'), boot((se[w] - se['tpl']).values)))

    # ---- S5 C5 per-seed point differences (standard read-out, +COV) -------------------------------
    _, e_tpl = evaluate(np.hstack([tpl, cov]), y)
    per = {}
    for s in range(3):
        mae = {}
        for enc in ('abp', 'ppg', 'rndp'):
            for o in ('o1', 'o0'):
                met, _ = evaluate(np.hstack([c5[f'{enc}_s{s}_{o}'][m], cov]), y)
                mae[f'{enc}_{o}'] = met['mae']
        for o in ('o1', 'o0'):
            per[f'seed{s}|{o}'] = {'abp - rndp': mae[f'abp_{o}'] - mae[f'rndp_{o}'],
                                   'abp - ppg': mae[f'abp_{o}'] - mae[f'ppg_{o}'],
                                   'abp - tpl': mae[f'abp_{o}'] - float(e_tpl.mean())}
        print(f'seed {s}', {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in per.items() if k.startswith(f'seed{s}')}, flush=True)
    comps['S5|C5 per-seed MAE differences (+COV, standard read-out)'] = per

    pd.DataFrame(rows).to_csv(res / 'sens_metrics.csv', index=False)
    json.dump(comps, open(res / 'sens_comparisons.json', 'w'), indent=1)
    for k, v in comps.items():
        if isinstance(v, dict) and 'diff' in v:
            print(f'{k:45s} {v["diff"]:+.2f} [{v["lo"]:+.2f}, {v["hi"]:+.2f}]')
        else:
            print(k, v)


if __name__ == '__main__':
    main()
