"""Write numbers.tex: every number quoted in main.tex comes from a result file through a macro here.

Usage:  python paper_numbers.py   (reads ../experiments/results/pulse_va)
"""
import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent.parent / 'experiments' / 'results' / 'pulse_va'
lines = []


def m(name, val):
    assert name.isalpha(), name
    lines.append(f'\\newcommand{{\\{name}}}{{{val}}}')


def f2(x):
    return f'{x:.2f}'.replace('-', '\\textminus{}')


def sgn(x):
    return ('+' if x >= 0 else '\\textminus{}') + f'{abs(x):.2f}'


def ci(d, prefix):
    m(prefix + 'Diff', sgn(d['diff'])); m(prefix + 'Lo', sgn(d['lo'])); m(prefix + 'Hi', sgn(d['hi']))


A = pd.read_csv(R / 'metrics_age_main.csv').set_index('features')
KEYS = {'M0': 'Median', 'COV': 'Cov', 'BP': 'Bp', 'hc': 'Hc', 'tpl': 'Tpl', 'ppg_s': 'Ppgs', 'ppg_p': 'Ppgp',
        'rnd_s': 'Rnd', 'chr': 'Chr', 'mom': 'Mom', 'man': 'Man', 'ppg_s_fs150': 'Fsl', 'ppg_s_fs250': 'Fsh'}
for k, n in KEYS.items():
    for suf, tag in (('', ''), ('+COV', 'C')):
        if k + suf in A.index:
            r = A.loc[k + suf]
            m(f'Mae{n}{tag}', f'{r.mae:.2f}'); m(f'MaeSd{n}{tag}', f'{r.mae_sd:.2f}'); m(f'Rtwo{n}{tag}', f2(r.r2))
C = json.load(open(R / 'comparisons.json'))['comparisons']
for key, n in [('tpl+COV - COV', 'CA'), ('ppg_s+COV - rnd_s+COV', 'CBa'), ('ppg_s+COV - tpl+COV', 'CBb'),
               ('ppg_s - rnd_s', 'PpgRndAlone'), ('mom+COV - tpl+COV', 'MomTpl'), ('man+COV - tpl+COV', 'ManTpl'),
               ('chr+COV - tpl+COV', 'ChrTpl'), ('hc+COV - COV', 'HcCov'), ('rnd_s+COV - tpl+COV', 'RndTpl'),
               ('ppg_p+COV - tpl+COV', 'PpgpTpl')]:
    ci(C[f'main|age|{key}'], n)
S = pd.read_csv(R / 'metrics_sbp_main.csv').set_index('features')
m('MaeSbpCov', f'{S.loc["COV"].mae:.2f}'); ci(C['main|sbp|tpl+COV - COV'], 'SbpTpl')
L = json.load(open(R / 'leakage_summary.json'))
for key, n in [('all226|cycle', 'Cyc'), ('all226|subject', 'Sub')]:
    m(f'LkMae{n}', f'{L[key]["mae_mean"]:.2f}'); m(f'LkRtwo{n}', f'{L[key]["r2_mean"]:.2f}')
    m(f'LkRtwoSd{n}', f'{L[key]["r2_sd"]:.2f}')
m('LkShared', f'{100 * L["all226|cycle"]["shared_subjects"]:.0f}')
m('LkAuthRtwo', f'{L["all226|cycle"]["authors_seed42"]["r2"]:.2f}')
B = pd.read_csv(R / 'bias_correction.csv')
w = B[B.correction != 'none'].merge(B[B.correction == 'none'][['features', 'mae']], on='features', suffixes=('', '_n'))
m('BcWorseMin', f'{(w.mae - w.mae_n).min():.1f}'); m('BcWorseMax', f'{(w.mae - w.mae_n).max():.1f}')
P = json.load(open(R / 'pulsedb_comparisons.json'))
m('PdbN', P['n']); ci(P['comparisons']['ppg|ppg_s+COV - rnd_s+COV'], 'PdbPpg')
ci(P['comparisons']['abp|ppg_s+COV - rnd_s+COV'], 'PdbAbp')
ci(P['comparisons']['ppg|tpl+COV - COV'], 'PdbTplPpg'); ci(P['comparisons']['abp|tpl+COV - COV'], 'PdbTplAbp')
PM = pd.read_csv(R / 'pulsedb_metrics.csv').set_index('features')
m('PdbRtwoCov', f2(PM.loc['COV'].r2)); m('PdbMaeCov', f'{PM.loc["COV"].mae:.2f}')
AU = json.load(open(R / 'audit.json'))
m('AuPeriod', f'{AU["beat_period_samples_median_iqr"][0]:.0f}')
m('AuHrK', f'{AU["implied_median_hr_bpm"]["1000 Hz"]:.0f}'); m('AuHrTwo', f'{AU["implied_median_hr_bpm"]["200 Hz"]:.0f}')
PRE = ('tpl+COV - COV', 'ppg_s+COV - rnd_s+COV', 'ppg_s+COV - tpl+COV')
sens = {k[len('all226|age|'):]: abs(v['diff'] - C['main' + k[len('all226'):]]['diff'])
        for k, v in C.items() if k.startswith('all226|age|')}
m('SensPre', f'{max(sens[k] for k in PRE):.2f}'); m('SensAll', f'{max(sens.values()):.2f}')
E = pd.read_csv(R / 'subject_errors_age_main.csv')
m('HcWorst', f'{E["hc+COV"].max():.0f}')
import numpy as np  # noqa: E402
PR = np.load(R / 'prep.npz', allow_pickle=True)
age = PR['age'][PR['keep']]
m('AgeMedian', f'{np.median(age):.0f}'); m('AgeMin', f'{age.min():.0f}'); m('AgeMax', f'{age.max():.0f}')
m('NCycles', f'{len(np.load(R / "cycles.npz")["group"]):,}'.replace(',', '{,}'))
try:
    import sys
    import torch  # noqa: F401
    sys.path.insert(0, '/media/meow/Data_B/eeg_fm_survey_cache/papagei/repo')
    from models.resnet import ResNet1D
    net = ResNet1D(in_channels=1, base_filters=32, kernel_size=3, stride=2, groups=1, n_block=18, n_classes=512,
                   use_mt_regression=False, use_projection=False)
    m('NParamM', f'{sum(p.numel() for p in net.parameters()) / 1e6:.1f}')
except ImportError:
    m('NParamM', '\\textbf{??}')
SRC = R.parent.parent / 'pulse_va'
_ex = next(l for l in (SRC / 'pretrain_extract.py').read_text().splitlines() if l.startswith('N, SEED, PER'))
_pv = dict(zip(['N', 'SEED', 'PER', 'FS'], [v.strip() for v in _ex.split('=')[1].split(',')]))
_st = next(l for l in (SRC / 'ssl_pretrain.py').read_text().splitlines() if l.startswith('STEPS, BATCH'))
_sv = dict(zip([n.strip() for n in _st.split('=')[0].split(',')], [v.strip() for v in _st.split('=')[1].split(',')]))
_W = np.load('/media/meow/Data_B/eeg_fm_survey_cache/pulse_va/pretrain_windows.npz')
m('PtN', f'{len(_W["names"]):,}'.replace(',', '{,}')); m('PtWin', f'{len(_W["subj"]):,}'.replace(',', '{,}'))
m('PtPer', _pv['PER']); m('PtSteps', f'{int(_sv["STEPS"]):,}'.replace(',', '{,}')); m('PtBatch', _sv['BATCH'])
c5 = R / 'c5_comparisons.json'
if c5.exists():
    D = json.load(open(c5))['comparisons']
    for key, n in [('abp_o1+COV - rndp_o1+COV', 'FiveA'), ('abp_o1+COV - ppg_o1+COV', 'FiveB'),
                   ('abp_o1+COV - tpl+COV', 'FiveC'), ('ppg_o1+COV - rndp_o1+COV', 'FivePpg'),
                   ('ppg_o1+COV - tpl+COV', 'FivePpgTpl'), ('rndp_o1+COV - tpl+COV', 'FiveRndTpl'),
                   # secondary embedding (outputs[0], the linear layer the loss is computed on), pre-registered
                   ('abp_o0+COV - rndp_o0+COV', 'FiveAsec'), ('abp_o0+COV - ppg_o0+COV', 'FiveBsec'),
                   ('abp_o0+COV - tpl+COV', 'FiveCsec'), ('ppg_o0+COV - tpl+COV', 'FivePpgTplSec')]:
        ci(D[key], n)
    F = pd.read_csv(R / 'c5_metrics.csv').set_index('features')
    # The main analysis read PaPaGei and its random control at outputs[0] (the final linear layer); C5's secondary
    # embedding is the same layer. With the same seeds the random PaPaGei-S (ResNet1DMoE) and PaPaGei-P (ResNet1D)
    # networks are identical up to that layer, so the paper may say their random embeddings coincide. Check it.
    _EM, _C5 = np.load(R / 'emb.npz'), np.load(R / 'c5_emb.npz')
    for s in range(3):
        assert np.abs(_EM[f'rnd_s{s}'] - _C5[f'rndp_s{s}_o0']).max() < 1e-3, f'random-init embeddings differ, seed {s}'
    for k, n in [('abp_o1', 'Abp'), ('ppg_o1', 'PpgPre'), ('rndp_o1', 'RndP'), ('abp_o0', 'AbpOut'), ('ppg_o0', 'PpgPreOut')]:
        m(f'MaeFive{n}', f'{F.loc[k + "+COV"].mae:.2f}'); m(f'RtwoFive{n}', f2(F.loc[k + "+COV"].r2))
        m(f'MaeFive{n}Alone', f'{F.loc[k].mae:.2f}'); m(f'RtwoFive{n}Alone', f2(F.loc[k].r2))
    # post-hoc diagnostic (c5_diag.py): pooled channels non-zero in at most five people, and the largest
    # single-person error, per encoder, primary (o1) vs secondary (o0) embedding
    G = json.load(open(R / 'c5_diag.json'))
    for enc, n in [('abp', 'Abp'), ('ppg', 'Ppg'), ('rndp', 'Rnd')]:
        sp = [G[f'{enc}_s{s}_o1']['dims_nonzero_in_1to5_people'] for s in range(3)]
        m(f'DiagSparse{n}Min', min(sp)); m(f'DiagSparse{n}Max', max(sp))
    m('DiagWorst', f'{max(v["worst_subject_mean_abs_err"][0] for k, v in G.items() if k.endswith("_o1")):.0f}')
    m('DiagWorstSec', f'{max(v["worst_subject_mean_abs_err"][0] for k, v in G.items() if k.endswith("_o0")):.0f}')
    m('FiveDone', 'yes')
else:
    for n in ('FiveA', 'FiveB', 'FiveC', 'FivePpg', 'FivePpgTpl', 'FiveRndTpl',
              'FiveAsec', 'FiveBsec', 'FiveCsec', 'FivePpgTplSec'):
        for s in ('Diff', 'Lo', 'Hi'):
            m(n + s, '\\textbf{??}')
    for n in ('Abp', 'PpgPre', 'RndP', 'AbpOut', 'PpgPreOut'):
        for a in ('', 'Alone'):
            m(f'MaeFive{n}{a}', '\\textbf{??}'); m(f'RtwoFive{n}{a}', '\\textbf{??}')
    for n in ('Abp', 'Ppg', 'Rnd'):
        m(f'DiagSparse{n}Min', '\\textbf{??}'); m(f'DiagSparse{n}Max', '\\textbf{??}')
    m('DiagWorst', '\\textbf{??}'); m('DiagWorstSec', '\\textbf{??}')
# ---- protocol amendment 6 (post hoc, 2026-12-08): sensitivity analyses --------------------------------
m('NMain', int(PR['keep'].sum())); m('NAll', len(PR['keep']))
m('CAAbs', f'{abs(C["main|age|tpl+COV - COV"]["diff"]):.1f}')   # 'about 1.3 years' in the text
m('DimMom', _EM['mom'].shape[1]); m('DimChr', f'{_EM["chr"].shape[1]}'); m('DimMan', _EM['man'].shape[1])
m('DimRes', _EM['ppg_s'].shape[1])
_subjects = np.unique(_W['subj'])                     # same held-out rule as ssl_pretrain.py
_held = np.random.default_rng(0).choice(_subjects, len(_subjects) // 10, replace=False)
_tr = ~np.isin(_W['subj'], _held)
m('PtTrain', f'{len(_subjects) - len(_held):,}'.replace(',', '{,}')); m('PtHeld', len(_held))
m('PtTrainWin', f'{int(_tr.sum()):,}'.replace(',', '{,}'))
m('PtCropS', f'{int(_sv["CROP"]) / int(_pv["FS"]):.0f}')
L = json.load(open(R / 'leakage_summary.json'))
for key, n in [('main|cycle', 'CycMain'), ('main|subject', 'SubMain')]:
    m(f'LkRtwo{n}', f'{L[key]["r2_mean"]:.2f}')
LC = json.load(open(R / 'leakage_cov_summary.json'))
for key, n in [('all226|cycle', 'Cyc'), ('all226|subject', 'Sub')]:
    m(f'LkCovRtwo{n}', f2(LC[key]['r2_mean'])); m(f'LkCovRtwoSd{n}', f'{LC[key]["r2_sd"]:.2f}')
SC = json.load(open(R / 'sens_comparisons.json'))
ci(SC['S1|tpl+COV+HR - COV+HR'], 'HrA'); ci(SC['S1|tpl_noHR+COV - COV'], 'HrB')
m('HrCorr', f2(SC['S1|corr(HR, age)']))
_dec = SC['S2|decisions (same rules, robust read-out; the protocol decisions do not change)']
_orig = {**{k.split()[0]: v for k, v in json.load(open(R / 'comparisons.json'))['decisions'].items()},
         **{k.split()[0]: v for k, v in D_dec.items()}} if (D_dec := json.load(open(c5))['decisions']) else {}
assert all(_dec[k] == _orig[k] for k in _dec), ('robust read-out flips a decision', _dec, _orig)
for key, n in [('tpl+COV - COV', 'RbOne'), ('abp_o1+COV - rndp_o1+COV', 'RbFiveA'),
               ('abp_o1+COV - ppg_o1+COV', 'RbFiveB'), ('abp_o1+COV - tpl+COV', 'RbFiveC'),
               ('ppg_o1+COV - rndp_o1+COV', 'RbFivePpg'), ('ppg_s+COV - tpl+COV', 'RbPpgTpl'),
               ('ppg_s+COV - rnd_s+COV', 'RbPpgRnd')]:
    ci(SC[f'S2|{key}'], n)
_vs_tpl = {k: v for k, v in SC.items() if k.startswith('S2|') and k.endswith('+COV - tpl+COV')}
m('RbBestLo', sgn(min(v['lo'] for v in _vs_tpl.values())))
m('RbBestDiff', sgn(min(v['diff'] for v in _vs_tpl.values())))
SM = pd.read_csv(R / 'sens_metrics.csv'); SM = SM[SM.readout == 'robust'].set_index('features')
m('RbMaeCov', f'{SM.loc["COV"].mae:.2f}'); m('RbMaeTplC', f'{SM.loc["tpl+COV"].mae:.2f}')
m('RbRtwoPpgOne', f2(SM.loc['ppg_o1+COV'].r2))
for w, n in [('mom', 'Mom'), ('man', 'Man'), ('chr', 'Chr'), ('ppg_s', 'Ppgs')]:
    ci(SC[f'S4|{w} - tpl'], f'{n}TplAlone')
_ps = SC['S5|C5 per-seed MAE differences (+COV, standard read-out)']
for key, o, n in [('abp - rndp', 'o1', 'SeedA'), ('abp - ppg', 'o1', 'SeedB'), ('abp - ppg', 'o0', 'SeedBsec')]:
    v = [_ps[f'seed{s}|{o}'][key] for s in range(3)]
    m(f'{n}Min', sgn(min(v))); m(f'{n}Max', sgn(max(v)))
# ---- protocol amendment 7 (post hoc, 2026-12-09): every encoder minus its own random weights -----------
RF = json.load(open(R / 'random_fm_comparisons.json'))['comparisons']
for key, n in [('mom+COV - rnd_mom+COV', 'RfMom'), ('man+COV - rnd_man+COV', 'RfMan'),
               ('chr+COV - rnd_chr+COV', 'RfChr'), ('ppg_p+COV - rnd_s+COV', 'RfPpgp'),
               ('mom - rnd_mom', 'RfMomAlone'), ('rnd_man+COV - tpl+COV', 'RfRndManTpl')]:
    ci(RF[f'main|age|{key}'], n)
RM = pd.read_csv(R / 'random_fm_metrics.csv').set_index(['subset', 'features'])
for k, n in [('mom', 'Mom'), ('man', 'Man'), ('chr', 'Chr')]:
    m(f'MaeRnd{n}C', f'{RM.loc[("main", f"rnd_{k}+COV")].mae:.2f}')
Path(__file__).with_name('numbers.tex').write_text('% generated by paper_numbers.py, do not edit\n' + '\n'.join(lines) + '\n')
print(len(lines), 'macros', '(C5 pending)' if not c5.exists() else '(C5 included)')
