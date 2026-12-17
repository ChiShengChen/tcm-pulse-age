"""Write ga_data.json for make_ga.py. Every number and every result claim in the graphical abstract comes from here.

Sources: ../numbers.tex (paper macros), experiments/results/pulse_va (prep.npz, c5_comparisons.json),
the C5 pretraining windows and scripts. Rerun after C5 finishes, then rerun make_ga.py.
Usage:  python export_ga_data.py
"""
import json, re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RES = ROOT / 'experiments' / 'results' / 'pulse_va'
SRC = ROOT / 'experiments' / 'pulse_va'
WINDOWS = Path('/media/meow/Data_B/eeg_fm_survey_cache/pulse_va/pretrain_windows.npz')

mac = {}
for line in open(HERE.parent / 'numbers.tex'):
    m = re.match(r'\\newcommand\{\\(\w+)\}\{(.*)\}$', line.strip())
    if m:
        v = m.group(2).replace('\\textminus{}', '\u2212').replace('{,}', ',')
        mac[m.group(1)] = None if '??' in v else v

KEYS = ['MaeMedian', 'MaeCov', 'RtwoCov', 'MaeTplC', 'RtwoTplC', 'CADiff', 'CALo', 'CAHi', 'MaeMomC', 'MaeManC',
        'MaeChrC', 'MaePpgsC', 'MaeRndC', 'MomTplDiff', 'MomTplLo', 'MomTplHi', 'ManTplDiff', 'ManTplLo', 'ManTplHi',
        'ChrTplDiff', 'ChrTplLo', 'ChrTplHi', 'CBaDiff', 'CBaLo', 'CBaHi', 'CBbDiff', 'CBbLo', 'CBbHi', 'LkRtwoCyc',
        'LkRtwoSdCyc', 'LkRtwoSub', 'LkRtwoSdSub', 'LkMaeCyc', 'LkMaeSub', 'LkShared', 'PdbN', 'PdbPpgDiff', 'PdbPpgLo',
        'PdbPpgHi', 'AgeMedian', 'AgeMin', 'AgeMax', 'NParamM']
numbers = {k: mac[k] for k in KEYS}
numbers['n_main'] = 223

# real waveforms: one 10-s record and age-group mean beats
p = np.load(RES / 'prep.npz', allow_pickle=True)
keep, age, tpl = p['keep'], p['age'], p['tpl'][:, :128]
templates = {}
for name, sel in [('age 20-29', (age >= 20) & (age < 30) & keep), ('age 50-69', (age >= 50) & keep)]:
    templates[name] = {'n': int(sel.sum()), 'mean': tpl[sel].mean(0).round(4).tolist(),
                       'sd': tpl[sel].std(0).round(4).tolist()}
cand = np.where(keep & (p['n_beats'] == 12))[0]
i = cand[np.argmin(abs(age[cand] - 35))]
raw = {'fs_hz': 125, 'seconds': 10,
       'note': 'band-passed, z-scored record of one participant (age withheld), resampled from inferred 200 Hz to 125 Hz',
       'signal': p['x125_fs200'][i].round(4).tolist()}

# neural-network experiments
line =next(l for l in (SRC / 'ssl_pretrain.py').read_text().splitlines() if l.startswith('STEPS, BATCH'))
names, vals = line.split('=')
const = dict(zip([n.strip() for n in names.split(',')], [v.strip() for v in vals.split(',')]))
ex = next(l for l in (SRC / 'pretrain_extract.py').read_text().splitlines() if l.startswith('N, SEED, PER'))
per = dict(zip(['N', 'SEED', 'PER', 'FS'], [v.strip() for v in ex.split('=')[1].split(',')]))['PER']
W = np.load(WINDOWS)
pretrain = {'source': 'PulseDB (VitalDB surgical patients), disjoint from the positive-control patients',
            'n_patients': f'{len(W["names"]):,}', 'n_windows': f'{len(W["subj"]):,}', 'max_windows_per_patient': per,
            'window_s': 10, 'fs_hz': 125, 'steps': f'{int(const["STEPS"]):,}', 'batch': const['BATCH'],
            'tau': const['TAU'], 'seeds': 3, 'params_m': mac['NParamM'],
            'objective': 'contrastive (NT-Xent): two windows of the same patient form a positive pair',
            'signals': ['radial arterial pressure (ABP)', 'finger PPG'],
            'after': 'encoder frozen; pooled 512-d features + BP, BMI, sex -> ridge, same evaluation as all encoders'}
encoders = [
    {'name': 'PaPaGei-S', 'group': 'public, pretrained', 'note': 'PPG foundation model (ResNet + mixture of experts)'},
    {'name': 'MOMENT-1-large', 'group': 'public, pretrained', 'note': 'general time-series foundation model'},
    {'name': 'Mantis-8M', 'group': 'public, pretrained', 'note': 'general time-series foundation model'},
    {'name': 'Chronos-Bolt-base', 'group': 'public, pretrained', 'note': 'general time-series foundation model'},
    {'name': 'Random-init ResNet', 'group': 'untrained control', 'note': 'PaPaGei-S architecture, random weights, 3 seeds'},
    {'name': 'Pressure-pretrained ResNet', 'group': 'pretrained here on PulseDB',
     'note': f'{mac["NParamM"]}M-parameter ResNet1D, contrastive pretraining on arterial pressure; PPG twin as control'},
]


def row(label, key, group):
    d, lo, hi = mac[key + 'Diff'], mac[key + 'Lo'], mac[key + 'Hi']
    return {'label': label, 'group': group, 'diff': d, 'lo': lo, 'hi': hi, 'pending': d is None}


vs_random = [row('PaPaGei-S (PPG, public)', 'CBa', 'public, pretrained'),
             row('PPG-pretrained ResNet (here)', 'FivePpg', 'pretrained here on PulseDB'),
             row('Pressure-pretrained ResNet (here)', 'FiveA', 'pretrained here on PulseDB')]
vs_mean_beat = [row('MOMENT', 'MomTpl', 'public, pretrained'), row('Mantis', 'ManTpl', 'public, pretrained'),
                row('Chronos', 'ChrTpl', 'public, pretrained'), row('PaPaGei-S', 'CBb', 'public, pretrained'),
                row('Pressure-pretrained (pooled layer)', 'FiveC', 'pretrained here on PulseDB')]

# result claims follow the protocol's pre-specified outcome mapping (protocol.md amendment 3)
c5 = RES / 'c5_comparisons.json'
if c5.exists():
    dec = json.load(open(c5))['decisions']
    a = next(v for k, v in dec.items() if k.startswith('C5a'))
    b = next(v for k, v in dec.items() if k.startswith('C5b'))
    c = next(v for k, v in dec.items() if k.startswith('C5c'))
    if c:
        claim = 'Pressure-domain pretraining beat the mean beat'
    elif a and b:
        claim = 'Pressure pretraining helped, but did not beat the mean beat'
    elif a:
        # 2026-12-07, after C5: was 'Pretraining beat random weights, but not the mean beat'. C5a is about
        # pressure pretraining only (PPG pretraining did not beat random weights), and C5b failed, so the
        # wording now names the signal and the PPG comparison. Same outcome branch, more precise words.
        claim = 'Pressure pretraining beat random weights, not PPG pretraining or the mean beat'
    elif b:
        claim = 'Pressure beat PPG pretraining, but neither beat random weights'
    else:
        claim = 'No neural network beat the mean beat, even with pressure pretraining'
    c5_status = {'available': True, 'C5a_beats_random': a, 'C5b_beats_ppg_pretraining': b, 'C5c_beats_mean_beat': c}
else:
    claim = 'No public foundation model beat the mean beat'
    c5_status = {'available': False, 'label_while_pending': 'pressure pretraining: running'}

nn = {'claim': claim, 'c5': c5_status, 'encoders': encoders, 'pretraining': pretrain,
      'vs_random_weights': {'title': 'Pretrained minus same architecture with random weights',
                            'unit': 'ΔMAE (y), both + BP, BMI, sex', 'rows': vs_random},
      'vs_mean_beat': {'title': 'Encoder minus mean beat', 'unit': 'ΔMAE (y), both + BP, BMI, sex', 'rows': vs_mean_beat},
      'pipeline': ['10-s pulse, 125 Hz', 'frozen encoder', '512-d embedding', '+ BP, BMI, sex', 'ridge', 'age']}

old = json.load(open(HERE / 'ga_data.json')) if (HERE / 'ga_data.json').exists() else {}
figure_context = old.get('figure_context') or {
    'evaluation': {'cv_folds': 5, 'cv_repeats': 10, 'ci_percent': 95, 'original_pipeline_people': 226,
                   'original_pipeline_splits': 20},
    'audit': {'inferred_sampling_hz': 200, 'stated_sampling_hz': 1000,
              'shared_waveform': 'one waveform shared by two people',
              'mismatched_label': 'one label mismatch between files'},
    'citation': 'Tang et al., Sci. Data 12:1274 (2025), CC BY 4.0'}
out = {'numbers': numbers, 'figure_context': figure_context, 'nn': nn,
       'template_time_s': (np.arange(128) / 127 * 0.8 - 0.25).round(4).tolist(),
       'template_note': 'mean beat: peak-aligned beats from 0.25 s before to 0.55 s after each systolic peak, each '
                        'min-max normalised, 128 points, averaged per person then per age group',
       'templates': templates, 'raw_example': raw}
json.dump(out, open(HERE / 'ga_data.json', 'w'), indent=1, ensure_ascii=False)
print('wrote ga_data.json; C5 available:', c5_status['available'], '| claim:', claim)
