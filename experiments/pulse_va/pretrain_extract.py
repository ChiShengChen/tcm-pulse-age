"""C5 step 1: unlabeled ABP + PPG windows (same windows) from 1,000 VitalDB subjects not used in C4.

Usage:  python pretrain_extract.py --c4 ../results/pulse_va/pulsedb_raw.npz \
            --out /media/meow/Data_B/eeg_fm_survey_cache/pulse_va/pretrain_windows.npz
"""
import argparse, io, time
from pathlib import Path

import h5py
import numpy as np

from data import bandpass, zs
from splitzip import open_split_zip

ZIP = '/mnt/nas_eeg/EEG-FM-Bench/downloads/physiology/pulsedb/files/Segment_Files/PulseDB_Vital/PulseDB_Vital.zip.001'
N, SEED, PER, FS = 1000, 20261208, 40, 125


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--c4', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    used = set(np.load(a.c4)['subject'])
    z = open_split_zip(ZIP)
    members = sorted(i.filename for i in z.infolist()
                     if i.filename.endswith('.mat') and i.filename.split('/')[-1][:-4] not in used)
    pick = sorted(np.random.default_rng(SEED).choice(members, N, replace=False))
    abp, ppg, subj, t0 = [], [], [], time.time()
    for k, name in enumerate(pick):
        f = h5py.File(io.BytesIO(z.read(name)), 'r')
        g = f['Subj_Wins']
        is_ref = g['Age'].dtype == h5py.ref_dtype
        n = max(g['Age'].shape) if is_ref else 1

        def val(key, i):
            ds = g[key]
            if ds.dtype == h5py.ref_dtype:
                return f[ds[0, i] if ds.shape[0] == 1 else ds[i, 0]][()]
            return ds[()]
        inc = [i for i in range(n) if val('IncludeFlag', i).flatten()[0] == 1]
        sel = sorted({inc[j] for j in np.linspace(0, len(inc) - 1, min(PER, len(inc))).round().astype(int)}) if inc else []
        got = 0
        for i in sel:
            pa, pp = val('ABP_Raw', i).flatten().astype(float), val('PPG_Raw', i).flatten().astype(float)
            if len(pa) != 1250 or len(pp) != 1250 or not (np.isfinite(pa).all() and np.isfinite(pp).all()):
                continue
            if pa.std() < 1e-6 or pp.std() < 1e-6:
                continue
            abp.append(zs(bandpass(pa, FS)).astype(np.float32)); ppg.append(zs(bandpass(pp, FS)).astype(np.float32))
            subj.append(k); got += 1
        print(f'[{k + 1}/{N}] {name.split("/")[-1]}  windows kept {got}  total {len(subj)}  {time.time() - t0:.0f}s', flush=True)
    np.savez(a.out, abp=np.stack(abp), ppg=np.stack(ppg), subj=np.array(subj),
             names=np.array([p.split('/')[-1][:-4] for p in pick]))
    print('wrote', a.out, len(subj), 'windows from', len(set(subj)), 'subjects')


if __name__ == '__main__':
    main()
