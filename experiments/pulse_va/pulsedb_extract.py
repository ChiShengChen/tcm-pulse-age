"""C4 positive control, step 1: pull one 10-s window (PPG + radial ABP) for 300 random VitalDB subjects.

Usage:  python pulsedb_extract.py --out ../results/pulse_va/pulsedb_raw.npz
"""
import argparse, io, sys, time

import h5py
import numpy as np

from splitzip import open_split_zip

ZIP = '/mnt/nas_eeg/EEG-FM-Bench/downloads/physiology/pulsedb/files/Segment_Files/PulseDB_Vital/PulseDB_Vital.zip.001'
N, SEED = 300, 20261207


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    out = ap.parse_args().out
    z = open_split_zip(ZIP)
    members = sorted(i.filename for i in z.infolist() if i.filename.endswith('.mat'))
    pick = sorted(np.random.default_rng(SEED).choice(members, N, replace=False))
    rows, t0 = [], time.time()
    for k, name in enumerate(pick):
        f = h5py.File(io.BytesIO(z.read(name)), 'r')
        g = f['Subj_Wins']
        is_ref = g['Age'].dtype == h5py.ref_dtype
        n = max(g['Age'].shape) if is_ref else 1   # a one-window struct stores its fields inline

        def val(key, i):
            ds = g[key]
            if ds.dtype == h5py.ref_dtype:
                return f[ds[0, i] if ds.shape[0] == 1 else ds[i, 0]][()]
            return ds[()]
        inc = [i for i in range(n) if val('IncludeFlag', i).flatten()[0] == 1]
        if not inc:
            print(f'[{k + 1}/{N}] {name}: no included window, skipped', flush=True); continue
        i = inc[len(inc) // 2]
        sex = ''.join(map(chr, val('Gender', i).flatten()))
        rows.append(dict(
            subject=name.split('/')[-1][:-4], win=i, n_included=len(inc),
            age=float(val('Age', i).flatten()[0]), bmi=float(val('BMI', i).flatten()[0]),
            male=float(sex.upper().startswith('M')), sbp=float(val('SegSBP', i).flatten()[0]),
            dbp=float(val('SegDBP', i).flatten()[0]),
            ppg=val('PPG_Raw', i).flatten().astype(np.float32), abp=val('ABP_Raw', i).flatten().astype(np.float32)))
        print(f'[{k + 1}/{N}] {name}  windows {n} included {len(inc)}  {time.time() - t0:.0f}s', flush=True)
    keys = [k for k in rows[0] if k not in ('ppg', 'abp')]
    np.savez_compressed(out, **{k: np.array([r[k] for r in rows]) for k in keys},
                        ppg=np.stack([r['ppg'] for r in rows]), abp=np.stack([r['abp'] for r in rows]))
    print('wrote', out, len(rows), 'subjects')


if __name__ == '__main__':
    main()
