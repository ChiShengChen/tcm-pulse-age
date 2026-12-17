"""Frozen foundation-model embeddings of each subject's record (CPU is enough: 226 inputs).

PaPaGei-S / -P / random-init S see the whole 125 Hz record; Chronos-Bolt, MOMENT and Mantis see
three 512-sample crops (starts 0, 369, 738), each z-scored, and their embeddings are averaged.
Usage:  HF_HUB_OFFLINE=1 python embed.py --prep ../results/pulse_va/prep.npz --out ../results/pulse_va/emb.npz
Run with physio-scale's venv (chronos-forecasting, momentfm, mantis-tsfm installed).
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
import torch

PAPAGEI = Path('/media/meow/Data_B/eeg_fm_survey_cache/papagei')
sys.path.insert(0, str(PAPAGEI / 'repo'))
from models.resnet import ResNet1D, ResNet1DMoE  # noqa: E402  (read before use: torch/numpy/sklearn only)

CFG = dict(in_channels=1, base_filters=32, kernel_size=3, stride=2, groups=1, n_block=18, n_classes=512)
STARTS, CTX = (0, 369, 738), 512


def load(model, name):
    sd = torch.load(PAPAGEI / 'weights' / name, map_location='cpu', weights_only=True)
    model.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}, strict=True)
    return model.eval()


@torch.no_grad()
def run_papagei(model, x):
    out = []
    for i in range(0, len(x), 64):
        out.append(model(torch.from_numpy(np.asarray(x[i:i + 64], np.float32))[:, None, :])[0].numpy())
    return np.concatenate(out)


def crops(x):
    c = np.stack([x[:, s:s + CTX] for s in STARTS], 1)          # [n, 3, 512]
    c = c - c.mean(-1, keepdims=True)
    return (c / (c.std(-1, keepdims=True) + 1e-8)).astype(np.float32)


@torch.no_grad()
def chronos(c):
    from chronos import BaseChronosPipeline
    p = BaseChronosPipeline.from_pretrained('amazon/chronos-bolt-base', device_map='cpu')
    n = len(c); flat = torch.from_numpy(c.reshape(-1, CTX))
    e = torch.cat([p.embed(flat[i:i + 128])[0].float().mean(1) for i in range(0, len(flat), 128)])
    return e.numpy().reshape(n, len(STARTS), -1).mean(1)


@torch.no_grad()
def moment(c):
    from momentfm import MOMENTPipeline
    m = MOMENTPipeline.from_pretrained('AutonLab/MOMENT-1-large', model_kwargs={'task_name': 'embedding'})
    m.init(); m.eval()
    n = len(c); flat = torch.from_numpy(c.reshape(-1, 1, CTX))
    mask = torch.ones(len(flat), CTX)
    e = torch.cat([m(x_enc=flat[i:i + 64], input_mask=mask[i:i + 64]).embeddings.float()
                   for i in range(0, len(flat), 64)])
    return e.numpy().reshape(n, len(STARTS), -1).mean(1)


def mantis(c):
    from mantis.architecture import Mantis8M
    from mantis.trainer import MantisTrainer
    net = Mantis8M(device='cpu').from_pretrained('paris-noah/Mantis-8M')
    t = MantisTrainer(device='cpu', network=net)
    n = len(c)
    e = np.asarray(t.transform(c.reshape(-1, 1, CTX), batch_size=256))
    return e.reshape(n, len(STARTS), -1).mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    d = np.load(a.prep, allow_pickle=True)
    x200 = d['x125_fs200']
    xs = {'fs150': np.stack(d['x125_fs150']), 'fs250': np.stack(d['x125_fs250'])}
    emb, t0 = {}, time.time()

    def log(k):
        print(f'[{len(emb)}/12] {k:14s} {emb[k].shape}  {time.time() - t0:.0f}s', flush=True)

    s = load(ResNet1DMoE(**CFG, n_experts=3), 'papagei_s.pt')
    emb['ppg_s'] = run_papagei(s, x200); log('ppg_s')
    for k, x in xs.items():
        emb[f'ppg_s_{k}'] = run_papagei(s, x); log(f'ppg_s_{k}')
    # the released papagei_p.pt holds a 'dense' head and no projector
    p = load(ResNet1D(**CFG, use_mt_regression=False, use_projection=False), 'papagei_p.pt')
    emb['ppg_p'] = run_papagei(p, x200); log('ppg_p')
    for seed in range(3):
        torch.manual_seed(seed)
        emb[f'rnd_s{seed}'] = run_papagei(ResNet1DMoE(**CFG, n_experts=3).eval(), x200); log(f'rnd_s{seed}')
    c = crops(x200)
    emb['chr'] = chronos(c); log('chr')
    emb['mom'] = moment(c); log('mom')
    emb['man'] = mantis(c); log('man')
    for k, v in emb.items():
        assert np.isfinite(v).all(), k
    np.savez_compressed(a.out, ids=d['ids'], **emb)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
