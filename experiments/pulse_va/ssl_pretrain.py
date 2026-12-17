"""C5 step 2: subject-positive-pair NT-Xent pretraining of PaPaGei-P's ResNet1D on ABP or PPG windows,
then frozen embeddings of the Hunan records. All settings are fixed in protocol.md (amendment 3).

Usage:  python ssl_pretrain.py --windows <pretrain_windows.npz> --prep ../results/pulse_va/prep.npz \
            --ckpt-dir <dir> --out ../results/pulse_va/c5_emb.npz
"""
import argparse, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from embed import CFG, ResNet1D

STEPS, BATCH, LR, WD, WARM, TAU, CROP = 4000, 256, 1e-3, 1e-4, 200, 0.1, 1000
T0 = time.time()


def net():
    return ResNet1D(**CFG, use_mt_regression=False, use_projection=False)


def augment(x, rng):
    """x [B, 1250] numpy -> [B, 1, CROP] tensor: random 8-s crop, re-standardise, scale, noise."""
    off = rng.integers(0, x.shape[1] - CROP + 1, len(x))
    v = np.stack([x[i, o:o + CROP] for i, o in enumerate(off)])
    v = (v - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + 1e-8)
    v = v * rng.uniform(0.8, 1.2, (len(v), 1)) + rng.normal(0, 0.05, v.shape)
    return torch.from_numpy(v.astype(np.float32))[:, None, :]


def nt_xent(z1, z2):
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    s = z @ z.T / TAU
    s.fill_diagonal_(float('-inf'))
    B = len(z1)
    target = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z.device)
    return F.cross_entropy(s, target)


@torch.no_grad()
def embed(model, x, dev):
    o0, o1 = [], []
    for i in range(0, len(x), 256):
        out, emb = model(torch.from_numpy(np.asarray(x[i:i + 256], np.float32))[:, None, :].to(dev))
        o0.append(out.float().cpu().numpy()); o1.append(emb.float().cpu().numpy())
    return np.concatenate(o0), np.concatenate(o1)


@torch.no_grad()
def retrieval_top1(model, W, subj, held, dev):
    """Held-out PulseDB subjects: does window A's nearest neighbour (among window Bs) belong to the same person?"""
    a, b = [], []
    for s in held:
        idx = np.where(subj == s)[0]
        if len(idx) >= 2:
            a.append(idx[0]); b.append(idx[len(idx) // 2])
    ea = F.normalize(torch.from_numpy(embed(model, W[a], dev)[1]), dim=1)
    eb = F.normalize(torch.from_numpy(embed(model, W[b], dev)[1]), dim=1)
    return float(((ea @ eb.T).argmax(1) == torch.arange(len(a))).float().mean()), len(a)


def train(W, subj, train_subj, held, seed, dev, log):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = net().to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / WARM if s < WARM else 0.5 * (1 + math.cos(math.pi * (s - WARM) / (STEPS - WARM))))
    by = {s: np.where(subj == s)[0] for s in train_subj}
    pool = np.array([s for s in train_subj if len(by[s]) >= 2])
    for step in range(STEPS):
        ss = rng.choice(pool, BATCH, replace=False)
        pair = np.array([rng.choice(by[s], 2, replace=False) for s in ss])
        x1, x2 = augment(W[pair[:, 0]], rng).to(dev), augment(W[pair[:, 1]], rng).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = nt_xent(model(x1)[0], model(x2)[0])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 200 == 0 or step == STEPS - 1:
            msg = f'[{step + 1}/{STEPS}] loss {loss.item():.3f}'
            if step % 1000 == 0 or step == STEPS - 1:
                model.eval(); top1, n = retrieval_top1(model, W, subj, held, dev); model.train()
                msg += f'  held-out same-subject top1 {top1:.3f} (n={n}, chance {1 / n:.3f})'
            log(msg)
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--windows', required=True); ap.add_argument('--prep', required=True)
    ap.add_argument('--ckpt-dir', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dev = 'cuda'
    D = np.load(a.windows); subj = D['subj']
    x_hunan = np.load(a.prep, allow_pickle=True)['x125_fs200']
    subjects = np.unique(subj)
    held = np.random.default_rng(0).choice(subjects, len(subjects) // 10, replace=False)
    train_subj = np.setdiff1d(subjects, held)
    ck = Path(a.ckpt_dir); ck.mkdir(parents=True, exist_ok=True)
    out = {}
    log = lambda m: print(f'{m}   [{time.time() - T0:.0f}s]', flush=True)
    log(f'windows {len(subj)}, subjects {len(subjects)} (train {len(train_subj)}, held-out {len(held)})')
    for seed in range(3):
        torch.manual_seed(seed)
        r = net().to(dev).eval()
        out[f'rndp_s{seed}_o0'], out[f'rndp_s{seed}_o1'] = embed(r, x_hunan, dev)
        for mod in ('abp', 'ppg'):
            log(f'=== pretrain {mod} seed {seed}')
            m = train(D[mod], subj, train_subj, held, seed, dev, log)
            torch.save(m.state_dict(), ck / f'{mod}_s{seed}.pt')
            out[f'{mod}_s{seed}_o0'], out[f'{mod}_s{seed}_o1'] = embed(m, x_hunan, dev)
    for k, v in out.items():
        assert np.isfinite(v).all(), k
    np.savez_compressed(a.out, **out)
    log(f'wrote {a.out}')


if __name__ == '__main__':
    main()
