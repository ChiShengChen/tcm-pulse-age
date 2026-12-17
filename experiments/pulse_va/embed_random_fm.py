"""Random-weight versions of the general time-series models (protocol amendment 7, descriptive).

MOMENT-1-large, Mantis-8M and Chronos-Bolt-base are built from the same configuration as the released models
but without loading their weights, so every parameter keeps the architecture's own initialisation:
  MOMENT       MOMENTPipeline(config) -> T5 encoder via the Hugging Face initialiser, patch embedding its own init
  Chronos-Bolt ChronosBoltModelForForecasting(config) -> post_init / _init_weights
  Mantis       Mantis8M() without from_pretrained -> PyTorch default initialisers
torch.manual_seed(seed) is set before each construction, seeds 0, 1, 2 (as for the random PaPaGei ResNet).
Inputs, the three 512-sample crops, z-scoring and crop averaging are those of embed.py.
Usage:  HF_HUB_OFFLINE=1 python embed_random_fm.py --prep ../results/pulse_va/prep.npz --out ../results/pulse_va/emb_random_fm.npz
"""
import argparse, json, time

import numpy as np
import torch

from embed import CTX, STARTS, crops

SEEDS = (0, 1, 2)


def same_arch(rand, pre, name):
    """The random model must have exactly the released model's parameters (names and shapes)."""
    a, b = rand.state_dict(), pre.state_dict()
    assert a.keys() == b.keys(), f'{name}: parameter names differ'
    assert all(a[k].shape == b[k].shape for k in a), f'{name}: parameter shapes differ'
    same = [k for k in a if a[k].is_floating_point() and torch.equal(a[k].float(), b[k].float())]
    print(f'  {name}: {len(a)} tensors match the released architecture; identical values in {len(same)} '
          f'({", ".join(same[:4])}{", ..." if len(same) > 4 else ""})', flush=True)


@torch.no_grad()
def chronos_random(c, seed):
    from chronos import BaseChronosPipeline
    from chronos.chronos_bolt import ChronosBoltModelForForecasting
    p = BaseChronosPipeline.from_pretrained('amazon/chronos-bolt-base', device_map='cpu')   # for the config only
    torch.manual_seed(seed)
    rand = ChronosBoltModelForForecasting(p.model.config).eval()
    same_arch(rand, p.model, f'chronos seed {seed}')
    p.model = rand
    n = len(c); flat = torch.from_numpy(c.reshape(-1, CTX))
    e = torch.cat([p.embed(flat[i:i + 128])[0].float().mean(1) for i in range(0, len(flat), 128)])
    return e.numpy().reshape(n, len(STARTS), -1).mean(1)


@torch.no_grad()
def moment_random(c, seed):
    from huggingface_hub import hf_hub_download
    from momentfm import MOMENTPipeline
    cfg = json.load(open(hf_hub_download('AutonLab/MOMENT-1-large', 'config.json')))
    torch.manual_seed(seed)
    m = MOMENTPipeline(config=cfg, model_kwargs={'task_name': 'embedding'})
    m.init(); m.eval()
    pre = MOMENTPipeline.from_pretrained('AutonLab/MOMENT-1-large', model_kwargs={'task_name': 'embedding'})
    pre.init()
    same_arch(m, pre, f'moment seed {seed}'); del pre
    n = len(c); flat = torch.from_numpy(c.reshape(-1, 1, CTX))
    mask = torch.ones(len(flat), CTX)
    e = torch.cat([m(x_enc=flat[i:i + 64], input_mask=mask[i:i + 64]).embeddings.float()
                   for i in range(0, len(flat), 64)])
    return e.numpy().reshape(n, len(STARTS), -1).mean(1)


def mantis_random(c, seed):
    from mantis.architecture import Mantis8M
    from mantis.trainer import MantisTrainer
    torch.manual_seed(seed)
    net = Mantis8M(device='cpu')
    same_arch(net, Mantis8M(device='cpu').from_pretrained('paris-noah/Mantis-8M'), f'mantis seed {seed}')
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
    c = crops(d['x125_fs200'])
    emb, t0, n = {}, time.time(), 3 * len(SEEDS)
    for name, fn in (('chr', chronos_random), ('mom', moment_random), ('man', mantis_random)):
        for s in SEEDS:
            k = f'rnd_{name}{s}'
            emb[k] = fn(c, s)
            v = emb[k]
            assert np.isfinite(v).all(), k
            print(f'[{len(emb)}/{n}] {k:10s} {v.shape}  constant dims {int((v.std(0) < 1e-8).sum())}  '
                  f'{time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(a.out, ids=d['ids'], **emb)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
