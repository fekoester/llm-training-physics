"""Separate what a network learned from the output prior it ended with.

For every saved model, fit one logit offset per frequency bucket (8 numbers, shared by the types in the
bucket; the loss weighting w ~ p^-alpha is near constant inside a bucket) on a held-out calibration set
(model frozen; the objective is convex in the offsets). Per-type offsets would overfit: rare types occur only a
few times in any calibration set. Then measure per-type excess loss on the usual eval set with
logits + b. A loss weighting w shifts the optimum of the output layer to q ~ w p; the fitted offset removes
that shift and any other miscalibration, so differences that remain are in the representation itself.

python -m ltp.calibrate run1 run2 ...   ->  calib.json (merged with earlier results)
"""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from .data import ZipfLanguage
from .model import GPT
from .analysis import buckets

torch.set_num_threads(1)
lang = ZipfLanguage(seed=0)
V, T = lang.V, 64
ev_x, ev_lp = lang.sample(2048, T, np.random.default_rng(12345))
ca_x, _ = lang.sample(1024, T, np.random.default_rng(777))


def logits_of(model, x):
    out = []
    with torch.no_grad():
        for i in range(0, x.shape[0], 256):
            out.append(model(torch.tensor(x[i:i + 256, :-1])).flatten(0, 1))
    return torch.cat(out)


p_emp = np.asarray(json.load(open('runs/adamw_lr2e-3_s0/log.json'))['p'])
bucket_of = torch.zeros(V, dtype=torch.long)
for i, g in enumerate(buckets(p_emp, 8)):
    bucket_of[torch.tensor(g)] = i
bucket_of[torch.tensor(p_emp == 0)] = 7  # types never seen in the frequency sample: rarest bucket


def fit_offset(lo, y, iters=100):
    c = torch.zeros(8, requires_grad=True)
    opt = torch.optim.LBFGS([c], lr=1, max_iter=iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lo + c[bucket_of], y)
        loss.backward()
        return loss
    opt.step(closure)
    return c.detach()[bucket_of]


def per_type(lo, y, lp):
    exc = (F.cross_entropy(lo, y, reduction='none') + lp).double()
    tot = torch.zeros(V, dtype=torch.float64).index_add_(0, y, exc)
    n = torch.zeros(V, dtype=torch.float64).index_add_(0, y, torch.ones_like(exc))
    return float(tot.sum() / n.sum()), (tot / n.clamp(min=1)).numpy()


res = json.load(open('calib.json')) if os.path.exists('calib.json') else {}
ey = torch.tensor(ev_x[:, 1:]).flatten()
elp = torch.tensor(ev_lp).flatten()
cy = torch.tensor(ca_x[:, 1:]).flatten()
for k in sys.argv[1:]:
    a = json.load(open(f'runs/{k}/log.json'))['args']
    model = GPT(V=V, d=a['d'], L=a['layers'], T=T)
    model.load_state_dict(torch.load(f'runs/{k}/model.pt'))
    model.eval()
    b = fit_offset(logits_of(model, ca_x), cy)
    lo = logits_of(model, ev_x)
    raw, per_raw = per_type(lo, ey, elp)
    cal, per_cal = per_type(lo + b, ey, elp)
    res[k] = dict(raw=raw, calibrated=cal, per_type_calibrated=per_cal.round(5).tolist(), bucket_offset=[float(b[bucket_of == i][0]) for i in range(8)])
    print(f'{k}: raw {raw:.4f}  calibrated {cal:.4f}', flush=True)
json.dump(res, open('calib.json', 'w'))
