"""Train on the synthetic language; log exact per-token-type excess loss and exposure counts.

python -m ltp.train --out runs/base --opt adamw --lr 2e-3 --steps 4000 [--weight-alpha 0.5] [--switch-step N]
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from .data import ZipfLanguage
from .model import GPT
from .optim import make_optimizers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--opt', default='adamw')
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--muon-lr', type=float, default=0.02)
    ap.add_argument('--beta2', type=float, default=0.95)
    ap.add_argument('--momentum', type=float, default=0.9)
    ap.add_argument('--d', type=int, default=128)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--weight-alpha', type=float, default=0.0, help='loss weight w_v ~ p_v^-alpha')
    ap.add_argument('--switch-step', type=int, default=-1, help='turn the weighting off at this step')
    ap.add_argument('--evals', type=int, default=40)
    ap.add_argument('--dense-after-switch', type=int, default=0, help='also evaluate every 5 steps for this many steps after the switch')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--ckpt-every', type=int, default=500, help='save a resumable checkpoint every N steps')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    lang = ZipfLanguage(seed=0)  # the language is fixed; only the training stream depends on --seed
    V, T = lang.V, 64
    # fixed evaluation set and empirical token frequencies
    ev_x, ev_lp = lang.sample(2048, T, np.random.default_rng(12345))
    freq = np.bincount(lang.sample(20000, T, np.random.default_rng(999))[0][:, 1:].ravel(), minlength=V)
    p = freq / freq.sum()
    w = np.ones(V)
    if a.weight_alpha:
        w = np.maximum(p, 1e-7) ** -a.weight_alpha
        w /= (p * w).sum()  # natural-average weight 1
    w_t = torch.tensor(w, dtype=torch.float32)
    logw = torch.log(w_t)
    torch.manual_seed(a.seed)
    model = GPT(V=V, d=a.d, L=a.layers, T=T)
    opts = make_optimizers(model, a.opt, a.lr, a.beta2, momentum=a.momentum, muon_lr=a.muon_lr)
    base_lrs = [[g['lr'] for g in o.param_groups] for o in opts]
    rng = np.random.default_rng(1000 + a.seed)
    counts = np.zeros(V, np.int64)
    ev_steps = {int(round(x)) for x in np.geomspace(10, a.steps, a.evals)} | {a.steps}
    if a.switch_step > 0:  # resolve the relaxation after the weighting is switched off
        ev_steps |= set(range(a.switch_step, a.steps + 1, 100))
        ev_steps |= set(range(a.switch_step, min(a.steps, a.switch_step + a.dense_after_switch) + 1, 5))
    ev_steps = sorted(ev_steps)
    ex, ey, elp = torch.tensor(ev_x[:, :-1]), torch.tensor(ev_x[:, 1:]), torch.tensor(ev_lp)
    log = dict(args=vars(a), p=p.tolist(), weights=w.tolist(), evals=[])
    nparams = sum(q.numel() for q in model.parameters())
    t0 = time.time()

    def evaluate(step):
        model.eval()
        tot = torch.zeros(V, dtype=torch.float64)
        n = torch.zeros(V, dtype=torch.float64)
        totc = torch.zeros(V, dtype=torch.float64)
        with torch.no_grad():
            for i in range(0, ex.shape[0], 256):
                logits = model(ex[i:i + 256]).flatten(0, 1)
                yy = ey[i:i + 256].flatten()
                lo = F.cross_entropy(logits, yy, reduction='none')
                exc = (lo + elp[i:i + 256].flatten()).double()  # excess over the true log-prob
                tot.index_add_(0, yy, exc)
                n.index_add_(0, yy, torch.ones_like(exc))
                if a.weight_alpha:  # undo the weighted objective's bias q ~ w p: logits - log w
                    loc = F.cross_entropy(logits - logw, yy, reduction='none')
                    totc.index_add_(0, yy, (loc + elp[i:i + 256].flatten()).double())
        model.train()
        per = (tot / n.clamp(min=1)).numpy()
        rec = dict(step=step, tokens=step * a.batch * T, excess=float(tot.sum() / n.sum()),
                   per_type=per.round(5).tolist(), counts=counts.tolist(), time=time.time() - t0)
        if a.weight_alpha:
            rec['excess_corrected'] = float(totc.sum() / n.sum())
            rec['per_type_corrected'] = (totc / n.clamp(min=1)).numpy().round(5).tolist()
        log['evals'].append(rec)
        print(f"step {step} excess {rec['excess']:.4f} t {rec['time']:.0f}s", flush=True)

    ckpt = os.path.join(a.out, 'ckpt.pt')
    start = 1
    if os.path.exists(ckpt):  # resume an interrupted run exactly where its last checkpoint left it
        c = torch.load(ckpt, weights_only=False)
        model.load_state_dict(c['model'])
        for o, sd in zip(opts, c['opts']):
            o.load_state_dict(sd)
        rng.bit_generator.state = c['rng']
        torch.set_rng_state(c['torch_rng'])
        counts[:] = c['counts']
        log['evals'] = c['evals']
        t0 = time.time() - c['elapsed']
        start = c['step'] + 1
        print(f'resumed at step {start}', flush=True)

    for step in range(start, a.steps + 1):
        x, _ = lang.sample(a.batch, T, rng)
        xb, yb = torch.tensor(x[:, :-1]), torch.tensor(x[:, 1:])
        counts += np.bincount(x[:, 1:].ravel(), minlength=V)
        lo = F.cross_entropy(model(xb).flatten(0, 1), yb.flatten(), reduction='none')
        weighted = a.weight_alpha and (a.switch_step < 0 or step <= a.switch_step)
        loss = (lo * w_t[yb.flatten()]).mean() if weighted else lo.mean()
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        s = min(1.0, step / a.warmup)
        for o, bl in zip(opts, base_lrs):
            for g, l0 in zip(o.param_groups, bl):
                g['lr'] = l0 * s
            o.step()
        if step in ev_steps:
            evaluate(step)
        if a.ckpt_every and step % a.ckpt_every == 0 and step < a.steps:
            torch.save(dict(model=model.state_dict(), opts=[o.state_dict() for o in opts],
                            rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                            counts=counts.copy(), evals=log['evals'], elapsed=time.time() - t0, step=step),
                       ckpt + '.tmp')
            os.replace(ckpt + '.tmp', ckpt)
    log['params'] = nparams
    with open(os.path.join(a.out, 'log.json'), 'w') as f:
        json.dump(log, f)
    torch.save(model.state_dict(), os.path.join(a.out, 'model.pt'))
    if os.path.exists(ckpt):
        os.remove(ckpt)


if __name__ == '__main__':
    main()
