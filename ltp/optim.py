"""Muon (orthogonalised momentum for hidden matrices) and optimiser factory."""
import torch


def newton_schulz(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                buf = st.setdefault('buf', torch.zeros_like(p))
                buf.mul_(g['momentum']).add_(p.grad)
                u = p.grad.add(buf, alpha=g['momentum'])  # Nesterov
                u = newton_schulz(u)
                p.add_(u, alpha=-g['lr'] * max(1.0, p.shape[0] / p.shape[1]) ** 0.5)


def hidden_matrices(model):
    return [p for n, p in model.named_parameters() if p.dim() == 2 and n.startswith('blocks')]


def make_optimizers(model, kind, lr, beta2=0.95, wd=0.0, momentum=0.9, muon_lr=0.02):
    if kind == 'adamw':
        return [torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, beta2), weight_decay=wd)]
    if kind == 'muon':
        hid = hidden_matrices(model)
        ids = {id(p) for p in hid}
        rest = [p for p in model.parameters() if id(p) not in ids]
        return [Muon(hid, lr=muon_lr), torch.optim.AdamW(rest, lr=lr, betas=(0.9, beta2), weight_decay=wd)]
    if kind == 'sgdm':  # heavy ball: theta <- theta + beta (theta - theta_prev) - eta grad
        return [torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)]
    raise ValueError(kind)
