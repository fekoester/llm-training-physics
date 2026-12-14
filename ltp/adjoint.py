"""Backprop is the costate equation of the depth action.

Discrete action over the residual stream x_0 .. x_L (blocks f_l):
  S = l(x_L) + sum_l lambda_{l+1} . (x_{l+1} - x_l - f_l(x_l, theta_l))
  dS/dlambda_{l+1} = 0  ->  x_{l+1} = x_l + f_l(x_l, theta_l)              (forward pass)
  dS/dx_L = 0           ->  lambda_L = -dl/dx_L
  dS/dx_l = 0           ->  lambda_l = lambda_{l+1} + (df_l/dx_l)^T lambda_{l+1}   (backprop)
  dS/dtheta_l           =  -(df_l/dtheta_l)^T lambda_{l+1} = dl/dtheta_l on shell
This script integrates the costate recursion by hand, one vector-Jacobian product per block, and compares
the resulting weight gradients and the action's value with PyTorch's backprop.
"""
import json, sys
import torch
import torch.nn.functional as F
from .model import GPT

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
V, T = 1024, 64
model = GPT(V=V, d=128, L=int(sys.argv[1]) if len(sys.argv) > 1 else 4, T=T)
idx = torch.randint(0, V, (8, T + 1))
x_in, y = idx[:, :-1], idx[:, 1:]


def head_loss(xL):
    return F.cross_entropy(model.head(model.ln(xL)).flatten(0, 1), y.flatten())


# reference: autograd backprop
model.zero_grad()
loss = F.cross_entropy(model(x_in).flatten(0, 1), y.flatten())
loss.backward()
ref = {n: p.grad.clone() for n, p in model.named_parameters()}

# forward pass = stationarity in lambda
xs = [(model.emb(x_in) + model.pos[:T]).detach()]
for b in model.blocks:
    xs.append((xs[-1] + b.residual(xs[-1])).detach())

# terminal condition
xL = xs[-1].clone().requires_grad_(True)
lam = -torch.autograd.grad(head_loss(xL), xL)[0]
grads = {}
# costate recursion, depth backwards
for l in reversed(range(len(model.blocks))):
    b = model.blocks[l]
    xl = xs[l].clone().requires_grad_(True)
    f = b.residual(xl)
    params = list(b.parameters())
    vjp = torch.autograd.grad(f, [xl] + params, grad_outputs=lam)
    for (n, _), g in zip(b.named_parameters(), vjp[1:]):
        grads[f'blocks.{l}.{n}'] = -g  # dl/dtheta = -(df/dtheta)^T lambda
    lam = lam + vjp[0]

# the action on shell equals the loss (constraint terms vanish)
S = head_loss(xs[-1]).item()
rel = max(((grads[n] - ref[n]).norm() / ref[n].norm()).item() for n in grads)
out = dict(layers=len(model.blocks), loss=loss.item(), action_on_shell=S, max_rel_grad_diff=rel, n_tensors=len(grads))
print(json.dumps(out))
