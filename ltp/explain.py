"""Explanatory figures (no training logs needed).  python -m ltp.explain

figs/language.png   how the synthetic language generates a token, its Zipf spectrum, a sample sequence
figs/two_times.png  the two times: computing in depth (forward / costate) and learning in training time
                    (gradient flow vs heavy ball on a curved valley, the same comparison as section 6)
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from .data import ZipfLanguage
from .analysis import buckets

os.makedirs('figs', exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
GREEN, OCHRE, RED, SAGE, INK, GREY = '#315d51', '#c9a14a', '#b4533c', '#7fa79a', '#1d2421', '#8a8f8c'
RULE_COL = {'copy': RED, 'succ': GREEN, 'zipf': OCHRE}


def box(ax, x, y, w, h, text, fc, ec=None, fs=9.5, color=INK, weight='normal', pad=0.012, rs=0.025):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f'round,pad={pad},rounding_size={rs}',
                                fc=fc, ec=ec or fc, lw=1.2))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, color=color, weight=weight, linespacing=1.35)


def arrow(ax, a, b, col=INK, lw=1.3, rad=0.0, ms=12, ls='-'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=ms, color=col, lw=lw,
                                 connectionstyle=f'arc3,rad={rad}', linestyle=ls, shrinkA=2, shrinkB=2))


def sample_with_rules(lang, T, rng):
    """One sequence from the same process as ZipfLanguage.sample, recording which rule produced each token."""
    x = [int(rng.choice(lang.V, p=lang.unigram))]
    rules, last = ['zipf'], {}
    for t in range(T):
        cur = x[-1]
        prev = last.get(cur)
        last[cur] = t
        if prev is not None and rng.random() < lang.rho:
            x.append(x[prev + 1]); rules.append('copy')
            continue
        if rng.random() < lang.alpha:
            k = rng.choice(len(lang.succ_w), p=lang.succ_w)
            x.append(int(lang.succ[cur, k])); rules.append('succ')
        else:
            x.append(int(rng.choice(lang.V, p=lang.unigram))); rules.append('zipf')
    return x, rules


# ---------------------------------------------------------------- language.png
lang = ZipfLanguage()
fig = plt.figure(figsize=(12.5, 7.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1], width_ratios=[1.3, 1], hspace=0.32, wspace=0.16)

# A: the generative rule
ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
ax.set_title('How the next token is chosen', fontsize=12, loc='left')
box(ax, 0.13, 0.5, 0.2, 0.17, 'current token\n$x_t$', '#e9ece9', weight='bold')
rows = [(0.82, RED, 'copy', 'prob. 0.2 *',
         'repeat the token that followed $x_t$\nlast time (induction rule)'),
        (0.5, GREEN, 'successor', 'prob. 0.48',
         'one of 4 fixed successors of $x_t$,\nweights 0.5 / 0.25 / 0.15 / 0.10'),
        (0.18, OCHRE, 'Zipf', 'prob. 0.32',
         'a fresh draw from the whole\nvocabulary, $p_v \\propto 1/v$')]
for y, col, name, prob, what in rows:
    arrow(ax, (0.235, 0.5), (0.425, y), col=col, lw=1.8)
    box(ax, 0.515, y, 0.165, 0.17, f'{name}\n' + r'$\mathregular{' + prob.replace(' ', r'\ ') + '}$', col,
        color='white', weight='bold', fs=9.5)
    ax.text(0.62, y, what, fontsize=9, va='center', color=INK, linespacing=1.35)
ax.text(0.0, 0.0, '* only if $x_t$ occurred earlier in the sequence; otherwise successor 0.6, Zipf 0.4',
        fontsize=8.5, color=GREY, va='bottom')

# B: Zipf spectrum with the 8 frequency buckets
ax = fig.add_subplot(gs[0, 1])
p = lang.unigram
g = buckets(p, 8)
cm = plt.cm.viridis(np.linspace(0, 0.92, len(g)))
r = np.arange(1, lang.V + 1)
for gi, col in zip(g, cm):
    ax.plot(r[gi], p[gi], 'o', ms=2.6, color=col)
    ax.axvspan(r[gi].min() - 0.5, r[gi].max() + 0.5, color=col, alpha=0.08, lw=0)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('rank v of the token type'); ax.set_ylabel('unigram frequency $p_v$')
ax.set_title('1024 types, Zipf frequencies, 8 buckets', fontsize=12, loc='left')
n_tok = 16.4e6
ax.annotate(f'most frequent type: ≈ {p[0] * n_tok / 1e6:.1f} M\noccurrences in 16 M training tokens', (1, p[0]),
            (0.3, 0.985), textcoords='axes fraction', fontsize=8.5, va='top',
            arrowprops=dict(arrowstyle='-', color=GREY, lw=0.8, shrinkB=4))
ax.annotate(f'rarest type: ≈ {p[-1] * n_tok / 1e3:.0f} k', (lang.V, p[-1]), (0.45, 0.1), textcoords='axes fraction',
            fontsize=8.5, va='center', arrowprops=dict(arrowstyle='-', color=GREY, lw=0.8, shrinkB=4))
ax.text(0.97, 0.62, 'colour = frequency\nbucket, the same in\nevery later figure', transform=ax.transAxes,
        ha='right', va='top', fontsize=8.3, color=GREY)

# C: a sample sequence, coloured by the rule that produced each token
ax = fig.add_subplot(gs[1, :]); ax.axis('off')
ax.set_title('A sample sequence (first 30 of 64 tokens); colour = the rule that produced the token, '
             'arcs = copies', fontsize=12, loc='left')
rng = np.random.default_rng(3)
best = None
for s in range(200):  # pick a short sample that shows all three rules including a copy early on
    xs, rs = sample_with_rules(lang, 29, np.random.default_rng(s))
    if rs.count('copy') >= 2 and best is None:
        best = (xs, rs)
xs, rs = best
W = 1 / 30.5
ax.set_xlim(0, 1); ax.set_ylim(-0.15, 1.05)
pos = {}
for i, (tkn, rule) in enumerate(zip(xs, rs)):
    xc = (i + 0.75) * W
    fc = '#e9ece9' if i == 0 else RULE_COL[rule]
    box(ax, xc, 0.32, W * 0.84, 0.3, str(tkn), fc, color=INK if i == 0 else 'white', fs=8.5, weight='bold', pad=0, rs=0.006)
    pos.setdefault(tkn, []).append(i)
for i, rule in enumerate(rs):
    if rule != 'copy':
        continue
    cur = xs[i - 1]
    occ = [j for j in pos[cur] if j < i - 1]
    src = occ[-1] + 1  # the token that followed the previous occurrence of x_{i-1}
    arrow(ax, ((src + 0.75) * W, 0.5), ((i + 0.75) * W, 0.5), col=RED, lw=1.3, rad=-0.35, ms=9)
for name, col, xx in (('Zipf draw', OCHRE, 0.0), ('successor', GREEN, 0.12), ('copy', RED, 0.24)):
    box(ax, xx + 0.012, -0.07, 0.018, 0.1, '', col, pad=0, rs=0.004)
    ax.text(xx + 0.028, -0.07, name, va='center', fontsize=9)
ax.text(0.36, -0.07, f'entropy rate 3.247 nats per token; numbers are token ids (rank in the Zipf order)',
        va='center', fontsize=9, color=GREY)
fig.savefig('figs/language.png', dpi=160, bbox_inches='tight'); plt.close(fig)


# ---------------------------------------------------------------- two_times.png
fig = plt.figure(figsize=(12.5, 5.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.08)

# A: depth time
ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
ax.set_title('Fast time: depth $s$ (computing)', fontsize=12, loc='left')
xs_ = np.linspace(0.08, 0.80, 4)
for i, xc in enumerate(xs_):
    ax.add_patch(plt.Circle((xc, 0.6), 0.035, color=GREEN))
    ax.text(xc, 0.6, f'$x_{i}$' if i < 3 else '$x_L$', color='white', ha='center', va='center', fontsize=10)
    ax.add_patch(plt.Circle((xc, 0.3), 0.035, color=RED))
    ax.text(xc, 0.3, f'$\\lambda_{i}$' if i < 3 else '$\\lambda_L$', color='white', ha='center', va='center', fontsize=10)
    if i < 3:
        arrow(ax, (xc + 0.04, 0.6), (xs_[i + 1] - 0.04, 0.6), col=GREEN, lw=1.8)
        arrow(ax, (xs_[i + 1] - 0.04, 0.3), (xc + 0.04, 0.3), col=RED, lw=1.8)
        box(ax, (xc + xs_[i + 1]) / 2, 0.71, 0.13, 0.07, f'block $f_{i}$' if i < 2 else 'block $f_{L-1}$', '#e9ece9', fs=8.5)
box(ax, 0.93, 0.6, 0.1, 0.08, 'loss $\\ell$', OCHRE, color='white', weight='bold')
arrow(ax, (0.835, 0.6), (0.88, 0.6), col=GREEN, lw=1.8)
arrow(ax, (0.93, 0.555), (0.84, 0.33), col=RED, lw=1.8, rad=-0.2)
ax.text(0.44, 0.86, r'$\mathcal{S} = \langle\, \ell(x_L) + \sum_l \lambda_{l+1}\cdot(x_{l+1} - x_l - f_l(x_l,\theta_l))\,\rangle$',
        ha='center', fontsize=11.5)
ax.text(0.0, 0.49, r'$\delta\mathcal{S}/\delta\lambda = 0$:  forward pass  $x_{l+1} = x_l + f_l(x_l,\theta_l)$', fontsize=9.5, color=GREEN)
ax.text(0.0, 0.16, r'$\delta\mathcal{S}/\delta x = 0$:  backprop  $\lambda_l = \lambda_{l+1} + (\partial f_l/\partial x_l)^{\top}\lambda_{l+1}$',
        fontsize=9.5, color=RED)
ax.text(0.0, 0.06, r'on shell  $\partial\mathcal{S}/\partial\theta_l = \partial\ell/\partial\theta_l$: the gradient, '
        r'checked to $10^{-15}$', fontsize=9.5, color=INK)

# B: training time on a curved valley
ax = fig.add_subplot(gs[1])
ax.set_title('Slow time: training $t$ (learning)', fontsize=12, loc='left')
k = 12.0


def Lf(a, b):
    return 0.5 * a ** 2 + 0.5 * k * (b - 0.35 * a ** 2) ** 2


def grad(th):
    a, b = th
    r_ = b - 0.35 * a ** 2
    return np.array([a - 0.7 * k * a * r_, k * r_])


def run(eta, beta, n, th0=(-2.6, 1.9)):
    th = np.array(th0, float); prev = th.copy(); out = [th.copy()]
    for _ in range(n):
        new = th + beta * (th - prev) - eta * grad(th)
        prev, th = th, new; out.append(th.copy())
    return np.array(out)


A, B = np.meshgrid(np.linspace(-3, 3, 300), np.linspace(-1.2, 3.4, 300))
ax.contour(A, B, np.log(Lf(A, B) + 1e-3), levels=18, colors=GREY, linewidths=0.5, alpha=0.6)
eff = 0.045  # effective learning rate eta / (1 - beta), shared by every run
flow = run(0.001, 0.0, 40000)
ax.plot(flow[:, 0], flow[:, 1], '-', color=INK, lw=2.4, label='gradient flow (tiny steps)')
for beta, col, lab, n, mk in ((0.0, OCHRE, 'no inertia: large raw step, zig-zags across the valley', 900, '.-'),
                              (0.8, GREEN, 'inertia 5 steps: follows the flow', 900, '-'),
                              (0.97, RED, 'inertia 33 steps: overshoots and swings', 900, '-')):
    tr = run(eff * (1 - beta), beta, n)
    ax.plot(tr[:, 0], tr[:, 1], mk, color=col, lw=1.3, ms=3, alpha=0.95, label=lab)
ax.plot(0, 0, '*', color=INK, ms=12)
ax.set_xlim(-3, 3); ax.set_ylim(-1.2, 3.4); ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel(r'weights $\theta$ (two directions of a curved valley)')
ax.legend(fontsize=8.3, frameon=True, framealpha=0.9, loc='upper center', ncol=1)
ax.text(0.99, 0.02, r'$m\ddot\theta + m\gamma\dot\theta = -\nabla_\theta\mathcal{S}$' '\n'
        r'heavy ball: $\beta = 1/(1+\gamma\Delta t)$, same $\eta/(1-\beta)$',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=9.5,
        bbox=dict(fc='white', ec='none', alpha=0.85))
fig.savefig('figs/two_times.png', dpi=160, bbox_inches='tight'); plt.close(fig)
print('wrote figs/language.png, figs/two_times.png')
