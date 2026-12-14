"""Make every figure and results.json from runs/*/log.json.  python -m ltp.report"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .analysis import load, buckets, bucket_curves, fit_log, fit_power

R = {}
runs = {os.path.basename(os.path.dirname(p)): load(p) for p in glob.glob('runs/*/log.json')}
os.makedirs('figs', exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
T0 = 4e5  # tokens: end of the common onset transient (see figs/exposure.png)


def tok(L):
    return np.array([e['tokens'] for e in L['evals']])


def exc(L):
    return np.array([e['excess'] for e in L['evals']])


def tokens_to_reach(L, level):
    t, x = tok(L), exc(L)
    i = np.where(x <= level)[0]
    if not len(i):
        return np.nan
    i = i[0]
    if i == 0:
        return t[0]
    # log-log interpolation between the bracketing evals
    a = (np.log(level) - np.log(x[i - 1])) / (np.log(x[i]) - np.log(x[i - 1]))
    return float(np.exp(np.log(t[i - 1]) + a * (np.log(t[i]) - np.log(t[i - 1]))))


# ---------- 1. exposure law ----------
def envelope_points(L, groups, drop_frequent=2):
    cs, ls = [], []
    for b in bucket_curves(L, groups)[drop_frequent:]:
        t = b['steps'] * L['args']['batch'] * 64
        m = t >= T0
        cs.append(b['c'][m]); ls.append(b['l'][m])
    return np.concatenate(cs), np.concatenate(ls)


base = [k for k in ('adamw_lr2e-3_s0', 'adamw_lr2e-3_s1', 'adamw_lr2e-3_s2') if k in runs]
fits = []
for k in base:
    L = runs[k]; g = buckets(L['p'], 8)
    c, l = envelope_points(L, g)
    l0, beta, rms_log = fit_log(c, l)
    A, gam, rms_pow = fit_power(c, l)
    fits.append(dict(run=k, l0=l0, beta=beta, rms_log=rms_log, A=A, gamma=gam, rms_pow=rms_pow, n=len(c)))
R['exposure_fits'] = fits
R['beta_mean'] = float(np.mean([f['beta'] for f in fits]))
R['beta_sd'] = float(np.std([f['beta'] for f in fits], ddof=1)) if len(fits) > 1 else None
R['gamma_mean'] = float(np.mean([f['gamma'] for f in fits]))

L = runs[base[0]]; g = buckets(L['p'], 8)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
cm = plt.cm.viridis(np.linspace(0, 0.92, len(g)))
for b, col in zip(bucket_curves(L, g), cm):
    t = b['steps'] * L['args']['batch'] * 64
    ax[0].plot(t, np.maximum(b['l'], 1e-3), '-', color=col, lw=1.5, label=f"p ≈ {b['p']:.0e} ({len(b['types'])} types)")
    m = t >= T0
    ax[1].plot(b['c'], np.maximum(b['l'], 1e-3), '-', color=col, lw=0.8, alpha=0.35)
    ax[1].plot(b['c'][m], np.maximum(b['l'][m], 1e-3), 'o-', color=col, ms=3, lw=1.5)
f = fits[0]
cc = np.geomspace(20, 2e5, 50)
ax[1].plot(cc, f['l0'] - f['beta'] * np.log(cc), 'k--', lw=1.2, label=f"log law, β = {f['beta']:.3f} nats / e-fold")
ax[1].plot(cc, f['A'] * cc ** -f['gamma'], 'k:', lw=1.2, label=f"power law, γ = {f['gamma']:.2f}")
for a in ax:
    a.set_xscale('log'); a.set_yscale('log'); a.set_ylim(1e-2, 6); a.set_ylabel('excess loss per token type (nats)')
ax[0].set_xlabel('training tokens'); ax[0].set_title('Against training time: rare types lag', fontsize=11)
ax[1].set_xlabel('exposures to the type'); ax[1].set_title('Against exposures: one curve', fontsize=11)
ax[0].legend(fontsize=7.5, frameon=False); ax[1].legend(fontsize=8.5, frameon=False, loc='lower left')
fig.tight_layout(); fig.savefig('figs/exposure.png', dpi=160); plt.close(fig)

# ---------- 2. reference for the reweighting and switch runs ----------
ref_final = np.mean([exc(runs[k])[-1] for k in base])
seed_sd = float(np.std([exc(runs[k])[-1] for k in base], ddof=1)) if len(base) > 1 else np.nan

# ---------- 3. universal trajectory ----------
hp = [k for k in ('adamw_lr1e-3_s0', 'adamw_lr2e-3_s0', 'adamw_lr4e-3_s0', 'adamw_b2-0.99_s0', 'adamw_d64_s0', 'adamw_d192_s0', 'adamw_L4_s0', 'adamw_lr2e-3_s1', 'adamw_lr2e-3_s2') if k in runs]
mu = [k for k in runs if k.startswith('muon_')]
g = buckets(runs[base[0]]['p'], 8)
sel = [2, 4, 6]  # frequent-ish, middle, rare buckets
Lgrid = np.geomspace(0.2, 0.6, 30)


def path(Lr, i):
    t = tok(Lr); m = t >= T0
    X = exc(Lr)[m]; Y = bucket_curves(Lr, g)[i]['l'][m]
    o = np.argsort(X)
    return np.interp(Lgrid, X[o], Y[o], left=np.nan, right=np.nan)


uni = {}
for i in sel:
    P = np.array([path(runs[k], i) for k in hp])
    Pm = np.array([path(runs[k], i) for k in mu]) if mu else None
    spread = np.nanmax(np.nanmax(P, 0) - np.nanmin(P, 0))
    mean = np.nanmean(P, 0)
    dev_mu = float(np.nanmax(np.abs(Pm - mean))) if mu else None
    uni[f'bucket_p{np.mean(np.asarray(runs[base[0]]["p"])[g[i]]):.0e}'] = dict(adamw_max_spread=float(spread), muon_max_dev=dev_mu)
R['universality'] = dict(L_range=[float(Lgrid[0]), float(Lgrid[-1])], buckets=uni, adamw_runs=hp, muon_runs=mu)
fig, ax = plt.subplots(figsize=(7.8, 5))
cols = ['#315d51', '#c9a14a', '#b4533c']
for i, col in zip(sel, cols):
    pb = np.mean(np.asarray(runs[base[0]]['p'])[g[i]])
    for j, k in enumerate(hp):
        t = tok(runs[k]); m = t >= T0
        ax.plot(exc(runs[k])[m], bucket_curves(runs[k], g)[i]['l'][m], '-', color=col, lw=1, alpha=0.6, label=f'p ≈ {pb:.0e}, AdamW variants' if j == 0 else None)
    for j, k in enumerate(mu):
        t = tok(runs[k]); m = t >= T0
        ax.plot(exc(runs[k])[m], bucket_curves(runs[k], g)[i]['l'][m], '--', color=col, lw=1.6, label='Muon' if (j == 0 and i == sel[0]) else None)
ax.set_xscale('log'); ax.set_yscale('log'); ax.invert_xaxis()
ax.set_xlabel('global excess loss (nats)  →  training progress'); ax.set_ylabel('excess loss of the bucket (nats)')
ax.set_title('Per-bucket loss against global loss: one path per bucket', fontsize=11)
ax.legend(frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig('figs/universal.png', dpi=160); plt.close(fig)

# ---------- 4. Muon vs AdamW ----------
# Best configuration of each from the sweeps (AdamW beta2 = 0.99, Muon lr 0.01), three seeds each. The data-equivalent
# gain at a loss level is AdamW tokens / Muon tokens to reach it, for matched seeds; the band is min..max over seeds.
A_cfg = [k for k in ('adamw_b2-0.99_s0', 'adamw_b2-0.99_s1', 'adamw_b2-0.99_s2') if k in runs]
M_cfg = [k for k in ('muon_lr0.01_s0', 'muon_lr0.01_s1', 'muon_lr0.01_s2') if k in runs]
if A_cfg and M_cfg:
    fa = np.array([exc(runs[k])[-1] for k in A_cfg]); fm = np.array([exc(runs[k])[-1] for k in M_cfg])
    levels = np.geomspace(fa.mean(), 0.3, 8)
    pairs = list(zip(A_cfg, M_cfg))
    ratios = np.array([[tokens_to_reach(runs[ka], l) / tokens_to_reach(runs[km], l) for l in levels] for ka, km in pairs])
    R['muon_vs_adamw'] = dict(adamw_runs=A_cfg, muon_runs=M_cfg, adamw_final=fa.tolist(), muon_final=fm.tolist(),
                              adamw_final_mean=float(fa.mean()), muon_final_mean=float(fm.mean()),
                              adamw_final_sd=float(fa.std(ddof=1)) if len(fa) > 1 else None,
                              muon_final_sd=float(fm.std(ddof=1)) if len(fm) > 1 else None,
                              levels=levels.tolist(), token_ratio=ratios.tolist(),
                              token_ratio_mean=np.nanmean(ratios, 0).tolist(),
                              all_final={k: float(exc(runs[k])[-1]) for k in sorted(runs) if k.startswith(('adamw', 'muon'))})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for k in [k for k in runs if k.startswith('adamw_lr') and k.endswith('_s0')] + ['adamw_b2-0.99_s0']:
        if k in runs:
            ax[0].plot(tok(runs[k]), exc(runs[k]), color='#7fa79a', lw=1.6 if k in A_cfg else 1, alpha=1 if k in A_cfg else 0.45,
                       label='AdamW: lr 1e-3 / 2e-3 / 4e-3; β₂ = 0.99 in bold' if k == 'adamw_b2-0.99_s0' else None)
    for k in [k for k in runs if k.startswith('muon_lr') and k.endswith('_s0')]:
        ax[0].plot(tok(runs[k]), exc(runs[k]), color='#b4533c', lw=1.6 if k in M_cfg else 1, alpha=1 if k in M_cfg else 0.45,
                   label='Muon: lr 0.01 (bold) / 0.02 / 0.04' if k == 'muon_lr0.01_s0' else None)
    ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlim(3e5, None); ax[0].set_ylim(0.13, 0.6)
    ax[0].set_xlabel('training tokens'); ax[0].set_ylabel('excess loss (nats)'); ax[0].legend(frameon=False, fontsize=9)
    ax[0].set_title('Learning-rate sweeps', fontsize=11)
    mean = np.nanmean(ratios, 0)
    ax[1].fill_between(levels, np.nanmin(ratios, 0), np.nanmax(ratios, 0), color='#315d51', alpha=0.18, label=f'{len(pairs)} matched seeds, min–max')
    ax[1].plot(levels, mean, 'o-', color='#315d51', label='mean')
    ax[1].axhline(1, color='#888', lw=0.8)
    ax[1].set_xscale('log'); ax[1].invert_xaxis(); ax[1].set_xlabel('excess loss level (nats)')
    ax[1].set_ylabel('AdamW tokens / Muon tokens to reach it'); ax[1].legend(frameon=False, fontsize=9)
    ax[1].set_title('Data-equivalent gain of Muon grows late in training', fontsize=11)
    fig.tight_layout(); fig.savefig('figs/muon.png', dpi=160); plt.close(fig)

# ---------- 5. overdamped limit ----------
# Heavy ball: theta <- theta + beta (theta - theta_prev) - eta grad. In the training-time action this is
# m theta'' + m gamma theta' = -dS/dtheta with time step dt, eta_eff = eta / (1 - beta) = dt / (m gamma), and an
# inertia time 1 / (1 - beta) steps. Gradient flow is the limit of small eta_eff per step and no inertia.
# Every run is put on the common time axis t = sum_i eta_eff(i) (warmup included) and compared with the
# finest no-momentum run, gf_lr0.05.


def flow_time(L):
    a_ = L['args']; beta_ = a_['momentum'] if a_['opt'] == 'sgdm' else 0.0
    eff = a_['lr'] / (1 - beta_)
    s_ = np.arange(1, a_['steps'] + 1)
    t_all = np.cumsum(eff * np.minimum(1.0, s_ / a_['warmup']))
    return t_all[np.array([e['step'] for e in L['evals']]) - 1]


sg = sorted([k for k in runs if k.startswith('sgdm_b')], key=lambda k: float(k.split('_b')[1]))
gf = [k for k in ('gf_lr0.05', 'gf_lr0.1') if k in runs]
if sg:
    out = []
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    cm = plt.cm.magma(np.linspace(0.1, 0.8, len(sg)))
    if gf:
        ref = runs[gf[0]]; tr, lr_ = flow_time(ref), np.log(exc(ref))
        for k, ls in zip(gf, ('-', '--')):
            ax[0].plot(flow_time(runs[k]), exc(runs[k]), ls, color='#315d51', lw=2.2 if k == gf[0] else 1.4,
                       label=f"no momentum, η = {runs[k]['args']['lr']} (gradient-flow reference)")
    for k, col in zip(sg, cm):
        b_ = float(k.split('_b')[1]); eta = runs[k]['args']['lr']
        t = flow_time(runs[k])
        ax[0].plot(t, exc(runs[k]), color=col, lw=1.2, label=f'β = {b_}: η = {eta}, inertia {1 / (1 - b_):.0f} steps')
        rec = dict(beta=b_, eta=eta, tau=1 / (1 - b_), final=float(exc(runs[k])[-1]))
        if gf:
            m = (t >= 10) & (t <= tr[-1])
            d = np.log(exc(runs[k])[m]) - np.interp(np.log(t[m]), np.log(tr), lr_)
            rec.update(rms_log_dev=float(np.sqrt(np.mean(d ** 2))), final_ratio=float(exc(runs[k])[-1] / exc(ref)[-1]))
        out.append(rec)
    ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlim(1, None)
    ax[0].set_xlabel('training time t = Σ η / (1 − β)'); ax[0].set_ylabel('excess loss (nats)')
    ax[0].legend(frameon=True, framealpha=0.85, edgecolor='none', fontsize=7.2, loc='lower left'); ax[0].set_title('Heavy-ball SGD at fixed η/(1−β) = 0.5 against gradient flow', fontsize=10.5)
    if gf:
        ax[1].plot([o['tau'] for o in out], [o['rms_log_dev'] for o in out], 'o-', color='#b4533c', label='heavy ball, η/(1−β) = 0.5')
        if len(gf) > 1:
            t2 = flow_time(runs[gf[1]]); m = (t2 >= 10)
            d2 = np.log(exc(runs[gf[1]])[m]) - np.interp(np.log(t2[m]), np.log(tr), lr_)
            R['gf_consistency_rms'] = float(np.sqrt(np.mean(d2 ** 2)))
            ax[1].axhline(R['gf_consistency_rms'], color='#315d51', ls=':', label='η = 0.1 vs η = 0.05, no momentum')
        ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].legend(frameon=False, fontsize=9)
        ax[1].set_xlabel('inertia time 1/(1−β) (steps); raw step η falls as it grows')
        ax[1].set_ylabel('rms |ln L − ln L_flow| over t ∈ [10, 1000]')
        ax[1].set_title('Distance from gradient flow: discretisation vs inertia', fontsize=10.5)
    fig.tight_layout(); fig.savefig('figs/momentum.png', dpi=160); plt.close(fig)
    R['momentum'] = out

# ---------- 3b. universality with an RMS statistic against the seed noise floor ----------
# Reference path = mean of the lr 2e-3 seeds. The noise floor is how far one seed sits from the mean of the
# others (leave-one-out, so slightly conservative: its variance is s^2 (1 + 1/(n-1)) against s^2 (1 + 1/n)).
if len(base) >= 3:
    def rms_dev(k, ref_keys):
        d = []
        for i in sel:
            ref = np.nanmean([path(runs[r], i) for r in ref_keys if r != k], 0)
            x = path(runs[k], i) - ref
            d.append(x[np.isfinite(x)])
        d = np.concatenate(d)
        return float(np.sqrt(np.mean(d ** 2)))
    floor = float(np.mean([rms_dev(k, base) for k in base]))
    others = [k for k in hp if k not in base] + mu
    R['universality_rms'] = dict(seed_floor=floor, runs={k: rms_dev(k, base) for k in others},
                                 note='rms over L in [0.2, 0.6] and buckets 2/4/6 of (bucket loss - seed-mean path) at equal global loss; the seed floor uses leave-one-out references')

# ---------- 2b. reweighting, judged after recalibrating the output prior (ltp/calibrate.py -> calib.json) ----------
# A loss weight w moves the optimum of the softmax to q ~ w p. That shift lives in the output prior, so every model,
# weighted or not, gets one fitted logit offset per frequency bucket (8 numbers, held-out data) before comparison.
# What survives is what the weighting did to the representation. Naive exposure-law prediction (c_eff = w c):
# dl_i = -beta ln w_i per type, beta KL(p || w p) in total.
if os.path.exists('calib.json'):
    C = json.load(open('calib.json'))
    pall = np.asarray(runs[base[0]]['p']); wt = pall * 2048 * 64
    g = buckets(pall, 8); pb = np.array([float(np.mean(pall[gi])) for gi in g])
    bk = lambda k: np.array([(np.asarray(C[k]['per_type_calibrated'])[gi] * wt[gi]).sum() / wt[gi].sum() for gi in g])

    def compare(refs, wruns):
        Rf = np.array([bk(k) for k in refs]); m0 = Rf.mean(0)
        sd0 = Rf.std(0, ddof=1) if len(refs) > 1 else np.full(len(g), np.nan)
        ref_cal = float(np.mean([C[k]['calibrated'] for k in refs]))
        out = []
        for k in wruns:
            if k not in C:
                continue
            w = np.asarray(runs[k]['weights']); m = pall > 0
            lnw = np.array([float((pall[gi] * np.log(w[gi])).sum() / pall[gi].sum()) for gi in g])
            out.append(dict(run=k, alpha=runs[k]['args']['weight_alpha'], optimizer=runs[k]['args']['opt'],
                            raw=C[k]['raw'], calibrated=C[k]['calibrated'], delta_total=C[k]['calibrated'] - ref_cal,
                            naive_total=-R['beta_mean'] * float((pall[m] * np.log(w[m])).sum()),
                            var_w=float((pall * w ** 2).sum() - 1), w_min=float(w[m].min()), w_max=float(w[m].max()),
                            bucket_p=pb.tolist(), bucket_delta=(bk(k) - m0).tolist(), bucket_noise_sd=sd0.tolist(),
                            bucket_naive=(-R['beta_mean'] * lnw).tolist(),
                            offset_slope=float(np.polyfit(np.log(pb), np.asarray(C[k]['bucket_offset']), 1)[0])))
        return dict(reference_runs=refs, reference_calibrated=ref_cal,
                    reference_sd=float(np.std([C[k]['calibrated'] for k in refs], ddof=1)) if len(refs) > 1 else None, runs=out)

    adam_refs = [k for k in C if k.startswith('adamw_') and not runs[k]['args']['weight_alpha']]
    Z = compare(adam_refs, ['rw_a0.25', 'rw_a0.5', 'rw_a1.0'])
    if 'sgdm09_base' in C:
        Z['sgd'] = compare(['sgdm09_base'], ['sgdm09_rw_a0.5'])
    R['zero_sum_calibrated'] = Z
    cols = {0.25: '#7fa79a', 0.5: '#c9a14a', 1.0: '#b4533c'}
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]))
    for o in Z['runs']:
        ax[0].plot(o['naive_total'], o['delta_total'], 'o', ms=6, color=cols[o['alpha']], label=f"AdamW, α = {o['alpha']}", zorder=2)
    for o in Z.get('sgd', {}).get('runs', []):
        ax[0].plot(o['naive_total'], o['delta_total'], 's', ms=12, mfc='none', mew=1.6, color='#315d51', label=f"heavy-ball SGD, α = {o['alpha']}", zorder=3)
    xx = np.geomspace(5e-3, 0.5, 10); ax[0].plot(xx, xx, ':', color='#888', label='naive exposure law, β KL(p‖wp)')
    ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel('naive prediction β KL(p ‖ w p)  (nats)')
    ax[0].set_ylabel('measured cost after recalibration (nats)'); ax[0].legend(frameon=False, fontsize=8.5, loc='upper left')
    ax[0].set_title('Every weighting costs\nnatural-text loss', fontsize=10.5)
    for j, sel_a in ((1, (0.25, 0.5)), (2, (1.0,))):
        for o in Z['runs']:
            if o['alpha'] not in sel_a:
                continue
            ax[j].errorbar(pb, o['bucket_delta'], yerr=o['bucket_noise_sd'], fmt='o-', ms=4, capsize=2, color=cols[o['alpha']], label=f"α = {o['alpha']}, measured")
            ax[j].plot(pb, o['bucket_naive'], '--', lw=1, color=cols[o['alpha']], label=f"α = {o['alpha']}, naive −β ln w")
        if j == 1:
            for o in Z.get('sgd', {}).get('runs', []):
                ax[j].plot(pb, o['bucket_delta'], 's-', ms=5, mfc='none', color='#315d51', label='α = 0.5, heavy-ball SGD')
        ax[j].axhline(0, color='#888', lw=0.8); ax[j].set_xscale('log'); ax[j].set_xlabel('token frequency p')
        ax[j].set_ylabel('change in excess loss after recalibration (nats)'); ax[j].legend(frameon=False, fontsize=8)
    ax[1].set_title('Mild weighting: rare types gain a little,\nfrequent types pay', fontsize=10.5)
    ax[2].set_title('w ∝ 1/p: no gain for rare types;\nthe 2 most frequent (w ≈ 0.01) collapse', fontsize=10.5)
    fig.tight_layout(); fig.savefig('figs/zero_sum_calibrated.png', dpi=160); plt.close(fig)

# ---------- 6. switching the weighting off: relaxation and the best switch point ----------
sw = sorted([k for k in runs if k.startswith('sw_')], key=lambda k: runs[k]['args']['switch_step'])
if sw:
    from scipy.optimize import curve_fit
    b0 = runs['adamw_lr2e-3_s0']
    st0 = np.array([e['step'] for e in b0['evals']]); ex0 = exc(b0)
    out = []
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    cm = plt.cm.viridis(np.linspace(0.05, 0.85, len(sw)))
    for k, col in zip(sw, cm):
        S = runs[k]['args']['switch_step']
        st = np.array([e['step'] for e in runs[k]['evals']]); ex = exc(runs[k])
        m = st >= S
        base_t = np.exp(np.interp(np.log(st[m]), np.log(st0), np.log(ex0)))
        gap = ex[m] - base_t  # excess over the never-weighted run
        ax[0].plot(st[m] - S, ex[m], '-', color=col, label=f'switch at {S}')
        ax[0].plot(st[m] - S, base_t, ':', color=col, lw=0.8)
        rec = dict(switch_step=S, x_remaining=int(runs[k]['args']['steps'] - S), final=float(ex[-1]),
                   final_gap=float(gap[-1]))
        try:  # gap(t) = B exp(-(t-S)/tau) + C
            (B, tau, C), _ = curve_fit(lambda t, B, tau, C: B * np.exp(-t / tau) + C, st[m] - S, gap,
                                       p0=(gap[0], 300.0, gap[-1]), bounds=([0, 1, -1], [10, 1e5, 1]))
            rec.update(B=float(B), tau_bias=float(tau), C=float(C))
        except Exception as e:
            rec['fit_error'] = str(e)
        out.append(rec)
    ax[0].set_xscale('symlog', linthresh=10); ax[0].set_yscale('log'); ax[0].set_xlabel('steps since the weighting (α = 0.5) was switched off')
    ax[0].set_ylabel('excess loss on natural text (nats); dotted: never weighted'); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title('After the switch the miscalibration vanishes within tens of steps', fontsize=10.5)
    # final loss against the steps left after the switch: raw, and after recalibrating the output prior
    C = json.load(open('calib.json')) if os.path.exists('calib.json') else {}
    refs = [k for k in C if k.startswith('adamw_') and not runs[k]['args']['weight_alpha']]
    ref_cal = float(np.mean([C[k]['calibrated'] for k in refs])) if refs else np.nan
    ref_sd = float(np.std([C[k]['calibrated'] for k in refs], ddof=1)) if len(refs) > 1 else np.nan
    for o in out:
        k = f"sw_a0.5_s{o['switch_step']}"
        if k in C:
            o['calibrated'] = C[k]['calibrated']; o['residual_cost'] = C[k]['calibrated'] - ref_cal
    pts = [(8000, ref_final, ref_cal)] + [(o['x_remaining'], o['final'], o.get('calibrated', np.nan)) for o in out]
    if 'rw_a0.5' in runs:
        pts.append((0, float(exc(runs['rw_a0.5'])[-1]), C.get('rw_a0.5', {}).get('calibrated', np.nan)))
    pts.sort()
    xs, fr, fc = map(np.array, zip(*pts))
    mres = (xs > 0) & (xs < 8000) | (xs == 0)
    ax[1].plot(np.maximum(xs[xs < 8000], 0), fc[xs < 8000] - ref_cal, 's-', color='#315d51', label='cost left at the end (after recalibration)')
    ax[1].axhspan(0, ref_sd, color='#888', alpha=0.15, label='seed noise (1 sd)')
    ax[1].set_xscale('symlog', linthresh=100); ax[1].set_yscale('log')
    ax[1].set_xlabel('steps left after switching the weighting off (x; 0 = never switched off)')
    ax[1].set_ylabel('final loss − never-weighted loss (nats)'); ax[1].legend(frameon=False, fontsize=8.5)
    ax[1].set_title('The earlier the better: the representation cost decays slowly', fontsize=10.5)
    fig.tight_layout(); fig.savefig('figs/switch.png', dpi=160); plt.close(fig)
    R['switch_summary'] = dict(monotone=bool(np.all(np.diff(fr) <= 1e-4)), reference_calibrated=ref_cal, reference_sd=ref_sd,
                               x=xs.tolist(), final=fr.tolist(), calibrated=fc.tolist())
    # dense post-switch run: the fast relaxation of the output prior
    if 'sw_a0.5_s4000_dense' in runs:
        Ld = runs['sw_a0.5_s4000_dense']; S = Ld['args']['switch_step']
        st = np.array([e['step'] for e in Ld['evals']]); ex = exc(Ld); m = (st >= S) & (st <= S + 300)
        tt, yy = st[m] - S, ex[m]
        f2 = lambda t, B1, t1, B2, t2, C0: B1 * np.exp(-t / t1) + B2 * np.exp(-t / t2) + C0
        P, _ = curve_fit(f2, tt, yy, p0=(0.4, 4.0, 0.1, 30.0, yy[-1]), bounds=([0, 0.5, 0, 0.5, 0], [10, 1e3, 10, 1e4, 1]), maxfev=20000)
        if P[1] > P[3]:
            P = np.array([P[2], P[3], P[0], P[1], P[4]])
        gap = yy - yy[-1]; half = tt[np.argmax(gap <= 0.5 * gap[0])]; ninety = tt[np.argmax(gap <= 0.1 * gap[0])]
        R['switch_fast'] = dict(switch_step=S, B_fast=float(P[0]), tau_fast=float(P[1]), B_slow=float(P[2]), tau_slow=float(P[3]),
                                floor=float(P[4]), rms=float(np.sqrt(np.mean((f2(tt, *P) - yy) ** 2))),
                                steps_to_half=int(half), steps_to_90pct=int(ninety), t=tt.tolist(), excess=yy.tolist())
        fig, axd = plt.subplots(figsize=(6.4, 4))
        axd.plot(tt, yy, 'o', ms=3, color='#c9a14a', label='weighting α = 0.5 switched off at step 4000')
        t2_ = np.linspace(0, tt.max(), 300)
        axd.plot(t2_, f2(t2_, *P), '-', color='#315d51', label=(f'two exponentials: τ below the 5-step resolution, and τ = {P[3]:.0f} steps' if P[1] < 5 else f'two exponentials: τ = {P[1]:.0f} and {P[3]:.0f} steps'))
        axd.set_yscale('log'); axd.set_xlabel('steps since the switch'); axd.set_ylabel('excess loss on natural text (nats)')
        axd.legend(frameon=False, fontsize=9); axd.set_title('The output prior re-equilibrates fast', fontsize=11)
        fig.tight_layout(); fig.savefig('figs/switch_fast.png', dpi=160); plt.close(fig)
    R['switch'] = out

with open('results.json', 'w') as f:
    json.dump(R, f, indent=1, default=float)
print(json.dumps({k: R[k] for k in R if k in ('universality_rms', 'zero_sum_corrected', 'switch', 'switch_fit', 'momentum')}, indent=1, default=float)[:6000])
