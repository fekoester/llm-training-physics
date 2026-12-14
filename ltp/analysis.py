"""Shared analysis helpers: frequency buckets, exposures, fits."""
import json
import numpy as np


def load(path):
    with open(path) as f:
        return json.load(f)


def buckets(p, nb=8, pmin=None):
    """Log-spaced frequency buckets over token types; returns list of index arrays (frequent first)."""
    p = np.asarray(p)
    lo = np.log10(pmin or p[p > 0].min())
    hi = np.log10(p.max()) + 1e-9
    edges = np.linspace(hi, lo, nb + 1)
    out = []
    for i in range(nb):
        m = (np.log10(np.maximum(p, 1e-12)) <= edges[i]) & (np.log10(np.maximum(p, 1e-12)) > edges[i + 1])
        if m.sum():
            out.append(np.where(m)[0])
    return out


def eval_counts(log):
    """Occurrences of every type in the fixed eval set (to weight per-type losses)."""
    # p (empirical frequency) * eval tokens is an unbiased proxy; the eval set has 2048 * 64 tokens
    return np.asarray(log['p']) * 2048 * 64


def bucket_curves(log, groups):
    """For every bucket: exposures per type (geometric mean) and occurrence-weighted excess loss per eval."""
    w = eval_counts(log)
    res = []
    for g in groups:
        c, l, steps = [], [], []
        for e in log['evals']:
            cnt = np.asarray(e['counts'], float)[g]
            per = np.asarray(e['per_type'])[g]
            c.append(np.exp(np.log(np.maximum(cnt, 0.5)).mean()))
            l.append((per * w[g]).sum() / w[g].sum())
            steps.append(e['step'])
        res.append(dict(types=g, c=np.array(c), l=np.array(l), steps=np.array(steps), p=float(np.mean(np.asarray(log['p'])[g]))))
    return res


def fit_log(c, l):
    """l = l0 - beta ln c; returns l0, beta, rms."""
    A = np.stack([np.ones_like(c), -np.log(c)], 1)
    coef, *_ = np.linalg.lstsq(A, l, rcond=None)
    return coef[0], coef[1], float(np.sqrt(np.mean((A @ coef - l) ** 2)))


def fit_power(c, l):
    """ln l = ln A - gamma ln c; returns A, gamma, rms (in nats, on l)."""
    m = l > 0
    A = np.stack([np.ones(m.sum()), -np.log(c[m])], 1)
    coef, *_ = np.linalg.lstsq(A, np.log(l[m]), rcond=None)
    pred = np.exp(A @ coef)
    return float(np.exp(coef[0])), float(coef[1]), float(np.sqrt(np.mean((pred - l[m]) ** 2)))
