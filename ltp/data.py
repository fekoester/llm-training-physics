"""A synthetic Zipfian language with exactly known next-token probabilities.

Each next token is drawn from a mixture:
  * copy   (prob rho, only if the current token occurred before): repeat the token that followed its
           previous occurrence (an induction-head rule, needs attention);
  * bigram (prob (1-rho)*alpha): one of K successors of the current token, fixed per token;
  * unigram(prob (1-rho)*(1-alpha)): a Zipf(a) draw.
The generator records -log p_true(x_{t+1} | x_<=t), so the excess loss of a model is exact.
"""
import numpy as np


class ZipfLanguage:
    def __init__(self, V=1024, a=1.0, K=4, alpha=0.6, rho=0.2, seed=0):
        rng = np.random.default_rng(seed)
        self.V, self.rho, self.alpha = V, rho, alpha
        z = (np.arange(1, V + 1) ** -a)
        self.unigram = z / z.sum()
        # successors of every token: K distinct Zipf draws, fixed weights
        self.succ = np.stack([rng.choice(V, K, replace=False, p=self.unigram) for _ in range(V)])
        w = np.array([0.5, 0.25, 0.15, 0.10])[:K]
        self.succ_w = w / w.sum()
        # dense bigram+unigram mixture table q[a, v] (V x V float64 = 8 MB at V = 1024)
        q = (1 - alpha) * np.tile(self.unigram, (V, 1))
        for k in range(K):
            q[np.arange(V), self.succ[:, k]] += alpha * self.succ_w[k]
        self.q = q
        self.cdf = np.cumsum(q, axis=1)
        self.cdf[:, -1] = 1.0

    def sample(self, B, T, rng):
        """Return tokens (B, T+1) int64 and true next-token log-probs (B, T) float32."""
        V = self.V
        x = np.empty((B, T + 1), np.int64)
        lp = np.empty((B, T), np.float32)
        x[:, 0] = rng.choice(V, B, p=self.unigram)
        last = np.full((B, V), -1, np.int64)  # last position of each token per sequence
        rows = np.arange(B)
        for t in range(T):
            cur = x[:, t]
            prev_pos = last[rows, cur]
            has = prev_pos >= 0
            copy_tgt = np.where(has, x[rows, np.maximum(prev_pos, 0) + 1 if t > 0 else 0], -1)
            # rows where the previous occurrence is at t (cannot happen) are excluded by construction
            last[rows, cur] = t
            u = rng.random(B)
            mix = self.cdf[cur]
            draw = (rng.random(B)[:, None] > mix).sum(1)
            do_copy = has & (u < self.rho)
            nxt = np.where(do_copy, copy_tgt, draw)
            pq = self.q[cur, nxt]
            p = np.where(has, (1 - self.rho) * pq + self.rho * (nxt == copy_tgt), pq)
            x[:, t + 1] = nxt
            lp[:, t] = np.log(p)
        return x, lp
