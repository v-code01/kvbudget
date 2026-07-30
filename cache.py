"""A mass-budgeted KV cache for autoregressive video, and the eviction policies it competes with.

kvexact showed that a bounded KV cache is lossy by exactly the attention mass it drops. That equality is a
lever: instead of keeping a fixed window of the last frames, keep the smallest set of past tokens whose
attention mass reaches a target, and the output error is bounded by what is left out. Keeping mass at
least 1 - tau bounds the error at tau times the value range, by construction, so tau is a real knob.

The attention here carries the structure video attention is documented to have, temporal recency plus a
few keyframe sinks, with tunable strength, so the comparison is not run on a strawman uniform attention.
The bound itself holds for any attention distribution; only the size of the benefit depends on the
concentration.
"""
from __future__ import annotations

import numpy as np
import torch


def video_attention(n=512, d=64, recency=0.05, sink_boost=6.0, sinks=(0, 1, 128), seed=0):
    """Causal attention weights with recency decay and keyframe sinks, plus unit-scale value vectors.

    Returns P (n x n lower-triangular row-stochastic; row q is query q's attention over keys 0..q) and V.
    """
    g = torch.Generator().manual_seed(seed)
    idx = torch.arange(n)
    base = 0.5 * torch.randn(n, n, generator=g)
    logits = base - recency * (idx.view(n, 1) - idx.view(1, n)).clamp(min=0).float()
    for s in sinks:
        logits[:, s] += sink_boost
    mask = idx.view(1, n) > idx.view(n, 1)               # keys after the query are masked
    logits = logits.masked_fill(mask, float("-inf"))
    p = torch.softmax(logits, dim=1)
    v = torch.randn(n, d, generator=g)
    return p, v


def _query_error(pq, v, keep):
    """Output error for query row pq when only tokens in `keep` are cached (non-renormalised drop)."""
    m = torch.zeros_like(pq)
    m[keep] = 1.0
    full = pq @ v
    approx = (pq * m) @ v
    dropped = float(1.0 - pq[keep].sum())
    return float(torch.linalg.vector_norm(full - approx)), dropped


def full_cache(pq, q):
    return list(range(q + 1))


def fixed_window(pq, q, w):
    return list(range(max(0, q - w + 1), q + 1))


def mass_budget(pq, q, tau):
    """Keep the smallest set of past tokens whose attention mass is at least 1 - tau (heavy hitters)."""
    order = torch.argsort(pq[: q + 1], descending=True)
    kept, cum = [], 0.0
    for i in order:
        kept.append(int(i))
        cum += float(pq[i])
        if cum >= 1.0 - tau:
            break
    return kept


def rollout(p, v, policy, start=8, **kw):
    """Apply a policy at every query position; return mean cache size, mean and max output error."""
    n = p.shape[0]
    vmax = float(v.norm(dim=1).max())
    sizes, errs, drops = [], [], []
    for q in range(start, n):
        keep = policy(p[q], q, **kw)
        e, drop = _query_error(p[q], v, keep)
        sizes.append(len(keep)); errs.append(e); drops.append(drop)
    return {"mean_cache": float(np.mean(sizes)), "mean_error": float(np.mean(errs)),
            "max_error": float(np.max(errs)), "mean_dropped_mass": float(np.mean(drops)), "vmax": vmax}


if __name__ == "__main__":
    p, v = video_attention()
    print(f"{'policy':>22}{'mean cache':>12}{'mean err':>10}{'max err':>10}")
    print(f"{'full':>22}{rollout(p, v, full_cache)['mean_cache']:>12.1f}{0.0:>10.4f}{0.0:>10.4f}")
    for w in (32, 64, 128):
        r = rollout(p, v, fixed_window, w=w)
        print(f"{'window W=' + str(w):>22}{r['mean_cache']:>12.1f}{r['mean_error']:>10.4f}{r['max_error']:>10.4f}")
    for tau in (0.1, 0.05, 0.02):
        r = rollout(p, v, mass_budget, tau=tau)
        print(f"{'mass-budget tau=' + str(tau):>22}{r['mean_cache']:>12.1f}{r['mean_error']:>10.4f}{r['max_error']:>10.4f}")
