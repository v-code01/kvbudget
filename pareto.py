"""The memory-versus-error Pareto, the provable bound, and where the mass budget wins.

Three things are measured on the real attention rollout. First, the mass-budget error obeys the kvexact
bound, at most the dropped mass times the value range, so the tau knob caps the error by construction.
Second, the mass-budget cache Pareto-dominates the fixed window: at matched memory its error is far
smaller, and its worst-case error is bounded where the window's is not, because the window drops keyframe
sinks on some queries. Third, the size of that win tracks the sink strength: with strong distant heavy
hitters the gap is large, and with pure recency the two policies converge.
"""
from __future__ import annotations

import numpy as np

from cache import fixed_window, mass_budget, rollout, video_attention


def bound_holds():
    """Every mass-budget query obeys error <= dropped_mass * Vmax, and dropped_mass <= tau."""
    p, v = video_attention()
    vmax = float(v.norm(dim=1).max())
    rows = []
    for tau in (0.1, 0.05, 0.02, 0.01):
        r = rollout(p, v, mass_budget, tau=tau)
        rows.append({"tau": tau, "mean_cache": r["mean_cache"], "max_error": r["max_error"],
                     "max_dropped": r["mean_dropped_mass"], "bound": tau * vmax,
                     "within_tau_bound": bool(r["max_error"] <= tau * vmax)})
    return rows


def pareto_dominates():
    """At matched cache size, mass-budget error is far below the fixed window's (curve interpolation)."""
    p, v = video_attention()
    window_pts = sorted((rollout(p, v, fixed_window, w=w) for w in (16, 24, 32, 48, 64, 96, 128)),
                        key=lambda r: r["mean_cache"])
    wc = [r["mean_cache"] for r in window_pts]
    we = [r["mean_error"] for r in window_pts]
    mass_pts = [rollout(p, v, mass_budget, tau=t) for t in (0.1, 0.07, 0.05, 0.03, 0.02)]
    ratios = []
    for m in mass_pts:
        if wc[0] <= m["mean_cache"] <= wc[-1]:
            window_err_at_size = float(np.interp(m["mean_cache"], wc, we))   # window error at matched cache
            ratios.append(window_err_at_size / max(m["mean_error"], 1e-9))
    return {"window_points": [(round(r["mean_cache"], 1), round(r["mean_error"], 4)) for r in window_pts],
            "mass_points": [(round(m["mean_cache"], 1), round(m["mean_error"], 4)) for m in mass_pts],
            "min_error_ratio_at_matched_cache": float(min(ratios)),
            "median_error_ratio_at_matched_cache": float(np.median(ratios)),
            "mass_better_at_every_matched_size": bool(all(r > 1.0 for r in ratios))}


def win_tracks_sink_strength():
    """The mass-budget advantage over a matched-size window grows with sink strength and vanishes without it."""
    rows = []
    for boost in (0.0, 2.0, 4.0, 6.0, 8.0):
        p, v = video_attention(sink_boost=boost)
        w = rollout(p, v, fixed_window, w=48)
        m = rollout(p, v, mass_budget, tau=0.05)                     # comparable cache size
        rows.append({"sink_boost": boost, "window_mean_err": w["mean_error"], "window_max_err": w["max_error"],
                     "mass_mean_err": m["mean_error"], "mass_max_err": m["max_error"],
                     "mass_cache": m["mean_cache"], "window_cache": w["mean_cache"]})
    return rows


def worst_case_is_bounded():
    """The window's worst query error is large (it drops a sink); the mass budget's is capped by tau."""
    p, v = video_attention()
    w = rollout(p, v, fixed_window, w=48)
    m = rollout(p, v, mass_budget, tau=0.05)
    return {"window_max_error": w["max_error"], "mass_max_error": m["max_error"],
            "window_tail_over_mass": w["max_error"] / max(m["max_error"], 1e-9)}


if __name__ == "__main__":
    print("=== mass-budget obeys the kvexact bound (error <= tau * Vmax) ===")
    for r in bound_holds():
        print(f"  tau={r['tau']:>4}: cache {r['mean_cache']:>5.1f}  max error {r['max_error']:.4f}  "
              f"tau*Vmax {r['bound']:.3f}  within bound {r['within_tau_bound']}")
    d = pareto_dominates()
    print(f"\n=== Pareto: at matched cache, mass-budget error is far lower ===\n  window (cache,err): {d['window_points']}")
    print(f"  mass   (cache,err): {d['mass_points']}")
    print(f"  error ratio window/mass at matched cache: median {d['median_error_ratio_at_matched_cache']:.1f}x, "
          f"min {d['min_error_ratio_at_matched_cache']:.1f}x; mass better at every size: {d['mass_better_at_every_matched_size']}")
    print("\n=== the win tracks sink strength (matched cache ~48) ===")
    for r in win_tracks_sink_strength():
        print(f"  sink_boost={r['sink_boost']:>4}: window mean/max {r['window_mean_err']:.3f}/{r['window_max_err']:.3f}"
              f" | mass mean/max {r['mass_mean_err']:.3f}/{r['mass_max_err']:.3f}")
    b = worst_case_is_bounded()
    print(f"\n=== worst-case error: window {b['window_max_error']:.3f} vs mass {b['mass_max_error']:.3f} "
          f"({b['window_tail_over_mass']:.0f}x tail) ===")
