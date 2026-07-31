"""Tests: a mass-budgeted KV cache bounds error by tau (via kvexact) and beats a fixed window on video."""
from cache import full_cache, mass_budget, rollout, video_attention
from pareto import bound_holds, pareto_dominates, win_tracks_sink_strength, worst_case_is_bounded


def test_full_cache_is_exact():
    p, v = video_attention()
    r = rollout(p, v, full_cache)
    assert r["max_error"] < 1e-6                         # keeping everything is exact


def test_mass_budget_obeys_tau_bound():
    for r in bound_holds():
        assert r["within_tau_bound"] is True             # error <= tau * Vmax, the kvexact bound
        assert r["max_dropped"] <= r["tau"] + 1e-9        # dropped mass never exceeds tau


def test_tighter_tau_grows_cache_and_shrinks_error():
    p, v = video_attention()
    loose = rollout(p, v, mass_budget, tau=0.1)
    tight = rollout(p, v, mass_budget, tau=0.02)
    assert tight["mean_cache"] > loose["mean_cache"]      # more budget for less error
    assert tight["max_error"] < loose["max_error"]


def test_beats_fixed_window_at_matched_cache():
    d = pareto_dominates()
    assert d["mass_better_at_every_matched_size"] is True
    assert d["median_error_ratio_at_matched_cache"] > 5.0   # about an order of magnitude lower error


def test_advantage_tracks_sink_strength():
    rows = {r["sink_boost"]: r for r in win_tracks_sink_strength()}
    # with no sinks the window's worst case is small; with strong sinks it blows up while mass stays bounded
    assert rows[0.0]["window_max_err"] < 0.5
    assert rows[8.0]["window_max_err"] > 3.0
    assert rows[8.0]["mass_max_err"] < 0.3               # mass-budget worst case stays bounded


def test_worst_case_tail_is_bounded():
    b = worst_case_is_bounded()
    assert b["window_tail_over_mass"] > 10               # window drops sinks; mass never does


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
