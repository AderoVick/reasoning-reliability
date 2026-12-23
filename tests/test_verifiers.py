import numpy as np

from stepaudit import verifiers as V
from stepaudit.problems import sample_problems
from stepaudit.reasoners import PROFILES, simulate


def test_independent_rates():
    rng = np.random.default_rng(0)
    valid = rng.random(200_000) < 0.8
    f = V.independent(valid, rng)
    np.testing.assert_allclose(f[~valid].mean(0), V.INDEPENDENT_SE, atol=0.01)
    np.testing.assert_allclose(f[valid].mean(0), V.INDEPENDENT_FP, atol=0.005)


def test_checker_with_full_extraction_is_the_exact_checker(monkeypatch):
    monkeypatch.setattr(V, "CHECKER_EXTRACT", 1.0)
    monkeypatch.setattr(V, "CHECKER_UNREADABLE", 0.0)
    rng = np.random.default_rng(1)
    probs = sample_problems(rng, 1500)
    for prof in PROFILES.values():
        for p in probs:
            t = simulate(p, prof, rng)
            assert V.checker_extracted_flag(t, p.length, rng) == V.checker_flag(p, t)


def test_flag_probabilities_are_probabilities():
    rng = np.random.default_rng(2)
    probs = sample_problems(rng, 500)
    for p in probs:
        t = simulate(p, PROFILES["sloppy"], rng)
        for f in (V.judge_flag_prob, V.resolver_flag_prob):
            q = f(t, p.length)
            assert 0 < q < 1
            if t.valid:
                assert q <= 0.16
