import numpy as np
import pytest

from stepaudit import verifiers
from stepaudit.problems import sample_problems
from stepaudit.reasoners import MECHANISMS, PROFILES, Profile, simulate

PERFECT = Profile("perfect", 0, 0, 0, 0, 0, 0)


@pytest.fixture(scope="module")
def problems():
    return sample_problems(np.random.default_rng(21), 2500)


def test_perfect_reasoner_is_always_right(problems):
    rng = np.random.default_rng(0)
    for p in problems[:500]:
        t = simulate(p, PERFECT, rng)
        assert t.valid and t.answer_correct and not t.bad_lines and not t.deviating
        assert t.text(p) == p.solution_text()


def test_always_slipping_reasoner_is_invalid(problems):
    rng = np.random.default_rng(1)
    prof = Profile("slips", p_slip=1.0, p_copy=0, p_operand=0, p_fix=0, p_shortcut=0, q_recall=0)
    for p in problems[:300]:
        t = simulate(p, prof, rng)
        assert not t.valid and "slip" in t.errors and t.bad_lines


def test_fast_checker_path_matches_full_checker(problems):
    rng = np.random.default_rng(2)
    for prof in PROFILES.values():
        for p in problems:
            t = simulate(p, prof, rng)
            fast = bool(t.bad_lines) or t.inconsistent
            assert fast == bool(verifiers.checker_flag(p, t))


def test_mechanisms(problems):
    rng = np.random.default_rng(3)
    seen = set()
    for prof in PROFILES.values():
        for p in problems:
            t = simulate(p, prof, rng)
            m = t.mechanism
            if not t.answer_correct or t.valid:
                assert m is None
                continue
            assert m in MECHANISMS
            seen.add(m)
            if m == "compensation":
                assert t.final_value == p.final_value
            if m == "chance":
                assert t.final_value != p.final_value and p.family != "exact"
    assert seen == set(MECHANISMS)


def test_every_error_leaves_a_trace(problems):
    """Each labelled error is visible: a bad line, a deviation, or an inconsistent answer."""
    rng = np.random.default_rng(4)
    for prof in PROFILES.values():
        for p in problems:
            t = simulate(p, prof, rng)
            if not t.valid:
                assert t.bad_lines or t.deviating or t.inconsistent
            else:
                assert not t.bad_lines and not t.inconsistent
