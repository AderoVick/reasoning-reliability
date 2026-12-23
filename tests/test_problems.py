import numpy as np
import pytest

from stepaudit.problems import FAMILIES, MAX_VALUE, apply, generate, report, sample_problems, value_for_answer


@pytest.fixture(scope="module")
def problems():
    return sample_problems(np.random.default_rng(7), 3000, lengths=(1, 10))


def test_chains_are_exact(problems):
    for p in problems:
        cur = p.givens[0]
        for st in p.steps:
            assert st.a == cur
            assert st.b == p.givens[st.b_ref]
            assert st.value == apply(st.op, st.a, st.b)
            assert 0 < st.value <= MAX_VALUE
            cur = st.value
        assert p.final_value == cur


def test_answer_families(problems):
    seen = set()
    for p in problems:
        seen.add(p.family)
        if p.family == "choice":
            assert len(p.options) == 4 and len(set(p.options)) == 4
            assert p.options[p.answer] == p.final_value
        elif p.family == "last_digit":
            assert p.answer == p.final_value % 10
        else:
            assert p.answer == p.final_value
    assert seen == set(FAMILIES)


def test_value_for_answer_reports_that_answer(problems):
    rng = np.random.default_rng(3)
    for p in problems[:500]:
        n_ans = {"exact": None, "last_digit": 10, "choice": 4}[p.family]
        ans = p.answer + 3 if n_ans is None else int(rng.integers(0, n_ans))
        v = value_for_answer(p, ans, p.final_value + 17)
        assert report(p, v) == ans


def test_reproducible():
    a = generate(np.random.default_rng(11), 6, "choice")
    b = generate(np.random.default_rng(11), 6, "choice")
    assert a == b


def test_division_is_exact_and_rejects_inexact():
    assert apply("/", 84, 7) == 12
    with pytest.raises(ValueError):
        apply("/", 85, 7)


def test_text_mentions_every_operand(problems):
    for p in problems[:200]:
        text = p.text()
        for st in p.steps:
            assert str(st.b) in text
