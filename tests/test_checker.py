from fractions import Fraction

import numpy as np
import pytest

from stepaudit.checker import ParseError, check_trace, evaluate
from stepaudit.problems import Problem, Step, sample_problems


def chain():
    # 48 * 12 = 576, 576 - 7 = 569, 569 + 12 = 581 ; givens 48, 12, 7
    steps = (Step("*", 48, 12, 1, 576), Step("-", 576, 7, 2, 569), Step("+", 569, 12, 1, 581))
    return Problem((48, 12, 7), steps, "exact")


def test_reference_solutions_pass():
    for p in sample_problems(np.random.default_rng(5), 1500):
        ck = check_trace(p, p.solution_text())
        assert ck.parsed and ck.process_valid and ck.answer_correct, (p.text(), ck.problems)


def test_slip_is_caught_at_its_step():
    ck = check_trace(chain(), "48 * 12 = 576\n576 - 7 = 568\n568 + 12 = 580\nAnswer: 580")
    assert not ck.process_valid and ck.first_error == 1 and not ck.answer_correct


def test_compensated_slip_gives_correct_answer_invalid_reasoning():
    ck = check_trace(chain(), "48 * 12 = 586\n586 - 7 = 569\n569 + 12 = 581\nAnswer: 581")
    assert ck.answer_correct and not ck.process_valid and ck.first_error == 0
    assert ck.verdict == "correct answer, invalid reasoning"


def test_ungrounded_number_is_caught():
    ck = check_trace(chain(), "48 * 12 = 576\n576 - 9 = 567\n567 + 14 = 581\nAnswer: 581")
    assert not ck.process_valid
    assert ck.steps[1].ungrounded == [Fraction(9)] and ck.steps[1].arithmetic_ok


def test_grounded_wrong_operand_is_a_blind_spot():
    # uses 12 where the problem meant 7: arithmetic and grounding both pass
    ck = check_trace(chain(), "48 * 12 = 576\n576 - 12 = 564\n564 + 12 = 576\nAnswer: 576")
    assert ck.process_valid and not ck.answer_correct


def test_answer_must_follow_from_last_step():
    ck = check_trace(chain(), "48 * 12 = 576\n576 - 7 = 569\n569 + 12 = 581\nAnswer: 591")
    assert not ck.consistent and not ck.process_valid


def test_missing_answer_or_steps():
    assert not check_trace(chain(), "48 * 12 = 576").process_valid
    ck = check_trace(chain(), "Answer: 581")
    assert ck.answer_correct and not ck.process_valid


def test_choice_answers_by_letter_or_value():
    steps = (Step("+", 10, 5, 1, 15),)
    p = Problem((10, 5), steps, "choice", options=(14, 15, 16, 25))
    assert check_trace(p, "10 + 5 = 15\nAnswer: B").process_valid
    assert check_trace(p, "10 + 5 = 15\nAnswer: 15").answer_correct


def test_evaluate_symbols_and_negatives():
    assert evaluate("3 × (4 + 5)")[0] == 27
    assert evaluate("84 ÷ 7")[0] == 12
    assert evaluate("6 x 7")[0] == 42
    v, nums = evaluate("-63 * 7")
    assert v == -441 and nums == [Fraction(-63), Fraction(7)]
    assert evaluate("5 - -3")[0] == 8
    assert evaluate("7 / 2")[0] == Fraction(7, 2)


@pytest.mark.parametrize("bad", ["__import__('os')", "2 ** 3", "1 +", "(1 + 2", "abc"])
def test_evaluate_rejects_non_arithmetic(bad):
    with pytest.raises(ParseError):
        evaluate(bad)
