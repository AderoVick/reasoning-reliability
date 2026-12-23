"""Exact local checking of a written solution.

The checker reads one step per line, ``<expression> = <number>``, and a final
``Answer: ...`` line.  It is meant for real model outputs: ask the model to
write its working in this format, then call :func:`check_trace`.

For every step it verifies

* **arithmetic** - the expression really evaluates to the stated number
  (exact rational arithmetic; no ``eval``);
* **grounding**  - every number used was stated in the problem or produced by
  an earlier step.

and for the whole trace it verifies that the reported answer follows from the
last step.  A trace passes only if it parses and every check holds.

The checker is *local*: it cannot tell that a grounded number is the wrong
quantity (for example adding 12 where the problem meant 7, when both appear
in the problem).  The study in this repository measures exactly that blind
spot.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction

from .problems import LETTERS, Problem, report

_NUM = re.compile(r"\d+(?:\.\d+)?")
_STEP = re.compile(r"^\s*(?:step\s*\d+\s*[:.)]\s*)?(?P<lhs>[-+*/×÷xX()\d\s.]+?)\s*=\s*(?P<rhs>-?\d+(?:\.\d+)?)\s*\.?\s*$", re.I)
_ANSWER = re.compile(r"^\s*(?:final\s+)?answer\s*(?:is)?\s*[:=]?\s*\(?(?P<ans>-?\d+|[A-Da-d])\)?\s*\.?\s*$", re.I)


class ParseError(ValueError):
    pass


def _tokens(expr: str) -> list[str]:
    expr = expr.replace("×", "*").replace("÷", "/")
    expr = re.sub(r"(?<=\d)\s*[xX]\s*(?=[\d(])", "*", expr)
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)
    out, i = [], 0
    while i < len(expr):
        c = expr[i]
        if c.isspace():
            i += 1
        elif c in "+-*/()":
            out.append(c)
            i += 1
        elif c.isdigit():
            m = _NUM.match(expr, i)
            out.append(m.group(0))
            i = m.end()
        else:
            raise ParseError(f"unexpected character {c!r}")
    return out


class _Parser:
    """Recursive-descent parser for + - * / and parentheses over exact rationals."""

    def __init__(self, tokens: list[str]):
        self.t, self.i, self.numbers = tokens, 0, []

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expr(self) -> Fraction:
        v = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            w = self.term()
            v = v + w if op == "+" else v - w
        return v

    def term(self) -> Fraction:
        v = self.factor()
        while self.peek() in ("*", "/"):
            op = self.take()
            w = self.factor()
            if op == "/" and w == 0:
                raise ParseError("division by zero")
            v = v * w if op == "*" else v / w
        return v

    def factor(self) -> Fraction:
        tok = self.take()
        if tok == "-":
            nxt = self.peek()
            if nxt is not None and _NUM.fullmatch(nxt):   # a negative number, e.g. "-63 * 7"
                self.take()
                v = -Fraction(nxt)
                self.numbers.append(v)
                return v
            return -self.factor()
        if tok == "(":
            v = self.expr()
            if self.take() != ")":
                raise ParseError("missing )")
            return v
        if tok is None or not _NUM.fullmatch(tok):
            raise ParseError(f"expected a number, got {tok!r}")
        v = Fraction(tok)
        self.numbers.append(v)
        return v


def evaluate(expr: str) -> tuple[Fraction, list[Fraction]]:
    """Exact value of an arithmetic expression and the numbers it uses."""
    p = _Parser(_tokens(expr))
    if not p.t:
        raise ParseError("empty expression")
    v = p.expr()
    if p.peek() is not None:
        raise ParseError(f"unexpected {p.peek()!r}")
    return v, p.numbers


@dataclass
class StepCheck:
    line: str
    stated: Fraction
    actual: Fraction | None
    arithmetic_ok: bool
    ungrounded: list[Fraction] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.arithmetic_ok and not self.ungrounded


@dataclass
class TraceCheck:
    steps: list[StepCheck]
    answer: int | None          # reported answer (option index for multiple choice)
    answer_correct: bool
    consistent: bool            # the reported answer follows from the last step
    parsed: bool
    problems: list[str]

    @property
    def process_valid(self) -> bool:
        return self.parsed and self.consistent and all(s.ok for s in self.steps)

    @property
    def first_error(self) -> int | None:
        for k, s in enumerate(self.steps):
            if not s.ok:
                return k
        return None

    @property
    def verdict(self) -> str:
        a = "correct answer" if self.answer_correct else "wrong answer"
        r = "valid reasoning" if self.process_valid else "invalid reasoning"
        return f"{a}, {r}"


def _answer_value(problem: Problem, text: str) -> int:
    text = text.strip()
    if problem.family == "choice":
        if text.upper() in LETTERS:
            return LETTERS.index(text.upper())
        v = int(text)
        return problem.options.index(v) if v in problem.options else -1
    return int(text)


def check_trace(problem: Problem, text: str) -> TraceCheck:
    """Check a written solution of ``problem`` line by line."""
    known = {Fraction(g) for g in problem.givens}
    steps: list[StepCheck] = []
    answer, notes = None, []
    for raw in text.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _ANSWER.match(line)
        if m:
            try:
                answer = _answer_value(problem, m.group("ans"))
            except ValueError:
                notes.append(f"unreadable answer: {line}")
            continue
        m = _STEP.match(line)
        if not m:
            notes.append(f"not a step: {line}")
            continue
        stated = Fraction(m.group("rhs"))
        try:
            actual, used = evaluate(m.group("lhs"))
        except (ParseError, ZeroDivisionError) as err:
            notes.append(f"{line}: {err}")
            steps.append(StepCheck(line, stated, None, False))
            continue
        ungrounded = [u for u in used if u not in known]
        steps.append(StepCheck(line, stated, actual, actual == stated, ungrounded))
        known.add(stated)
    parsed = bool(steps) and answer is not None and not notes
    if not steps:
        notes.append("no steps")
    if answer is None:
        notes.append("no answer line")
    consistent = False
    if steps and answer is not None:
        last = steps[-1].stated
        consistent = last.denominator == 1 and report(problem, int(last)) == answer
    correct = answer is not None and answer == problem.answer
    return TraceCheck(steps, answer, correct, consistent, parsed, notes)
