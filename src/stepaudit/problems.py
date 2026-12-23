"""Multi-step arithmetic problems with exact step-level ground truth.

A problem is a chain of operations.  Step k combines the running value with
an operand that is either a new number or a number already stated in the
problem.  Every intermediate value is known exactly, so any written solution
can be checked step by step, and the chance that a wrong chain still lands on
the right answer is controlled by the answer format (the problem "family"):

* ``exact``      report the final value itself;
* ``last_digit`` report only its last digit (ten possible answers);
* ``choice``     pick one of four options (the nearest option is chosen when
                 the computed value is not among them).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FAMILIES = ("exact", "last_digit", "choice")
OPS = ("+", "-", "*", "/")
OP_P = (0.30, 0.25, 0.25, 0.20)
REUSE_P = 0.25          # chance that an operand repeats a number already stated
MAX_VALUE = 100_000
LETTERS = "ABCD"
_VERB = {"+": "add {b}", "-": "subtract {b}", "*": "multiply by {b}", "/": "divide by {b}"}


@dataclass(frozen=True)
class Step:
    op: str
    a: int        # running value before the step
    b: int        # operand
    b_ref: int    # index of the operand in Problem.givens
    value: int    # result of the step


@dataclass(frozen=True)
class Problem:
    givens: tuple[int, ...]           # numbers stated in the problem, in order of first mention
    steps: tuple[Step, ...]
    family: str
    options: tuple[int, ...] = ()     # four candidate final values (family "choice")

    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def final_value(self) -> int:
        return self.steps[-1].value

    @property
    def answer(self) -> int:
        return report(self, self.final_value)

    def answer_text(self, answer: int | None = None) -> str:
        answer = self.answer if answer is None else answer
        return LETTERS[answer] if self.family == "choice" else str(answer)

    def text(self) -> str:
        parts = [f"Start with {self.givens[0]}."]
        for k, st in enumerate(self.steps, 1):
            verb = _VERB[st.op].format(b=st.b)
            parts.append(f"({k}) {verb[0].upper()}{verb[1:]}.")
        if self.family == "exact":
            parts.append("What is the result?")
        elif self.family == "last_digit":
            parts.append("What is the last digit of the result?")
        else:
            opts = "  ".join(f"{LETTERS[i]}) {v}" for i, v in enumerate(self.options))
            parts.append(f"Which is the result?  {opts}")
        return " ".join(parts)

    def solution_text(self) -> str:
        """A fully valid reference solution in the line format the checker reads."""
        lines = [f"{st.a} {st.op} {st.b} = {st.value}" for st in self.steps]
        lines.append(f"Answer: {self.answer_text()}")
        return "\n".join(lines)


def apply(op: str, a: int, b: int) -> int:
    """Exact integer result of ``a op b``; raises ValueError for inexact division."""
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        if b == 0 or a % b:
            raise ValueError(f"{a} / {b} is not an integer")
        return a // b
    raise ValueError(f"unknown operator {op!r}")


def report(problem: Problem, value: int) -> int:
    """The answer a solver reports when its chain ends at ``value``."""
    if problem.family == "exact":
        return int(value)
    if problem.family == "last_digit":
        return abs(int(value)) % 10
    if problem.family == "choice":
        dist = [abs(int(value) - o) for o in problem.options]
        return int(np.argmin(dist))  # exact match, else nearest (ties: first)
    raise ValueError(f"unknown family {problem.family!r}")


def value_for_answer(problem: Problem, answer: int, near: int) -> int:
    """A chain end value, close to ``near``, that reports ``answer``."""
    if problem.family == "exact":
        return int(answer)
    if problem.family == "last_digit":
        base = abs(int(near)) - abs(int(near)) % 10
        return max(base + int(answer), int(answer) if answer > 0 else 10)
    return int(problem.options[answer])


_OP_CUM = np.cumsum(OP_P)


def _draw_step(rng: np.random.Generator, cur: int, givens: list[int]):
    for _ in range(60):
        u = rng.random(4)
        op = OPS[min(int(np.searchsorted(_OP_CUM, u[0], side="right")), 3)]
        if len(givens) > 1 and u[1] < REUSE_P:
            ref = int(u[2] * len(givens))
            b = givens[ref]
        else:
            ref = None
            if op in "+-":
                b = 2 + int(u[3] * 58)
            elif op == "*":
                b = 2 + int(u[3] * 8)
            else:
                divisors = [d for d in range(2, 13) if cur % d == 0]
                if not divisors:
                    continue
                b = divisors[int(u[3] * len(divisors))]
        if op == "-" and cur - b < 1:
            continue
        if op == "/" and (b < 2 or cur % b):
            continue
        if op == "*" and (b < 2 or cur * b > MAX_VALUE):
            continue
        if op == "+" and cur + b > MAX_VALUE:
            continue
        return op, b, ref
    b = int(rng.integers(2, 60))
    return ("-", b, None) if cur - b >= 1 else ("+", b, None)


_DELTAS = np.array([1, -1, 2, -2, 10, -10, 9, -9, 11, -11])


def _options(rng: np.random.Generator, value: int, last_b: int) -> tuple[int, ...]:
    deltas = list(_DELTAS[rng.permutation(_DELTAS.size)]) + [last_b, -last_b, 20, 30]
    opts = [value]
    for d in deltas:
        v = value + int(d)
        if v > 0 and v not in opts:
            opts.append(v)
        if len(opts) == 4:
            break
    order = rng.permutation(4)
    return tuple(int(opts[i]) for i in order)


def generate(rng: np.random.Generator, length: int, family: str) -> Problem:
    """One random problem with ``length`` steps."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if length < 1:
        raise ValueError("a problem needs at least one step")
    cur = 6 + int(rng.random() * 54)
    givens = [cur]
    steps = []
    for _ in range(length):
        op, b, ref = _draw_step(rng, cur, givens)
        if ref is None:
            givens.append(b)
            ref = len(givens) - 1
        value = apply(op, cur, b)
        steps.append(Step(op, cur, b, ref, value))
        cur = value
    options = _options(rng, cur, steps[-1].b) if family == "choice" else ()
    return Problem(tuple(givens), tuple(steps), family, options)


def sample_problems(rng: np.random.Generator, n: int, lengths=(3, 8),
                    family_p=(0.5, 0.25, 0.25)) -> list[Problem]:
    """``n`` problems with lengths uniform on ``lengths`` (inclusive) and a family mix."""
    lo, hi = lengths
    lens = rng.integers(lo, hi + 1, size=n)
    fams = rng.choice(len(FAMILIES), size=n, p=family_p)
    return [generate(rng, int(L), FAMILIES[f]) for L, f in zip(lens, fams)]
