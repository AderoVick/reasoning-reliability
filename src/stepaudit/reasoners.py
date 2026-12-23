"""Simulated reasoners with known error processes.

A reasoner writes one line per problem step and then an answer.  Its errors
are drawn from a small set of mechanisms seen in written chains of thought:

``slip``          the stated result of a step is wrong (a + b = c with c off by
                  one, ten, a transposed digit, or a rounded inexact division);
``copy``          a step starts from a value other than the previous result;
``operand``       a step uses the wrong number from the problem;
``fix``           after going off track, a later step quietly states the value
                  the correct chain would have, although its own arithmetic
                  does not give it;
``rationalized``  the answer comes from recall and the last step is altered so
                  that the chain appears to reach it;
``mismatch``      the answer comes from recall and does not follow from the
                  chain at all.

Every error leaves the written reasoning invalid.  Because each trace carries
its true error set, the study knows exactly which correct answers rest on
invalid reasoning, and through which mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .problems import Problem, apply, report, value_for_answer

MECHANISMS = ("compensation", "chance", "rationalization")


@dataclass(frozen=True)
class Profile:
    name: str
    p_slip: float          # per step
    p_copy: float          # per step (from the second step on)
    p_operand: float       # per step
    p_fix: float           # per step while off track
    p_shortcut: float      # per problem: answer from recall
    q_recall: float        # recalled answer is right
    shortcut_mult: float = 4.0   # error rates are this much higher in rationalized chains


PROFILES = {
    "careful": Profile("careful", p_slip=0.012, p_copy=0.004, p_operand=0.008, p_fix=0.15,
                       p_shortcut=0.02, q_recall=0.60),
    "recall": Profile("recall", p_slip=0.020, p_copy=0.006, p_operand=0.015, p_fix=0.15,
                      p_shortcut=0.15, q_recall=0.80),
    "sloppy": Profile("sloppy", p_slip=0.040, p_copy=0.012, p_operand=0.030, p_fix=0.25,
                      p_shortcut=0.05, q_recall=0.60),
}


@dataclass
class Trace:
    lines: list[tuple[int, str, int, int]]   # (a, op, b, stated result)
    answer: int
    errors: frozenset[str]
    shortcut: bool
    answer_correct: bool
    final_value: int
    back_on_track: bool = True                       # the chain ends at the reference final value
    deviating: tuple[int, ...] = field(default=())   # steps whose stated value differs from the reference
    bad_lines: tuple[int, ...] = field(default=())   # steps that fail the local check (arithmetic or grounding)
    inconsistent: bool = False                       # the answer does not follow from the last step

    @property
    def valid(self) -> bool:
        return not self.errors

    @property
    def mechanism(self) -> str | None:
        """How a correct answer came from invalid reasoning (None otherwise).

        ``rationalization``: the answer was recalled and the chain made to fit;
        ``compensation``: the chain went wrong but ends at the right value;
        ``chance``: the chain ends at a wrong value that still reports the
        right answer (same last digit, or nearest multiple-choice option).
        """
        if not self.answer_correct or self.valid:
            return None
        if self.shortcut:
            return "rationalization"
        return "compensation" if self.back_on_track else "chance"

    def text(self, problem: Problem) -> str:
        out = [f"{a} {op} {b} = {c}" for a, op, b, c in self.lines]
        out.append(f"Answer: {problem.answer_text(self.answer)}")
        return "\n".join(out)


def _perturb(rng: np.random.Generator, v: int) -> int:
    for _ in range(20):
        u = rng.random()
        if u < 0.35:
            w = v + int(rng.choice([-1, 1]))
        elif u < 0.60:
            w = v + int(rng.choice([-10, 10]))
        elif u < 0.75:
            w = v + int(rng.choice([-2, 2]))
        else:
            s = str(abs(v))
            if len(s) < 2:
                w = v + 1
            else:
                i = int(rng.integers(0, len(s) - 1))
                t = s[:i] + s[i + 1] + s[i] + s[i + 2:]
                w = int(t) if t[0] != "0" else v + 1
        if w != v and w > 0:
            return w
    return v + 1


def _loose(op: str, a: int, b: int) -> tuple[int, bool]:
    """Result a reasoner writes for a op b, and whether it is exact."""
    if op == "/":
        if b == 0:
            return a, False
        if a % b:
            return int(round(a / b)), False
    return apply(op, a, b), True


def _wrong_answer(rng: np.random.Generator, problem: Problem) -> int:
    key = problem.answer
    if problem.family == "exact":
        return key + int(rng.choice([-10, -2, -1, 1, 2, 10]))
    if problem.family == "last_digit":
        return int(rng.choice([d for d in range(10) if d != key]))
    return int(rng.choice([i for i in range(4) if i != key]))


def simulate(problem: Problem, profile: Profile, rng: np.random.Generator) -> Trace:
    """One written solution of ``problem`` by a reasoner with ``profile``."""
    shortcut = bool(rng.random() < profile.p_shortcut)
    m = profile.shortcut_mult if shortcut else 1.0
    lines = []
    cur = problem.givens[0]
    for k, st in enumerate(problem.steps):
        a = cur
        if k > 0 and rng.random() < profile.p_copy * m:
            a = _perturb(rng, cur)
        b = st.b
        if rng.random() < profile.p_operand * m:
            alts = [g for g in problem.givens if g != st.b]
            if alts:
                b = int(alts[int(rng.integers(0, len(alts)))])
        if ((a != st.a) or (b != st.b)) and rng.random() < profile.p_fix:
            c = st.value                      # quietly back on the reference chain
        else:
            c, _ = _loose(st.op, a, b)
            if rng.random() < profile.p_slip * m:
                c = _perturb(rng, c)
        lines.append((a, st.op, b, c))
        cur = c
    final = cur
    fudged = False
    if shortcut:
        recalled = problem.answer if rng.random() < profile.q_recall else _wrong_answer(rng, problem)
        if report(problem, final) != recalled and rng.random() < 0.5:
            a, op, b, _ = lines[-1]
            final = value_for_answer(problem, recalled, final)
            lines[-1] = (a, op, b, final)
            fudged = True
        answer = recalled
    else:
        answer = report(problem, final)
    errors = classify(problem, lines, answer, fudged)
    deviating = tuple(k for k, (line, st) in enumerate(zip(lines, problem.steps)) if line[3] != st.value)
    known, bad = set(problem.givens), []
    for k, (a, op, b, c) in enumerate(lines):
        res, exact = _loose(op, a, b)
        if not (exact and res == c and a in known and b in known):
            bad.append(k)
        known.add(c)
    return Trace(lines, int(answer), errors, shortcut, int(answer) == problem.answer,
                 int(final), final == problem.final_value, deviating, tuple(bad),
                 report(problem, final) != int(answer))


def classify(problem: Problem, lines, answer: int, fudged: bool = False) -> frozenset[str]:
    """Error types present in a written trace, read off the trace itself.

    The trace is valid (empty set) exactly when every line equals the
    reference computation and the answer follows from the last line.
    """
    errors: set[str] = set()
    prev = None
    last = len(lines) - 1
    for k, ((a, op, b, c), st) in enumerate(zip(lines, problem.steps)):
        if (k == 0 and a != st.a) or (k > 0 and a != prev):
            errors.add("copy")
        if b != st.b:
            errors.add("operand")
        res, exact = _loose(op, a, b)
        if not (exact and res == c):
            if fudged and k == last:
                errors.add("rationalized")
            elif (a != st.a or b != st.b) and c == st.value:
                errors.add("fix")
            else:
                errors.add("slip")
        prev = c
    if report(problem, lines[-1][3]) != answer:
        errors.add("mismatch")
    return frozenset(errors)


def simulate_many(problems: list[Problem], profile: Profile, rng: np.random.Generator) -> list[Trace]:
    return [simulate(p, profile, rng) for p in problems]
