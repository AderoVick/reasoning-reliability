"""Imperfect verifiers of written reasoning.

Each verifier returns 1 when it flags a trace's reasoning as invalid.

``checker``   the exact local checker in :mod:`stepaudit.checker`, applied to
              the steps that can be extracted from free-text reasoning.  Each
              step is extracted with probability ``p_extract``; an extracted
              step is checked exactly (wrong arithmetic, ungrounded numbers),
              and an answer that does not follow from the chain is caught when
              the last step is extracted.  It cannot see a grounded wrong
              operand.  A small share of traces are unreadable and flagged
              (fail closed).
``judge``     a model-based grader, simulated: each error type in a trace is
              noticed with its own probability, and the false-alarm rate on
              valid traces rises with chain length.
``resolver``  re-solves the problem and compares each stated intermediate
              value with its own; it aligns a given step with probability
              ``p_align`` and its own slips cause false alarms.  It cannot see
              an error that leaves every stated value on the reference chain.

Two regimes are used in the study:

* ``independent`` - every verifier has one sensitivity and one false-alarm
  rate whatever the error type, and verifiers err independently.  This is the
  conditional-independence assumption of latent class models.
* ``realistic`` - the three verifiers above.  Some error types (a wrong but
  grounded operand) are hard for two verifiers at once, so their errors are
  positively dependent given the true class.
"""

from __future__ import annotations

import numpy as np

from .checker import check_trace
from .problems import Problem
from .reasoners import Trace

NAMES = ("checker", "judge", "resolver")

INDEPENDENT_SE = np.array([0.75, 0.65, 0.80])
INDEPENDENT_FP = np.array([0.03, 0.10, 0.05])

JUDGE_DETECT = {"slip": 0.70, "copy": 0.55, "operand": 0.30, "fix": 0.35,
                "rationalized": 0.50, "mismatch": 0.75}
JUDGE_FP_BASE, JUDGE_FP_PER_STEP, JUDGE_FP_CAP = 0.02, 0.01, 0.15
RESOLVER_ALIGN, RESOLVER_OWN_SLIP = 0.85, 0.01
CHECKER_EXTRACT, CHECKER_UNREADABLE = 0.60, 0.02


def independent(valid: np.ndarray, rng: np.random.Generator,
                se: np.ndarray = INDEPENDENT_SE, fp: np.ndarray = INDEPENDENT_FP) -> np.ndarray:
    """Flags from conditionally independent verifiers, given true validity."""
    valid = np.asarray(valid, dtype=bool)
    p = np.where(valid[:, None], fp[None, :], se[None, :])
    return (rng.random(p.shape) < p).astype(np.int8)


def judge_flag_prob(trace: Trace, length: int) -> float:
    fp = min(JUDGE_FP_CAP, JUDGE_FP_BASE + JUDGE_FP_PER_STEP * length)
    miss = 1.0 - fp
    for e in trace.errors:
        miss *= 1.0 - JUDGE_DETECT[e]
    return 1.0 - miss


def resolver_flag_prob(trace: Trace, length: int) -> float:
    miss = (1.0 - RESOLVER_OWN_SLIP) ** length
    miss *= (1.0 - RESOLVER_ALIGN) ** len(trace.deviating)
    return 1.0 - miss


def checker_flag(problem: Problem, trace: Trace) -> int:
    """The exact checker on the full trace text (every step extracted)."""
    return int(not check_trace(problem, trace.text(problem)).process_valid)


def checker_extracted_flag(trace: Trace, length: int, rng: np.random.Generator) -> int:
    """The exact checker when each step is extracted from free text with probability CHECKER_EXTRACT.

    ``trace.bad_lines`` and ``trace.inconsistent`` are exactly what
    :func:`checker_flag` finds on the full text (tested in tests/test_verifiers.py).
    """
    if rng.random() < CHECKER_UNREADABLE:
        return 1
    seen = rng.random(length) < CHECKER_EXTRACT
    if any(seen[k] for k in trace.bad_lines):
        return 1
    return int(trace.inconsistent and seen[length - 1])


def realistic(problems: list[Problem], traces: list[Trace], rng: np.random.Generator) -> np.ndarray:
    """Flags from the extracted-step checker, the simulated judge and the simulated re-solver."""
    n = len(traces)
    out = np.zeros((n, 3), dtype=np.int8)
    u = rng.random((n, 2))
    for i, (p, t) in enumerate(zip(problems, traces)):
        out[i, 0] = checker_extracted_flag(t, p.length, rng)
        out[i, 1] = u[i, 0] < judge_flag_prob(t, p.length)
        out[i, 2] = u[i, 1] < resolver_flag_prob(t, p.length)
    return out


def flags(regime: str, problems: list[Problem], traces: list[Trace], rng: np.random.Generator) -> np.ndarray:
    if regime == "independent":
        return independent(np.array([t.valid for t in traces]), rng)
    if regime == "realistic":
        return realistic(problems, traces, rng)
    raise ValueError(f"unknown regime {regime!r}")
