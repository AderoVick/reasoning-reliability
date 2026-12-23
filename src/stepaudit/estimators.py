"""Estimators of the share of correct answers that rest on invalid reasoning.

All estimators work on the items whose final answer is correct.  For each
such item we may have binary flags from K verifiers (1 = reasoning flagged as
invalid) and, for an audited subsample, the true label from an expert.

Every function returns an :class:`Estimate` with a point estimate and a 95%
confidence interval.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

Z95 = float(stats.norm.ppf(0.975))


@dataclass(frozen=True)
class Estimate:
    est: float
    lo: float
    hi: float

    @property
    def width(self) -> float:
        return self.hi - self.lo

    def covers(self, truth: float) -> bool:
        return self.lo - 1e-12 <= truth <= self.hi + 1e-12


def wilson(x: float, n: float, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion (n may be an effective sample size)."""
    if n <= 0:
        return 0.0, 1.0
    p = min(max(x / n, 0.0), 1.0)
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# --- methods that use verifier flags only -----------------------------------

def outcome_only() -> Estimate:
    """Accuracy-only evaluation: every correct answer is taken to be well reasoned."""
    return Estimate(0.0, 0.0, 0.0)


def plugin(flags: np.ndarray) -> Estimate:
    """Share flagged by one verifier, treating its flags as the truth."""
    flags = np.asarray(flags)
    n = flags.size
    x = float(flags.sum())
    lo, hi = wilson(x, n)
    return Estimate(x / n if n else 0.0, lo, hi)


def rogan_gladen(flags: np.ndarray, se: float, sp: float, n_pos: int, n_neg: int) -> Estimate:
    """Misclassification-corrected prevalence (Rogan & Gladen 1978).

    ``se`` and ``sp`` are the verifier's sensitivity and specificity estimated
    on a calibration set with ``n_pos`` invalid and ``n_neg`` valid traces; the
    delta-method variance includes their sampling error.
    """
    flags = np.asarray(flags)
    n = flags.size
    p = flags.mean()
    j = se + sp - 1
    if j <= 0.05:
        return Estimate(float(p), 0.0, 1.0)
    theta = (p + sp - 1) / j
    var = (p * (1 - p) / n
           + theta ** 2 * se * (1 - se) / max(n_pos, 1)
           + (1 - theta) ** 2 * sp * (1 - sp) / max(n_neg, 1)) / j ** 2
    h = Z95 * np.sqrt(var)
    t = float(np.clip(theta, 0, 1))
    return Estimate(t, float(np.clip(theta - h, 0, 1)), float(np.clip(theta + h, 0, 1)))


# --- latent class model -----------------------------------------------------

def patterns(flags: np.ndarray) -> np.ndarray:
    """Integer code of each item's flag pattern (bit k = verifier k)."""
    flags = np.asarray(flags, dtype=np.int64)
    return (flags << np.arange(flags.shape[1])).sum(axis=1)


def _pattern_bits(K: int) -> np.ndarray:
    return ((np.arange(2 ** K)[:, None] >> np.arange(K)) & 1).astype(float)


@dataclass(frozen=True)
class LatentClassFit:
    prevalence: float
    se: np.ndarray
    sp: np.ndarray
    posterior: np.ndarray       # P(invalid | pattern), one entry per pattern code
    loglik: float
    iterations: int


def _em(counts: np.ndarray, lab: np.ndarray, pi: np.ndarray, se: np.ndarray, sp: np.ndarray,
        max_iter: int, tol: float):
    """EM for a batch of independent latent class fits.

    counts (B, P), lab (B, P, 2), pi (B,), se and sp (B, K).
    """
    P = counts.shape[1]
    K = int(round(np.log2(P)))
    bits = _pattern_bits(K)                      # (P, K)
    eps = 1e-6
    ll_old = np.full(counts.shape[0], -np.inf)
    it = 0

    def lik(pi, se, sp):
        l1 = pi[:, None] * np.prod(np.where(bits[None] == 1, se[:, None, :], 1 - se[:, None, :]), axis=2)
        l0 = (1 - pi)[:, None] * np.prod(np.where(bits[None] == 1, 1 - sp[:, None, :], sp[:, None, :]), axis=2)
        return l1, l0

    for it in range(1, max_iter + 1):
        l1, l0 = lik(pi, se, sp)
        w = l1 / (l1 + l0)
        ll = (counts * np.log(l1 + l0)).sum(1) + (lab[..., 1] * np.log(l1)).sum(1) + (lab[..., 0] * np.log(l0)).sum(1)
        m1 = counts * w + lab[..., 1]
        m0 = counts * (1 - w) + lab[..., 0]
        s1, s0 = m1.sum(1), m0.sum(1)
        pi = np.clip(s1 / np.maximum(s1 + s0, eps), eps, 1 - eps)
        se = np.clip((m1 @ bits) / np.maximum(s1, eps)[:, None], eps, 1 - eps)
        sp = np.clip((m0 @ (1 - bits)) / np.maximum(s0, eps)[:, None], eps, 1 - eps)
        if np.all(np.abs(ll - ll_old) < tol * (1 + np.abs(ll))):
            ll_old = ll
            break
        ll_old = ll
    l1, l0 = lik(pi, se, sp)
    return pi, se, sp, l1 / (l1 + l0), ll_old, it


def dawid_skene(counts: np.ndarray, labelled: np.ndarray | None = None, *, max_iter: int = 1000,
                tol: float = 1e-10, init: tuple | None = None) -> LatentClassFit:
    """Two-class latent class model for K binary verifiers, fitted by EM.

    ``counts[y]`` is the number of unlabelled items with flag pattern code y.
    ``labelled[y, z]`` (optional) counts audited items with pattern y and true
    class z (1 = invalid); their class is known in the E-step, so the fit is
    semi-supervised (Dawid & Skene 1979).  Starting values assume verifiers
    are better than chance, which fixes the labelling of the two classes.
    """
    counts = np.asarray(counts, dtype=float)[None]
    P = counts.shape[1]
    K = int(round(np.log2(P)))
    lab = np.zeros((1, P, 2)) if labelled is None else np.asarray(labelled, dtype=float)[None]
    pi0, se0, sp0 = init if init is not None else (0.2, np.full(K, 0.8), np.full(K, 0.9))
    pi, se, sp, w, ll, it = _em(counts, lab, np.array([pi0], dtype=float), np.array([se0], dtype=float),
                                np.array([sp0], dtype=float), max_iter, tol)
    return LatentClassFit(float(pi[0]), se[0], sp[0], w[0], float(ll[0]), it)


def dawid_skene_batch(counts: np.ndarray, labelled: np.ndarray, init: LatentClassFit,
                      max_iter: int = 500, tol: float = 1e-9) -> np.ndarray:
    """Prevalence from many fits at once (bootstrap), warm-started at ``init``."""
    B = counts.shape[0]
    pi = np.full(B, init.prevalence)
    se = np.tile(init.se, (B, 1))
    sp = np.tile(init.sp, (B, 1))
    return _em(counts.astype(float), labelled.astype(float), pi, se, sp, max_iter, tol)[0]


def latent_class(flags: np.ndarray, rng: np.random.Generator, audit_idx: np.ndarray | None = None,
                 audit_invalid: np.ndarray | None = None, n_boot: int = 200) -> tuple[Estimate, LatentClassFit]:
    """Latent class estimate with a percentile bootstrap interval.

    With ``audit_idx`` / ``audit_invalid`` the audited items enter with known
    class (semi-supervised fit).  The bootstrap resamples items, keeping the
    audited and unaudited parts separate.
    """
    codes = patterns(flags)
    P = 2 ** flags.shape[1]
    lab_mask = np.zeros(codes.size, dtype=bool)
    lab = np.zeros((P, 2))
    if audit_idx is not None:
        lab_mask[audit_idx] = True
        np.add.at(lab, (codes[audit_idx], np.asarray(audit_invalid, dtype=int)), 1)
    counts = np.bincount(codes[~lab_mask], minlength=P).astype(float)
    fit = dawid_skene(counts, lab if audit_idx is not None else None)
    n_u = int(counts.sum())
    n_l = int(lab.sum())
    cu = rng.multinomial(n_u, counts / max(n_u, 1), size=n_boot)
    if n_l:
        cl = rng.multinomial(n_l, lab.ravel() / n_l, size=n_boot).reshape(n_boot, P, 2)
    else:
        cl = np.zeros((n_boot, P, 2))
    boots = dawid_skene_batch(cu, cl, fit)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return Estimate(fit.prevalence, float(lo), float(hi)), fit


# --- audits -------------------------------------------------------------------

def audit_srs(invalid_sample: np.ndarray) -> Estimate:
    """Expert audit of a simple random sample of correct answers."""
    x = np.asarray(invalid_sample)
    lo, hi = wilson(float(x.sum()), x.size)
    return Estimate(float(x.mean()), lo, hi)


def allocate(N_h: np.ndarray, n: int, p_guess: np.ndarray | None = None, min_per: int = 2) -> np.ndarray:
    """Audit sample sizes per stratum.

    Proportional to N_h when ``p_guess`` is None, otherwise Neyman allocation
    n_h proportional to N_h * sqrt(p_h (1 - p_h)).  Every non-empty stratum
    gets at least ``min_per`` (or all its items), no stratum gets more than
    it has, and the sizes sum to ``min(n, N)``.
    """
    N_h = np.asarray(N_h, dtype=int)
    n = int(min(n, N_h.sum()))
    if p_guess is None:
        weight = N_h.astype(float)
    else:
        p = np.clip(np.asarray(p_guess, dtype=float), 0.01, 0.99)
        weight = N_h * np.sqrt(p * (1 - p))
    alloc = np.minimum(N_h, np.where(N_h > 0, min_per, 0))
    while alloc.sum() > n:                       # tiny budgets: drop the smallest strata's floor
        i = int(np.argmax(alloc))
        alloc[i] -= 1
    remaining = n - alloc.sum()
    while remaining > 0:
        room = N_h - alloc
        w = np.where(room > 0, weight, 0.0)
        if w.sum() <= 0:
            w = room.astype(float)
        target = alloc + remaining * w / w.sum()
        add = np.minimum(np.floor(target - alloc).astype(int), room)
        if add.sum() == 0:
            i = int(np.argmax(np.where(room > 0, target - alloc, -np.inf)))
            add[i] = 1
        alloc += add
        remaining = n - alloc.sum()
    return alloc


def stratified(N_h: np.ndarray, n_h: np.ndarray, x_h: np.ndarray) -> Estimate:
    """Two-phase stratified estimator of the invalid share.

    Phase one (verifier flags) puts every correct answer in a stratum of size
    N_h; phase two audits n_h of them at random and finds x_h invalid.  The
    variance uses the finite population correction and, to avoid zero
    variance from empty or full strata, the smoothed share (x+0.5)/(n+1);
    the interval is a Wilson interval at the effective sample size.
    """
    N_h, n_h, x_h = (np.asarray(v, dtype=float) for v in (N_h, n_h, x_h))
    N = N_h.sum()
    W = N_h / N
    use = n_h > 0
    p_h = np.where(use, x_h / np.maximum(n_h, 1), 0.0)
    est = float((W * p_h).sum())
    ps = (x_h + 0.5) / (n_h + 1)
    fpc = np.where(use, 1 - n_h / np.maximum(N_h, 1), 0.0)
    var = float((W ** 2 * fpc * ps * (1 - ps) / np.maximum(n_h, 1))[use].sum())
    if var <= 0:
        return Estimate(est, est, est)
    t = float((W * ps).sum())
    n_eff = t * (1 - t) / var
    lo, hi = wilson(est * n_eff, n_eff)
    return Estimate(est, lo, hi)


def two_phase(flags: np.ndarray, invalid: np.ndarray, n: int, rng: np.random.Generator,
              p_guess_by_pattern: np.ndarray | None = None) -> tuple[Estimate, np.ndarray]:
    """Audit ``n`` correct answers stratified by the number of verifiers that flag them.

    With ``p_guess_by_pattern`` (for example a latent class posterior) the
    audit uses Neyman allocation; otherwise proportional allocation.  Returns
    the estimate and the indices of the audited items.  The estimator is
    design-unbiased whatever the verifiers' error structure.
    """
    flags = np.asarray(flags)
    stratum = flags.sum(axis=1)
    H = flags.shape[1] + 1
    N_h = np.bincount(stratum, minlength=H)
    p_guess = None
    if p_guess_by_pattern is not None:
        codes = patterns(flags)
        post = np.asarray(p_guess_by_pattern)[codes]
        p_guess = np.array([post[stratum == h].mean() if N_h[h] else 0.5 for h in range(H)])
    n_h = allocate(N_h, n, p_guess)
    picked, x_h = [], np.zeros(H)
    for h in range(H):
        if n_h[h] == 0:
            continue
        idx = rng.choice(np.flatnonzero(stratum == h), size=int(n_h[h]), replace=False)
        picked.append(idx)
        x_h[h] = np.asarray(invalid)[idx].sum()
    return stratified(N_h, n_h, x_h), np.concatenate(picked) if picked else np.array([], dtype=int)


def audit_size_for_margin(N_h: np.ndarray, p_h: np.ndarray, margin: float, neyman: bool = True) -> int:
    """Smallest total audit giving a 95% half-width of at most ``margin`` (normal approximation)."""
    N_h = np.asarray(N_h, dtype=float)
    p_h = np.clip(np.asarray(p_h, dtype=float), 1e-4, 1 - 1e-4)
    W = N_h / N_h.sum()
    S = np.sqrt(p_h * (1 - p_h))
    target_var = (margin / Z95) ** 2
    lo, hi = 1, int(N_h.sum())
    while lo < hi:
        mid = (lo + hi) // 2
        n_h = allocate(N_h.astype(int), mid, p_h if neyman else None, min_per=1)
        fpc = 1 - n_h / np.maximum(N_h, 1)
        var = float((W ** 2 * fpc * S ** 2 / np.maximum(n_h, 1))[n_h > 0].sum())
        if var <= target_var:
            hi = mid
        else:
            lo = mid + 1
    return lo
