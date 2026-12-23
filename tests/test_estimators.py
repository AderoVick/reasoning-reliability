import numpy as np
import pytest

from stepaudit import estimators as E


def test_wilson_reference_values():
    lo, hi = E.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = E.wilson(0, 10)
    assert lo == 0 and hi == pytest.approx(0.2775, abs=1e-4)


def test_rogan_gladen_inverts_misclassification():
    theta, se, sp = 0.2, 0.8, 0.9
    p = theta * se + (1 - theta) * (1 - sp)
    flags = np.r_[np.ones(int(round(p * 10000))), np.zeros(10000 - int(round(p * 10000)))]
    est = E.rogan_gladen(flags, se, sp, 10**6, 10**6)
    assert est.est == pytest.approx(theta, abs=1e-3)
    assert est.covers(theta)


def simulate_flags(rng, n, pi, se, sp):
    z = rng.random(n) < pi
    p = np.where(z[:, None], se[None], 1 - sp[None])
    return (rng.random((n, len(se))) < p).astype(int), z


def test_dawid_skene_recovers_parameters():
    rng = np.random.default_rng(0)
    se, sp = np.array([0.75, 0.65, 0.8]), np.array([0.97, 0.9, 0.95])
    flags, z = simulate_flags(rng, 300_000, 0.15, se, sp)
    fit = E.dawid_skene(np.bincount(E.patterns(flags), minlength=8))
    assert fit.prevalence == pytest.approx(0.15, abs=0.005)
    np.testing.assert_allclose(fit.se, se, atol=0.02)
    np.testing.assert_allclose(fit.sp, sp, atol=0.01)


def test_fully_labelled_fit_is_the_empirical_share():
    rng = np.random.default_rng(1)
    flags, z = simulate_flags(rng, 5000, 0.3, np.array([0.7, 0.7, 0.7]), np.array([0.9, 0.9, 0.9]))
    lab = np.zeros((8, 2))
    np.add.at(lab, (E.patterns(flags), z.astype(int)), 1)
    fit = E.dawid_skene(np.zeros(8), lab)
    assert fit.prevalence == pytest.approx(z.mean(), abs=1e-6)


def test_batch_matches_single_fits():
    rng = np.random.default_rng(2)
    flags, _ = simulate_flags(rng, 3000, 0.2, np.array([0.8, 0.7, 0.75]), np.array([0.95, 0.9, 0.92]))
    counts = np.bincount(E.patterns(flags), minlength=8)
    fit = E.dawid_skene(counts)
    boot = rng.multinomial(counts.sum(), counts / counts.sum(), size=5)
    batch = E.dawid_skene_batch(boot, np.zeros((5, 8, 2)), fit, max_iter=5000, tol=1e-13)
    single = [E.dawid_skene(b, max_iter=5000, tol=1e-13, init=(fit.prevalence, fit.se, fit.sp)).prevalence for b in boot]
    np.testing.assert_allclose(batch, single, atol=1e-6)


@pytest.mark.parametrize("n", [1, 5, 40, 150, 1000])
def test_allocate_respects_budget_and_caps(n):
    N_h = np.array([900, 300, 80, 3])
    for guess in (None, np.array([0.01, 0.2, 0.6, 0.95])):
        a = E.allocate(N_h, n, guess)
        assert a.sum() == min(n, N_h.sum())
        assert np.all(a <= N_h) and np.all(a >= 0)
        if n >= 8:
            assert np.all(a >= np.minimum(N_h, 2))


def test_neyman_moves_audits_to_uncertain_strata():
    N_h = np.array([1000, 1000])
    a = E.allocate(N_h, 200, np.array([0.02, 0.5]))
    assert a[1] > 2 * a[0]


def test_full_audit_is_exact():
    N_h, x_h = np.array([50, 20, 5]), np.array([1, 8, 5])
    est = E.stratified(N_h, N_h, x_h)
    assert est.est == pytest.approx(14 / 75) and est.width == 0


def test_two_phase_is_unbiased_under_dependent_flags():
    rng = np.random.default_rng(3)
    n = 2000
    z = rng.random(n) < 0.18
    severity = rng.random(n)                    # shared cause of the verifiers' detection
    p = np.where(z[:, None], 0.35 + 0.6 * severity[:, None], 0.05)
    flags = (rng.random((n, 3)) < p).astype(int)
    truth = z.mean()
    fit = E.dawid_skene(np.bincount(E.patterns(flags), minlength=8))
    ests = [E.two_phase(flags, z, 150, rng, fit.posterior)[0].est for _ in range(3000)]
    se = np.std(ests) / np.sqrt(len(ests))
    assert abs(np.mean(ests) - truth) < 3.5 * se


def test_audit_size_for_margin():
    N_h, p_h = np.array([1200, 300, 150, 100]), np.array([0.01, 0.15, 0.5, 0.9])
    sizes = [E.audit_size_for_margin(N_h, p_h, m) for m in (0.05, 0.03, 0.02)]
    assert sizes[0] < sizes[1] < sizes[2]
    assert E.audit_size_for_margin(N_h, p_h, 0.03) <= E.audit_size_for_margin(N_h, p_h, 0.03, neyman=False)
