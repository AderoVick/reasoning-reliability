"""Monte Carlo study: estimating how many correct answers rest on invalid reasoning.

    python experiments/run_study.py --reps 1000 --workers 10

For each of three simulated reasoners and two verifier regimes, each
replicate draws an evaluation set of problems, has the reasoner solve them,
runs three imperfect verifiers on the correct answers and applies ten
estimators of the invalid share among correct answers.  The target is the
realised share in that evaluation set, which the simulation knows exactly.

Outputs go to results/ and figures/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stepaudit import estimators as E  # noqa: E402
from stepaudit import verifiers as V  # noqa: E402
from stepaudit.problems import sample_problems  # noqa: E402
from stepaudit.reasoners import MECHANISMS, PROFILES, simulate_many  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
BASE_SEED = 20261223
REGIMES = ("independent", "realistic")
PROFILE_NAMES = ("careful", "recall", "sloppy")
CALIBRATION_PROFILE = "sloppy"
METHODS = ("outcome_only", "plugin_checker", "plugin_judge", "plugin_majority", "rogan_gladen_judge",
           "latent_class", "audit_srs", "latent_class_audit", "two_phase_prop", "two_phase_neyman")
LABELS = {
    "outcome_only": "Accuracy only (assume all valid)",
    "plugin_checker": "Checker flags as truth",
    "plugin_judge": "Judge flags as truth",
    "plugin_majority": "Majority of 3 verifiers",
    "rogan_gladen_judge": "Judge, misclassification-corrected",
    "latent_class": "Latent class model (no audit)",
    "audit_srs": "Expert audit, simple random",
    "latent_class_audit": "Latent class + audit labels",
    "two_phase_prop": "Two-phase audit, proportional",
    "two_phase_neyman": "Two-phase audit, model-guided",
}
BUDGETS = (50, 100, 150, 200, 300, 400)


def solve(profile: str, n: int, rng):
    probs = sample_problems(rng, n)
    traces = simulate_many(probs, PROFILES[profile], rng)
    correct = np.flatnonzero([t.answer_correct for t in traces])
    return probs, traces, correct


def verifier_flags(regime, probs, traces, idx, rng):
    return V.flags(regime, [probs[i] for i in idx], [traces[i] for i in idx], rng)


def one_replicate(args):
    s, regime, profile, rep, n_items, audit, n_cal = args
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, s, rep]))
    probs, traces, correct = solve(profile, n_items, rng)
    z = np.array([not traces[i].valid for i in correct])
    theta = float(z.mean())
    flags = verifier_flags(regime, probs, traces, correct, rng)

    cprobs, ctraces, ccorrect = solve(CALIBRATION_PROFILE, n_cal, rng)
    cz = np.array([not ctraces[i].valid for i in ccorrect])
    cflags = verifier_flags(regime, cprobs, ctraces, ccorrect, rng)
    n_pos, n_neg = int(cz.sum()), int((~cz).sum())
    se_j = cflags[cz, 1].mean() if n_pos else 0.5
    sp_j = 1 - cflags[~cz, 1].mean() if n_neg else 0.5

    est = {
        "outcome_only": E.outcome_only(),
        "plugin_checker": E.plugin(flags[:, 0]),
        "plugin_judge": E.plugin(flags[:, 1]),
        "plugin_majority": E.plugin((flags.sum(1) >= 2).astype(int)),
        "rogan_gladen_judge": E.rogan_gladen(flags[:, 1], se_j, sp_j, n_pos, n_neg),
    }
    est["latent_class"], fit = E.latent_class(flags, rng)
    srs = rng.choice(z.size, size=min(audit, z.size), replace=False)
    est["audit_srs"] = E.audit_srs(z[srs])
    est["latent_class_audit"], _ = E.latent_class(flags, rng, srs, z[srs])
    est["two_phase_prop"], _ = E.two_phase(flags, z, audit, rng)
    est["two_phase_neyman"], _ = E.two_phase(flags, z, audit, rng, fit.posterior)
    rows = [dict(regime=regime, profile=profile, rep=rep, method=m, est=e.est, lo=e.lo, hi=e.hi,
                 truth=theta, n_correct=int(z.size)) for m, e in est.items()]
    return rows


def one_budget_replicate(args):
    s, profile, rep, n_items = args
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 100 + s, rep]))
    probs, traces, correct = solve(profile, n_items, rng)
    z = np.array([not traces[i].valid for i in correct])
    flags = verifier_flags("realistic", probs, traces, correct, rng)
    fit = E.dawid_skene(np.bincount(E.patterns(flags), minlength=8))
    rows = []
    for n in BUDGETS:
        srs = rng.choice(z.size, size=n, replace=False)
        for method, e in (("audit_srs", E.audit_srs(z[srs])),
                          ("two_phase_prop", E.two_phase(flags, z, n, rng)[0]),
                          ("two_phase_neyman", E.two_phase(flags, z, n, rng, fit.posterior)[0])):
            rows.append(dict(profile=profile, rep=rep, budget=n, method=method, est=e.est, lo=e.lo,
                             hi=e.hi, truth=float(z.mean())))
    return rows


def describe_profile(args):
    """Large-sample description of one reasoner: accuracy, validity, mechanisms, verifier accuracy."""
    s, profile, n = args
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 200 + s]))
    probs, traces, correct = solve(profile, n, rng)
    lengths = np.array([p.length for p in probs])
    fams = np.array([p.family for p in probs])
    acc = np.array([t.answer_correct for t in traces])
    valid = np.array([t.valid for t in traces])
    row = dict(profile=profile, n=n, accuracy=acc.mean(), process_valid=valid.mean(),
               correct_and_valid=(acc & valid).mean(), theta=1 - valid[acc].mean())
    for m in MECHANISMS:
        row[f"mech_{m}"] = np.mean([traces[i].mechanism == m for i in correct])
    for f in ("exact", "last_digit", "choice"):
        sel = acc & (fams == f)
        row[f"theta_{f}"] = 1 - valid[sel].mean()
    by_len = []
    for L in range(3, 9):
        sel = lengths == L
        by_len.append(dict(profile=profile, length=L, accuracy=acc[sel].mean(),
                           correct_and_valid=(acc & valid)[sel].mean(),
                           theta=1 - valid[sel & acc].mean()))
    z = ~valid[correct]
    flags = verifier_flags("realistic", probs, traces, correct, rng)
    corr = np.corrcoef(flags[z].T)
    ver = []
    for k, name in enumerate(V.NAMES):
        ver.append(dict(profile=profile, verifier=name, sensitivity=flags[z, k].mean(),
                        false_alarm=flags[~z, k].mean()))
    row.update(corr_checker_judge=corr[0, 1], corr_checker_resolver=corr[0, 2], corr_judge_resolver=corr[1, 2])
    # audit sizes for a 2,000-problem evaluation: strata by number of flags, true invalid share per stratum
    st = flags.sum(1)
    N_h = np.bincount(st, minlength=4).astype(float)
    p_h = np.array([z[st == h].mean() if N_h[h] else 0.5 for h in range(4)])
    scale = 2000 * acc.mean() / N_h.sum()
    N_eval = np.maximum(np.round(N_h * scale), 1).astype(int)
    for margin in (0.02, 0.03):
        row[f"audit_neyman_{int(margin * 100)}pp"] = E.audit_size_for_margin(N_eval, p_h, margin)
        row[f"audit_prop_{int(margin * 100)}pp"] = E.audit_size_for_margin(N_eval, p_h, margin, neyman=False)
        th = float((N_h * p_h).sum() / N_h.sum())
        row[f"audit_srs_{int(margin * 100)}pp"] = E.audit_size_for_margin(np.array([N_eval.sum()]), np.array([th]), margin)
    return row, by_len, ver


def summarise(df: pd.DataFrame, keys) -> pd.DataFrame:
    df = df.assign(err=df.est - df.truth, cover=(df.lo - 1e-12 <= df.truth) & (df.truth <= df.hi + 1e-12),
                   width=df.hi - df.lo)
    g = df.groupby(list(keys), sort=False)
    out = g.agg(reps=("est", "size"), truth=("truth", "mean"), mean_est=("est", "mean"), bias=("err", "mean"),
                sd_err=("err", "std"), rmse=("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                coverage=("cover", "mean"), width=("width", "mean")).reset_index()
    out["mcse_bias"] = out.sd_err / np.sqrt(out.reps)
    out["mcse_coverage"] = np.sqrt(out.coverage * (1 - out.coverage) / out.reps)
    out["rel_bias"] = out.bias / out.truth
    return out


def run(pool, fn, tasks, label):
    t0, out = time.time(), []
    for i, res in enumerate(pool.imap_unordered(fn, tasks, chunksize=4), 1):
        out.append(res)
        if i % max(1, len(tasks) // 10) == 0:
            print(f"  {label}: {i}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--budget-reps", type=int, default=500)
    ap.add_argument("--items", type=int, default=2000)
    ap.add_argument("--audit", type=int, default=150)
    ap.add_argument("--calibration", type=int, default=600)
    ap.add_argument("--describe", type=int, default=300_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    t0 = time.time()

    scen = [(r, p) for r in REGIMES for p in PROFILE_NAMES]
    tasks = [(s, r, p, rep, args.items, args.audit, args.calibration)
             for s, (r, p) in enumerate(scen) for rep in range(args.reps)]
    btasks = [(s, p, rep, args.items) for s, p in enumerate(PROFILE_NAMES) for rep in range(args.budget_reps)]
    dtasks = [(s, p, args.describe) for s, p in enumerate(PROFILE_NAMES)]
    with Pool(args.workers) as pool:
        print("describing reasoners", flush=True)
        described = pool.map(describe_profile, dtasks)
        print("main study", flush=True)
        reps = [row for rows in run(pool, one_replicate, tasks, "main") for row in rows]
        print("audit budgets", flush=True)
        brows = [row for rows in run(pool, one_budget_replicate, btasks, "budget") for row in rows]

    truth = pd.DataFrame([d[0] for d in described])
    by_len = pd.DataFrame([r for d in described for r in d[1]])
    ver = pd.DataFrame([r for d in described for r in d[2]])
    df = pd.DataFrame(reps).sort_values(["regime", "profile", "rep", "method"])
    bdf = pd.DataFrame(brows)
    summary = summarise(df, ["regime", "profile", "method"])
    bsum = summarise(bdf, ["profile", "budget", "method"])

    df.to_csv(RESULTS / "replicates.csv.gz", index=False, float_format="%.6g")
    summary.to_csv(RESULTS / "summary.csv", index=False, float_format="%.6g")
    bsum.to_csv(RESULTS / "budget.csv", index=False, float_format="%.6g")
    truth.to_csv(RESULTS / "reasoners.csv", index=False, float_format="%.6g")
    by_len.to_csv(RESULTS / "by_length.csv", index=False, float_format="%.6g")
    ver.to_csv(RESULTS / "verifiers.csv", index=False, float_format="%.6g")
    write_tables(summary, truth, ver, bsum)
    key = key_numbers(summary, truth, ver, bsum, args, time.time() - t0)
    (RESULTS / "key_numbers.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    if not args.no_figures:
        import make_figures
        make_figures.main()
    print(f"done in {(time.time() - t0) / 60:.1f} min")


def write_tables(summary, truth, ver, bsum):
    lines = ["# Summary tables", ""]
    lines += ["## Reasoners (large-sample description)", "",
              "| Reasoner | Accuracy | Correct with valid reasoning | Invalid share among correct | Compensation | Chance | Rationalization |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in truth.iterrows():
        lines.append(f"| {r.profile} | {r.accuracy:.1%} | {r.correct_and_valid:.1%} | {r.theta:.1%} | "
                     f"{r.mech_compensation:.1%} | {r.mech_chance:.1%} | {r.mech_rationalization:.1%} |")
    lines += ["", "## Verifiers on correct answers (realistic regime)", "",
              "| Reasoner | Verifier | Sensitivity | False-alarm rate |", "|---|---|---:|---:|"]
    for _, r in ver.iterrows():
        lines.append(f"| {r.profile} | {r.verifier} | {r.sensitivity:.1%} | {r.false_alarm:.1%} |")
    for regime in REGIMES:
        lines += ["", f"## Estimators, {regime} verifiers", "",
                  "| Method | " + " | ".join(f"{p}: bias (pp) | {p}: coverage | {p}: CI width (pp)" for p in PROFILE_NAMES) + " |",
                  "|---|" + "---:|" * (3 * len(PROFILE_NAMES))]
        for m in METHODS:
            cells = []
            for p in PROFILE_NAMES:
                r = summary[(summary.regime == regime) & (summary.profile == p) & (summary.method == m)].iloc[0]
                cells += [f"{100 * r.bias:+.2f}", f"{r.coverage:.1%}", f"{100 * r.width:.2f}"]
            lines.append(f"| {LABELS[m]} | " + " | ".join(cells) + " |")
    lines += ["", "## Audit budget (realistic regime): mean 95% CI width, percentage points", "",
              "| Reasoner | Method | " + " | ".join(str(b) for b in BUDGETS) + " |", "|---|---|" + "---:|" * len(BUDGETS)]
    for p in PROFILE_NAMES:
        for m in ("audit_srs", "two_phase_prop", "two_phase_neyman"):
            cells = [f"{100 * bsum[(bsum.profile == p) & (bsum.method == m) & (bsum.budget == b)].width.iloc[0]:.2f}" for b in BUDGETS]
            lines.append(f"| {p} | {LABELS[m]} | " + " | ".join(cells) + " |")
    (RESULTS / "summary_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def key_numbers(summary, truth, ver, bsum, args, seconds):
    def s(regime, profile, method, col):
        return float(summary[(summary.regime == regime) & (summary.profile == profile) & (summary.method == method)][col].iloc[0])

    def b(profile, budget, method, col):
        return float(bsum[(bsum.profile == profile) & (bsum.budget == budget) & (bsum.method == method)][col].iloc[0])

    out = {"reps": args.reps, "budget_reps": args.budget_reps, "items": args.items, "audit": args.audit,
           "calibration": args.calibration, "describe": args.describe, "minutes": round(seconds / 60, 1),
           "reasoners": truth.set_index("profile").to_dict(orient="index"),
           "verifiers": ver.to_dict(orient="records"), "estimators": {}, "budget": {}}
    for r in REGIMES:
        for p in PROFILE_NAMES:
            for m in METHODS:
                out["estimators"][f"{r}/{p}/{m}"] = {c: s(r, p, m, c) for c in
                                                     ("truth", "bias", "rel_bias", "rmse", "coverage", "width", "mcse_bias", "mcse_coverage")}
    for p in PROFILE_NAMES:
        for n in BUDGETS:
            for m in ("audit_srs", "two_phase_prop", "two_phase_neyman"):
                out["budget"][f"{p}/{n}/{m}"] = {c: b(p, n, m, c) for c in ("bias", "rmse", "coverage", "width")}
    return out


if __name__ == "__main__":
    main()
