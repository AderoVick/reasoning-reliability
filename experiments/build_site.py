"""Build the GitHub Pages site in docs/ from the study's outputs.

    python experiments/build_site.py            # site and docs/paper.pdf
    python experiments/build_site.py --no-pdf   # site only

Reads results/ (written by run_study.py), figures/, paper/paper.md and the
templates in site/, and writes docs/.  Every number on the site comes from
results/, so the site cannot drift from the study.  Requires the optional
``markdown`` package (``pip install -e ".[site]"``).  The PDF is printed by
experiments/build_pdf.py with Edge or Chrome.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
SITE = ROOT / "site"
BASE_URL = "https://aderovick.github.io/reasoning-reliability/"
REPO_URL = "https://github.com/AderoVick/reasoning-reliability"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_study import LABELS, METHODS, PROFILE_NAMES  # noqa: E402

TABLE_METHODS = ("plugin_checker", "plugin_judge", "plugin_majority", "rogan_gladen_judge", "latent_class",
                 "audit_srs", "latent_class_audit", "two_phase_prop", "two_phase_neyman")


def pct(x: float, digits: int = 1, signed: bool = False) -> str:
    text = f"{100 * x:+.{digits}f}%" if signed else f"{100 * x:.{digits}f}%"
    return text.replace("-", "\u2212")  # typographic minus sign


def pp(x: float, digits: int = 1, signed: bool = False) -> str:
    text = f"{100 * x:+.{digits}f}" if signed else f"{100 * x:.{digits}f}"
    return text.replace("-", "\u2212") + " pp"


def planner_defaults(n_problems: int = 20_000, items: int = 2000) -> dict:
    """Flag-group sizes and invalid shares for the demo's audit planner.

    The recall reasoner, realistic verifiers, scaled to the correct answers
    of a ``items``-problem evaluation.  Fixed seed, so the defaults are
    reproducible.
    """
    from stepaudit import verifiers as V
    from stepaudit.problems import sample_problems
    from stepaudit.reasoners import PROFILES, simulate_many

    rng = np.random.default_rng(20261223)
    probs = sample_problems(rng, n_problems)
    traces = simulate_many(probs, PROFILES["recall"], rng)
    idx = [i for i, t in enumerate(traces) if t.answer_correct]
    z = np.array([not traces[i].valid for i in idx])
    flags = V.flags("realistic", [probs[i] for i in idx], [traces[i] for i in idx], rng)
    st = flags.sum(1)
    n_h = np.bincount(st, minlength=4)
    p_h = [float(z[st == h].mean()) if n_h[h] else 0.5 for h in range(4)]
    counts = np.round(n_h * items / n_problems).astype(int)
    return {"planner": {"counts": [int(c) for c in counts], "p": [round(p, 2) for p in p_h],
                        "source": f"recall reasoner, realistic verifiers, {n_problems} problems, seed 20261223"}}


def results_table(summary: pd.DataFrame, regime: str) -> str:
    head = "".join(f'<th class="num" colspan="3">{p.capitalize()} reasoner</th>' for p in PROFILE_NAMES)
    sub = "".join('<th class="num">Bias</th><th class="num">Coverage</th><th class="num">Width</th>' for _ in PROFILE_NAMES)
    rows = []
    for m in TABLE_METHODS:
        cells = []
        for p in PROFILE_NAMES:
            r = summary[(summary.regime == regime) & (summary.profile == p) & (summary.method == m)].iloc[0]
            bias = f"{100 * r.bias:+.2f}".replace("-", "\u2212")
            cells.append(f'<td class="num">{bias}</td><td class="num">{pct(r.coverage, 1)}</td>'
                         f'<td class="num">{100 * r.width:.1f}</td>')
        rows.append(f'<tr><th scope="row">{html.escape(LABELS[m])}</th>{"".join(cells)}</tr>')
    return ('<div class="table-scroll"><table><thead><tr><th></th>' + head + "</tr><tr><th>Estimator</th>" + sub
            + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            '<p class="sans" style="color:var(--ink-2);font-size:.84rem">Bias and width in percentage points of the '
            "invalid share; coverage of nominal 95% intervals. Audits check 150 correct answers.</p>")


def protect_math(text: str):
    """Swap $...$ and $$...$$ for placeholders so markdown leaves them alone."""
    store = []

    def keep(m):
        store.append(m.group(0))
        return f"@@MATH{len(store) - 1}@@"

    text = re.sub(r"\$\$.+?\$\$", keep, text, flags=re.S)
    text = re.sub(r"(?<![\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$", keep, text)
    return text, store


def restore_math(text: str, store) -> str:
    def put(m):
        s = store[int(m.group(1))]
        if s.startswith("$$"):
            return "\\[" + html.escape(s[2:-2], quote=False) + "\\]"
        return "\\(" + html.escape(s[1:-1], quote=False) + "\\)"

    return re.sub(r"@@MATH(\d+)@@", put, text)


def render_paper() -> tuple[str, str]:
    import markdown

    src = (ROOT / "paper" / "paper.md").read_text(encoding="utf-8")
    src = re.sub(r"\A---\n.*?\n---\n", "", src, flags=re.S)  # front matter
    src = src.replace("](../figures/", "](figures/")
    body, store = protect_math(src)
    out = markdown.markdown(body, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    out = restore_math(out, store)
    abstract = re.search(r"<h2[^>]*>Abstract</h2>\s*<p>(.*?)</p>", out, flags=re.S)
    desc = re.sub(r"<[^>]+>|\\\(|\\\)", "", abstract.group(1)) if abstract else ""
    return out, desc


def fill(template: str, values: dict) -> str:
    def sub(m):
        key = m.group(1)
        if key not in values:
            raise KeyError(f"template placeholder {{{{{key}}}}} has no value")
        return str(values[key])

    return re.sub(r"\{\{(\w+)\}\}", sub, template)


def site_values() -> dict:
    """Every number the site quotes, from results/."""
    summary = pd.read_csv(RESULTS / "summary.csv")
    bsum = pd.read_csv(RESULTS / "budget.csv")
    key = json.loads((RESULTS / "key_numbers.json").read_text(encoding="utf-8"))
    reasoners = key["reasoners"]

    def s(regime, profile, method, col):
        return float(summary[(summary.regime == regime) & (summary.profile == profile) & (summary.method == method)][col].iloc[0])

    def b(profile, budget, method, col):
        return float(bsum[(bsum.profile == profile) & (bsum.budget == budget) & (bsum.method == method)][col].iloc[0])

    v = {"reps": key["reps"], "budget_reps": key["budget_reps"], "items": f"{key['items']:,}",
         "audit": key["audit"], "calibration": key["calibration"], "describe": f"{key['describe']:,}",
         "base_url": BASE_URL, "repo_url": REPO_URL,
         "table_realistic": results_table(summary, "realistic"),
         "table_independent": results_table(summary, "independent")}
    for p in PROFILE_NAMES:
        r = reasoners[p]
        v[f"acc_{p}"] = pct(r["accuracy"])
        v[f"valid_{p}"] = pct(r["process_valid"])
        v[f"cv_{p}"] = pct(r["correct_and_valid"])
        v[f"theta_{p}"] = pct(r["theta"])
        for mech in ("compensation", "chance", "rationalization"):
            v[f"mech_{mech}_{p}"] = pct(r[f"mech_{mech}"])
        for fam in ("exact", "last_digit", "choice"):
            v[f"theta_{fam}_{p}"] = pct(r[f"theta_{fam}"])
        for m in ("neyman", "prop", "srs"):
            for margin in (2, 3):
                v[f"audit_{m}_{margin}pp_{p}"] = f"{int(r[f'audit_{m}_{margin}pp']):,}"
        for regime in ("independent", "realistic"):
            for m in METHODS:
                tag = f"{m}_{regime[:4]}_{p}"
                v[f"bias_{tag}"] = pp(s(regime, p, m, "bias"), 1, True)
                v[f"cov_{tag}"] = pct(s(regime, p, m, "coverage"), 1)
                v[f"width_{tag}"] = pp(s(regime, p, m, "width"), 1)
        for n in (50, 100, 150, 200, 300, 400):
            for m in ("audit_srs", "two_phase_prop", "two_phase_neyman"):
                v[f"bw_{m}_{n}_{p}"] = pp(b(p, n, m, "width"), 1)
                v[f"bcov_{m}_{n}_{p}"] = pct(b(p, n, m, "coverage"), 1)
    ver = pd.DataFrame(key["verifiers"])
    for _, r in ver.iterrows():
        v[f"se_{r.verifier}_{r.profile}"] = pct(r.sensitivity, 0)
        v[f"fa_{r.verifier}_{r.profile}"] = pct(r.false_alarm, 1)
    for p in PROFILE_NAMES:
        for pair in ("checker_judge", "checker_resolver", "judge_resolver"):
            v[f"corr_{pair}_{p}"] = f"{reasoners[p][f'corr_{pair}']:.2f}"
    for p in PROFILE_NAMES:
        v[f"judge_est_{p}"] = pct(s("realistic", p, "plugin_judge", "mean_est"))
        v[f"truth_{p}"] = pct(s("realistic", p, "plugin_judge", "truth"))
        v[f"lc_rel_{p}"] = pct(-s("realistic", p, "latent_class", "rel_bias"), 1)
        v[f"rmse_srs_{p}"] = pp(s("realistic", p, "audit_srs", "rmse"), 2)
        v[f"rmse_ney_{p}"] = pp(s("realistic", p, "two_phase_neyman", "rmse"), 2)
        for n in (50, 100, 150, 200, 300, 400):
            for m in ("audit_srs", "two_phase_prop", "two_phase_neyman"):
                v[f"brmse_{m}_{n}_{p}"] = pp(b(p, n, m, "rmse"), 2)
        v[f"width_ratio_{p}"] = f"{s('realistic', p, 'audit_srs', 'width') / s('realistic', p, 'two_phase_neyman', 'width'):.1f}"
    ratios = [s("realistic", p, "audit_srs", "width") / s("realistic", p, "two_phase_neyman", "width") for p in PROFILE_NAMES]
    v["width_ratio_min"], v["width_ratio_max"] = f"{min(ratios):.1f}", f"{max(ratios):.1f}"
    rel = [-s("realistic", p, "latent_class", "rel_bias") for p in PROFILE_NAMES]
    v["lc_rel_min"], v["lc_rel_max"] = pct(min(rel)), pct(max(rel))
    v["gap_max"] = f"{100 * max(reasoners[p]['accuracy'] - reasoners[p]['correct_and_valid'] for p in PROFILE_NAMES):.1f}"
    judge = {p: s("realistic", p, "plugin_judge", "mean_est") for p in PROFILE_NAMES}
    truth = {p: s("realistic", p, "plugin_judge", "truth") for p in PROFILE_NAMES}
    v["judge_ratio"] = f"{judge['sloppy'] / judge['careful']:.1f}"
    v["true_ratio"] = f"{truth['sloppy'] / truth['careful']:.1f}"
    # 100 model-guided audits against 400 random ones, for every reasoner
    beats = all(b(p, 100, "two_phase_neyman", "rmse") < b(p, 400, "audit_srs", "rmse") for p in PROFILE_NAMES)
    if not beats:
        raise SystemExit("the site says 100 two-phase audits beat 400 random ones; the results no longer show it")
    # Headline tiles
    v["tile_theta"] = v["theta_recall"]
    v["tile_theta_text"] = (f"of correct answers from the simulated recall-prone reasoner rest on invalid reasoning, "
                            f"though it answers {v['acc_recall']} of problems correctly")
    v["tile_bias"] = f"{pct(s('realistic', 'sloppy', 'latent_class', 'coverage'), 0)} vs {pct(s('realistic', 'sloppy', 'two_phase_neyman', 'coverage'), 0)}"
    v["tile_bias_text"] = ("coverage of nominal 95% intervals when the verifiers share blind spots (sloppy reasoner): "
                           "a latent class model of three verifiers vs a two-phase audit of 150 answers")
    v["tile_width"] = f"{v['width_audit_srs_real_recall'].replace(' pp', '')} → {v['width_two_phase_neyman_real_recall']}"
    v["tile_width_text"] = ("width of the 95% interval from an expert audit of 150 answers (recall-prone reasoner): "
                            "picked at random vs picked by verifier flags")
    return v


def main() -> None:
    values = site_values()
    # Narrative fragments (site/fragments/*.html) may quote the numbers above.
    for frag in sorted((SITE / "fragments").glob("*.html")):
        values[frag.stem + "_html"] = fill(frag.read_text(encoding="utf-8"), values)

    if DOCS.exists():
        shutil.rmtree(DOCS)
    (DOCS / "assets").mkdir(parents=True)
    shutil.copytree(ROOT / "figures", DOCS / "figures")
    for f in (SITE / "assets").iterdir():
        shutil.copy(f, DOCS / "assets" / f.name)
    (DOCS / "assets" / "model.json").write_text(json.dumps(planner_defaults(), indent=1), encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")

    for name in ("index", "brief"):
        page = fill((SITE / f"{name}.template.html").read_text(encoding="utf-8"), values)
        (DOCS / f"{name}.html").write_text(page, encoding="utf-8", newline="\n")

    paper_html, desc = render_paper()
    left = re.findall(r"\{\{\w+\}\}", paper_html)
    if left:
        raise SystemExit(f"paper/paper.md still has unfilled placeholders: {sorted(set(left))}")
    values_paper = dict(values, paper_body=paper_html, paper_description=html.escape(desc[:300], quote=True))
    paper = fill((SITE / "paper.template.html").read_text(encoding="utf-8"), values_paper)
    (DOCS / "paper.html").write_text(paper, encoding="utf-8", newline="\n")
    print("site written to", DOCS)

    if "--no-pdf" not in sys.argv:
        from build_pdf import print_pdf  # same folder; needs Edge or Chrome

        try:
            print("PDF written to", print_pdf(DOCS / "paper.html", DOCS / "paper.pdf"))
        except Exception as err:  # the HTML site is still complete without it
            print(f"warning: PDF not built ({err}); docs/paper.pdf is missing", file=sys.stderr)


if __name__ == "__main__":
    main()
