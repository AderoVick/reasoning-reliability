# Right answer, wrong reasoning

[![tests](https://github.com/AderoVick/reasoning-reliability/actions/workflows/tests.yml/badge.svg)](https://github.com/AderoVick/reasoning-reliability/actions/workflows/tests.yml)

**How often do correct answers rest on invalid reasoning, and how do you measure it without labelling everything?**

Working paper, open-source toolkit (`stepaudit`) and live demo by [Victor Odhiambo Adero](https://aderovick.github.io/portfolio/).

* Working paper DOI: [10.5281/zenodo.25578292](https://doi.org/10.5281/zenodo.25578292)
* Website and demo: <https://aderovick.github.io/reasoning-reliability/>
* Paper: [HTML](https://aderovick.github.io/reasoning-reliability/paper.html) · [PDF](https://aderovick.github.io/reasoning-reliability/paper.pdf) · [source](paper/paper.md)
* Brief for evaluation teams: <https://aderovick.github.io/reasoning-reliability/brief.html>

## Key results

From a Monte Carlo study with 1,000 replicates per setting: three simulated reasoners, two verifier regimes, ten estimators, and evaluation sets of 2,000 problems. Every number comes from `results/`.

* **Accuracy hides invalid reasoning.** Reasoners with 92.7%, 87.8% and 83.3% accuracy had 6.4%, 16.3% and 25.6% of their correct answers resting on invalid reasoning. The share grew three- to fourfold from three-step to eight-step problems.
* **Verifier scores at face value mislead, in model-dependent directions.** A judge-style verifier scored the careful reasoner at 11.6% (true 6.3%) and the sloppy one at 24.5% (true 25.6%), halving the true difference.
* **Label-free latent class models break quietly.** Unbiased under independent verifiers, a three-verifier latent class model understated the invalid share by 8–10% of its value when the verifiers shared blind spots. Its 95% intervals then covered the truth in 41.6% of replicates for the sloppy reasoner, and the saturated model cannot reveal this.
* **A two-phase audit fixes it.** Stratify correct answers by the number of verifier flags and have an expert check a Neyman-allocated sample. It was unbiased everywhere (absolute bias ≤ 0.13 pp across all audit sizes), and 100 checked answers beat a random audit of 400 in every setting.

| Realistic verifiers, audit of 150 | Careful | Recall-prone | Sloppy |
|---|---:|---:|---:|
| Latent class model: bias / coverage | −0.52 pp / 94.0% | −1.35 pp / 80.9% | −2.66 pp / 41.6% |
| Simple random audit: CI width | 7.9 pp | 11.8 pp | 13.8 pp |
| Two-phase, model-guided: CI width | 3.8 pp | 4.8 pp | 5.8 pp |

![Figure 3](figures/fig3_estimators.png)

## What is in the package

| Module | What it does |
|---|---|
| `stepaudit.problems` | Procedurally generated multi-step arithmetic problems in three answer formats (exact value, last digit, multiple choice), with every intermediate value known. |
| `stepaudit.checker` | An exact step checker for written solutions: a recursive-descent parser over the rationals (no `eval`) that tests each line's arithmetic and grounding, and the answer's consistency with the last line. Works on real model output written one step per line. |
| `stepaudit.reasoners` | Simulated reasoners with known error processes: slips, copy errors, wrong operands, silent fixes, and answers from recall with rationalized chains. Every trace carries its true error set. |
| `stepaudit.verifiers` | Three imperfect verifiers (extracted-step checker, model-style judge, re-solver) in an independent regime and a realistic regime with shared blind spots. |
| `stepaudit.estimators` | Wilson, plug-in, Rogan–Gladen, Dawid–Skene latent class models (batched EM, bootstrap, semi-supervised), and two-phase stratified audits with proportional or Neyman allocation, plus audit sizing. |

```python
import numpy as np
from stepaudit import generate, check_trace

rng = np.random.default_rng(1)
problem = generate(rng, length=4, family="choice")
print(problem.text())
result = check_trace(problem, "your model's working, one step per line\nAnswer: B")
print(result.verdict, result.first_error)
```

## Reproduce

```bash
git clone https://github.com/AderoVick/reasoning-reliability
cd reasoning-reliability
pip install -e ".[test]"
pytest                                    # unit tests
python experiments/smoke_test.py          # fast end-to-end check
python experiments/run_study.py --reps 1000 --budget-reps 500 --describe 300000 --workers 8
pip install -e ".[site]"
python experiments/build_site.py          # rebuilds docs/ (site and PDF) from results/
```

The full study writes `results/` (replicate-level estimates, summaries, `summary_tables.md`, `key_numbers.json`) and `figures/`. The site and every number in it are generated from those files.

## Repository layout

```
src/stepaudit/        the package
tests/                unit tests (pytest)
experiments/          run_study.py, make_figures.py, build_site.py, build_pdf.py, smoke_test.py
results/  figures/    outputs of the study
paper/paper.md        the paper
site/                 page templates and the in-browser demo (assets/demo.js)
docs/                 the built site, served by GitHub Pages
```

## Scope and limits

The problems, reasoners and verifiers are simulated so that the truth is known exactly. The study shows how estimators behave when verifier errors are independent and when they are not. It does not measure how often any particular AI model reasons invalidly; that has to be measured on the model's own outputs, which is what the audit design is for.

## Cite

```bibtex
@techreport{odhiambo2026reasoning,
  author      = {Adero, Victor Odhiambo},
  title       = {Right answer, wrong reasoning: estimating how often correct
                 answers rest on invalid reasoning, with imperfect verifiers
                 and a small expert audit},
  institution = {AderoVick working papers},
  year        = {2026},
  doi         = {10.5281/zenodo.25578292},
  url         = {https://aderovick.github.io/reasoning-reliability/}
}
```

Code: MIT licence. Text and figures: CC BY 4.0.
