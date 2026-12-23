---
title: "Right answer, wrong reasoning"
author: Victor Odhiambo Adero
date: 23 December 2026
---

# Right answer, wrong reasoning: estimating how often correct answers rest on invalid reasoning, with imperfect verifiers and a small expert audit

**Victor Odhiambo Adero**, independent statistician, Nanyuki, Kenya · Working paper, 23 December 2026 · [DOI 10.5281/zenodo.25578292](https://doi.org/10.5281/zenodo.25578292) · [Code and data](https://github.com/AderoVick/reasoning-reliability)

## Abstract

Benchmarks score final answers, but a correct answer can rest on invalid reasoning: errors that cancel out, a wrong chain that lands on the right option, or a recalled answer with a chain bent to fit. I treat the share of correct answers that rest on invalid reasoning, $\theta$, as a quantity to be estimated. Imperfect verifiers act as noisy diagnostic tests, and an expert who can check only a few answers is the reference standard. The study uses procedurally generated problems, simulated reasoners whose every error is known, an exact step checker and three simulated verifiers. A Monte Carlo study with 1,000 replicates per setting compares ten estimators. For three reasoners with accuracy between 83% and 93%, $\theta$ ranged from 6.4% to 25.6% and grew three- to fourfold from three-step to eight-step problems. Verifier flag rates taken at face value were biased in directions that depended on the reasoner. A judge-style verifier put the careful reasoner at 11.6% (true 6.3%) and the sloppy one at 24.5% (true 25.6%), halving the true difference between them. A latent class model of three verifiers was unbiased when their errors were independent. With modest shared blind spots (correlations of 0.07–0.13 among invalid answers), it underestimated $\theta$ by 8–10% of its value, and its 95% intervals covered the truth in only 42% of replicates for the sloppy reasoner. With three verifiers the model is saturated, so the data cannot reveal the problem. A two-phase audit avoids it. The design stratifies correct answers by the number of verifier flags and allocates the expert's checks across strata. It was unbiased in every setting, and with 100 audited answers it was more accurate than a simple random audit of 400. I recommend reporting $\theta$ beside accuracy, estimated by a two-phase audit, and using verifiers to guide the audit rather than to replace it.

**Keywords:** AI evaluation; chain of thought; process supervision; latent class models; misclassification; two-phase sampling; Neyman allocation.

## 1. Introduction

Benchmarks for mathematical reasoning score the final answer. Models are now asked to show their working (Wei et al., 2022), and that working is used to train and to grade them (Cobbe et al., 2021; Uesato et al., 2022; Lightman et al., 2023). A correct final answer does not establish that the working is valid. A chain can slip and later be silently corrected; it can end at a wrong value that still selects the right multiple-choice option; or the answer can come from somewhere else and the written chain be bent to meet it. Work on the faithfulness of chains of thought finds that the stated reasoning need not be what produced the answer (Turpin et al., 2023; Lanham et al., 2023).

For anyone who relies on a model's working, the relevant quantity is the share of correct answers whose written reasoning is invalid. Call it $\theta$. An accuracy score treats $\theta$ as zero. A score from an automated verifier, such as a step checker, a model-based judge (Zheng et al., 2023) or a process reward model, treats the verifier's flags as the truth. Neither is an estimate of $\theta$ with a known error.

This paper treats the measurement of $\theta$ as a problem in survey statistics and diagnostic-test evaluation. Each correct answer has a true but unobserved class, valid or invalid. Several imperfect verifiers give noisy readings of that class. An expert can establish the true class, but only for a small number of answers. Three families of estimators follow:

1. **Verifier scores at face value**: the share flagged by one verifier, or by a majority.
2. **Corrections without labels**: the misclassification correction of Rogan and Gladen (1978), using a verifier's error rates measured elsewhere, and the latent class model of Dawid and Skene (1979), which estimates the verifiers' error rates and $\theta$ together from the pattern of their agreement.
3. **Audits**: an expert checks a random sample of correct answers, either a simple random sample or a two-phase design (Neyman, 1938) that stratifies the answers by how many verifiers flagged them and samples the strata unequally.

The latent class model is attractive because it needs no labels. Its weakness is known from diagnostic medicine: it assumes the verifiers err independently given the true class, and positively dependent errors bias it (Vacek, 1985; Torrance-Rynard and Walter, 1997). Verifiers of written reasoning are likely to share blind spots: an error that leaves every line internally consistent is hard for all of them. The two-phase audit makes no assumption about the verifiers. Its estimator is design-unbiased whatever they do; the verifiers only decide where the audit looks.

To compare the estimators against a known truth, I built procedurally generated multi-step problems, simulated reasoners whose every error is recorded, an exact step checker, and simulated verifiers in two regimes: one in which their errors are independent given the true class, and a realistic one in which they share blind spots. All code is open, and every number below is produced by `experiments/run_study.py`.

## 2. Problems, reasoners and the exact checker

### 2.1 Problems with exact step-level truth

A problem is a chain of $L$ operations on integers. It starts from a number between 6 and 59; step $k$ applies $+$, $-$, $\times$ or $\div$ (with probabilities 0.30, 0.25, 0.25 and 0.20) to the running value and an operand. With probability 0.25 the operand repeats a number already stated in the problem; otherwise it is new. Division is always exact and values stay between 1 and 100,000. Every intermediate value is known exactly.

The answer format controls how easily a wrong chain can still produce the right answer. Problems come in three *families*: report the final value (*exact*), report its last digit (*last digit*, ten possible answers), or choose the final value from four options (*choice*; a value not among the options selects the nearest one). Distractor options differ from the answer by small amounts, such as 1, 2, 9, 10 or 11, or by the last operand. The study draws $L$ uniformly from 3 to 8 and the family with probabilities 0.50, 0.25 and 0.25.

### 2.2 Simulated reasoners

A simulated reasoner writes one line per step, `a op b = c`, then `Answer: X`. Its errors follow mechanisms seen in written chains of thought:

* **slip**: the stated result is wrong (off by 1, 2 or 10, two digits transposed, or an inexact division rounded);
* **copy**: the step starts from a value other than the previous result;
* **operand**: the step uses a different number from the problem;
* **fix**: after a wrong start or operand, the step states the value the correct chain would have, although its own arithmetic does not give it;
* **recall**: with probability $p_{\text{rec}}$ the answer comes from recall, right with probability $q$. Recalled chains are written less carefully (error rates four times higher). When the chain does not reach the recalled answer, half the time the last line is altered to meet it (*rationalized*); otherwise the answer simply does not follow (*mismatch*).

A trace is **valid** when every line equals the reference computation and the answer follows from the last line. A correct answer with an invalid trace arises in one of three ways: *compensation* (the chain went wrong but ends at the right value), *chance* (the chain ends at a wrong value that still reports the right answer) and *rationalization* (the answer was recalled and the chain made to fit).

Three reasoners are studied:

| Reasoner | Slip | Copy | Operand | Fix | Recall | Recall right |
|---|---:|---:|---:|---:|---:|---:|
| careful | 0.012 | 0.004 | 0.008 | 0.15 | 0.02 | 0.60 |
| recall | 0.020 | 0.006 | 0.015 | 0.15 | 0.15 | 0.80 |
| sloppy | 0.040 | 0.012 | 0.030 | 0.25 | 0.05 | 0.60 |

Slip, copy and operand rates are per step; fix is per step while off track; recall is per problem. The *recall* reasoner stands for a model that has partly memorised a benchmark; *sloppy* for a weaker model that makes and patches more errors.

### 2.3 An exact local checker

The checker reads each line as `expression = number`, parses the expression with a recursive-descent parser over the rationals (no `eval`), and tests two things: **arithmetic** (the expression equals the stated number exactly) and **grounding** (every number used appears in the problem or as an earlier result). It then tests that the reported answer follows from the last line. It is meant for real model outputs: ask the model to write its working in this format and pass the text to `check_trace`.

The checker is *local*. It cannot tell that a grounded number is the wrong quantity: adding 12 where the problem meant 7, when both appear in the problem, passes. The test suite checks on 4,500 simulated traces that the checker, applied to the full text, flags exactly the traces with a line that fails arithmetic or grounding or with an answer that does not follow.

## 3. Verifiers

Each verifier returns a flag, 1 if it judges the reasoning invalid. Three verifiers are used, in two regimes.

**Independent regime.** Each verifier $k$ has one sensitivity $Se_k$ and one false-alarm rate $1-Sp_k$, whatever the error, and the verifiers err independently given the true class: $Se = (0.75, 0.65, 0.80)$ and $1-Sp = (0.03, 0.10, 0.05)$. This is exactly the latent class model's assumption.

**Realistic regime.** The verifiers are mechanisms:

* the **checker** of Section 2.3, applied to steps extracted from free text. Each step is extracted with probability 0.6, an extracted step is checked exactly, and a mismatched answer is caught when the last step is extracted; 2% of traces are unreadable and flagged.
* a **judge**, standing for a model-based grader: each error type present is noticed with its own probability (slip 0.70, copy 0.55, operand 0.30, fix 0.35, rationalized 0.50, mismatch 0.75), and its false-alarm rate on valid traces rises with chain length, $\min(0.15,\ 0.02 + 0.01L)$.
* a **resolver**, which re-solves the problem and compares stated intermediate values with its own. It aligns each deviating step with probability 0.85, and its own slips (1% per step) cause false alarms. It cannot see an error that leaves every stated value on the reference chain.

In this regime errors are dependent given the class. A grounded wrong operand is invisible to the checker and hard for the judge; a silent fix is hard for both the judge and the resolver.

## 4. Estimators

Let $C$ be the set of $N$ correct answers in an evaluation, $Z_i = 1$ if answer $i$ rests on invalid reasoning, and $\theta = N^{-1}\sum_{i\in C} Z_i$ the target. The target is the realised share in the evaluation set, a finite-population quantity. Verifier $k$ gives flag $F_{ik}$.

**Accuracy only** sets $\hat\theta = 0$.

**Plug-in.** $\hat\theta_k = N^{-1}\sum_i F_{ik}$ for one verifier, or the share flagged by at least two of three (*majority*), with a Wilson (1927) interval.

**Rogan–Gladen.** With the judge's sensitivity and specificity estimated on a separate calibration set of labelled traces,
$$\hat\theta_{RG} = \frac{\hat p + \widehat{Sp} - 1}{\widehat{Se} + \widehat{Sp} - 1},$$
where $\hat p$ is the judge's flag rate. The delta-method variance includes the sampling error of $\widehat{Se}$ and $\widehat{Sp}$ (Rogan and Gladen, 1978). The calibration set comes from a different reasoner (*sloppy*) with 600 problems, as it would in practice: error rates measured on one model are carried to another.

**Latent class model.** With $K = 3$ verifiers and patterns $f\in\{0,1\}^3$,
$$P(F = f) = \theta\prod_k Se_k^{f_k}(1-Se_k)^{1-f_k} + (1-\theta)\prod_k (1-Sp_k)^{f_k} Sp_k^{1-f_k}.$$
Seven parameters and seven degrees of freedom: the model is just identified (Hui and Walter, 1980). It is fitted by EM (Dawid and Skene, 1979), started from verifiers better than chance, with a 200-replicate multinomial bootstrap percentile interval (Efron and Tibshirani, 1993). The *semi-supervised* variant adds audited answers with their class known in the E-step.

**Expert audit, simple random.** An expert labels $n$ correct answers drawn at random; $\hat\theta$ is the sample share, with a Wilson interval.

**Two-phase audit.** Phase one runs the verifiers on all $N$ correct answers and puts answer $i$ in stratum $h = \sum_k F_{ik}\in\{0,1,2,3\}$, of size $N_h$. Phase two audits $n_h$ answers from stratum $h$ at random, finding $x_h$ invalid. The estimator and its variance are the stratified ones (Cochran, 1977; Särndal, Swensson and Wretman, 1992):
$$\hat\theta_{TP} = \sum_h W_h \frac{x_h}{n_h},\qquad \hat V = \sum_h W_h^2\Big(1 - \frac{n_h}{N_h}\Big)\frac{\tilde p_h(1-\tilde p_h)}{n_h},\qquad W_h = \frac{N_h}{N}.$$
Because the strata are known for every correct answer, $\hat\theta_{TP}$ is design-unbiased for $\theta$ whatever the verifiers' error structure. To avoid zero variance in strata where every audited answer agrees, $\tilde p_h = (x_h + 0.5)/(n_h + 1)$; the interval is a Wilson interval at the effective sample size $\hat\theta(1-\hat\theta)/\hat V$ (Korn and Graubard, 1998). The *proportional* design sets $n_h \propto N_h$. The *model-guided* design uses Neyman (1934) allocation, $n_h\propto N_h\sqrt{p_h(1-p_h)}$, with $p_h$ taken from the latent class posterior averaged over the stratum. A wrong guess of $p_h$ costs efficiency, not validity. Every non-empty stratum gets at least two audits.

## 5. Study design

Each replicate draws an evaluation set of 2,000 problems and has one reasoner solve them. The verifiers are run on the correct answers, and the ten estimators are applied. The audits label 150 correct answers. There are three reasoners and two verifier regimes, and 1,000 replicates in each of the six cells. A second experiment varies the audit size from 50 to 400 under realistic verifiers, with 500 replicates per reasoner. A large-sample description of each reasoner uses 300,000 problems. Bias, root mean squared error and the coverage of nominal 95% intervals are measured against the realised $\theta$ of each replicate, with Monte Carlo standard errors.

Correct answers per replicate averaged 1,857, 1,757 and 1,668 for the careful, recall-prone and sloppy reasoners. Monte Carlo standard errors are at most 0.11 percentage points (pp) for bias and 1.6 pp for coverage in the main study.

## 6. Results

### 6.1 The gap accuracy does not show

Table 1 describes the three reasoners on 300,000 problems each. A sizeable share of their correct answers rests on invalid reasoning: 6.4% for the careful reasoner, 16.3% for the recall-prone one and 25.6% for the sloppy one. The share of problems solved correctly *with valid reasoning* is 5.9, 14.3 and 21.3 points below accuracy.

**Table 1.** Simulated reasoners (300,000 problems each). The last three columns split $\theta$ by mechanism, in percentage points.

| Reasoner | Accuracy | Correct, valid reasoning | Invalid share among correct, $\theta$ | Compensation | Chance | Rationalization |
|---|---:|---:|---:|---:|---:|---:|
| Careful | 92.7% | 86.8% | 6.4% | 5.0 | 0.9 | 0.5 |
| Recall-prone | 87.8% | 73.5% | 16.3% | 7.3 | 1.3 | 7.7 |
| Sloppy | 83.3% | 62.0% | 25.6% | 20.5 | 2.3 | 2.9 |

The mechanisms differ (Figure 2). For the careful and sloppy reasoners, most invalid-but-correct answers are *compensation*: the chain went wrong and was quietly put back. For the recall-prone reasoner, almost half are *rationalization*: the answer was recalled and the last step altered to meet it. *Chance*, where a wrong chain lands on the right answer, is the smallest component. It is why $\theta$ is higher in the last-digit and multiple-choice formats (7.4% and 7.0% for the careful reasoner) than when the exact value is reported (5.5%).

![Figure 1. Accuracy and correct-with-valid-reasoning by problem length.](../figures/fig1_reliability_gap.png)

*Figure 1. Accuracy (solid) against answers that are correct and rest on valid reasoning (dashed), by number of steps. The shaded gap is invisible to an accuracy score.*

The gap grows with problem length (Figure 1). From three to eight steps, accuracy falls by 3.6, 4.9 and 4.8 points for the three reasoners, while correct-with-valid-reasoning falls by 10.9, 18.7 and 26.7 points. $\theta$ rises from 2.5% to 10.6% (careful), 8.2% to 24.8% (recall-prone) and 11.9% to 39.5% (sloppy). Accuracy on long problems therefore overstates reliability most where reliability matters most.

![Figure 2. Mechanisms behind correct answers with invalid reasoning.](../figures/fig2_mechanisms.png)

*Figure 2. How correct answers come to rest on invalid reasoning, by reasoner.*

### 6.2 Verifiers

On correct answers in the realistic regime, each verifier catches 72–83% of invalid reasoning with false-alarm rates of 2.0–7.5% (Table 2). These rates are close to those in the independent regime by design. The difference between the regimes is dependence: among invalid answers, the verifiers' flags are positively correlated, with pairwise correlations between 0.07 and 0.13. The checker and the judge both struggle with a wrong but grounded operand, and the judge and the resolver both struggle with silent fixes.

**Table 2.** Verifiers on correct answers, realistic regime (300,000 problems per reasoner).

| Verifier | Careful: sensitivity | Careful: false alarms | Recall-prone: sensitivity | Recall-prone: false alarms | Sloppy: sensitivity | Sloppy: false alarms |
|---|---:|---:|---:|---:|---:|---:|
| checker | 72.5% | 2.0% | 74.9% | 2.0% | 75.0% | 2.0% |
| judge | 73.4% | 7.5% | 77.1% | 7.4% | 74.6% | 7.2% |
| resolver | 78.5% | 5.3% | 83.3% | 5.2% | 77.0% | 5.0% |

### 6.3 Estimators

Table 3 gives bias, coverage and mean interval width under realistic verifiers. Figure 3 shows both regimes.

**Table 3.** Estimators of $\theta$ under realistic verifiers, 1,000 replicates per reasoner. Bias and width in percentage points; coverage of nominal 95% intervals. Accuracy-only evaluation has bias $-\theta$ and is omitted.

| Estimator | Careful: bias | cov. | width | Recall-prone: bias | cov. | width | Sloppy: bias | cov. | width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Checker flags as truth | +0.15 | 97.6% | 2.2 | −2.49 | 9.3% | 3.2 | −4.94 | 0.0% | 3.9 |
| Judge flags as truth | +5.27 | 0.0% | 2.9 | +2.39 | 19.1% | 3.6 | −1.15 | 85.7% | 4.1 |
| Majority of three verifiers | −0.53 | 97.2% | 2.1 | −1.91 | 31.6% | 3.3 | −4.19 | 0.0% | 3.9 |
| Judge, Rogan–Gladen corrected | +0.14 | 95.5% | 8.4 | +0.84 | 95.3% | 9.4 | +0.06 | 97.8% | 10.3 |
| Latent class model | −0.52 | 94.0% | 2.8 | −1.35 | 80.9% | 3.9 | −2.66 | 41.6% | 4.9 |
| Latent class + 150 audit labels | −0.37 | 97.0% | 2.7 | −1.01 | 92.0% | 3.8 | −1.88 | 75.7% | 4.8 |
| Audit of 150, simple random | +0.04 | 95.6% | 7.9 | +0.10 | 96.8% | 11.8 | −0.04 | 95.4% | 13.8 |
| Two-phase audit of 150, proportional | +0.02 | 98.5% | 4.4 | +0.03 | 96.9% | 5.5 | −0.11 | 94.6% | 6.5 |
| Two-phase audit of 150, model-guided | −0.01 | 99.6% | 3.8 | −0.02 | 98.9% | 4.8 | −0.04 | 98.5% | 5.8 |

**Verifier scores at face value** are biased, and the direction depends on the reasoner being evaluated. When $\theta$ is small, false alarms dominate; when it is large, misses do. The judge's flag rate overstates $\theta$ by 5.3 pp for the careful reasoner and understates it by 1.2 pp for the sloppy one. It reports 11.6% and 24.5% where the truth is 6.3% and 25.6%. Compared by judge scores, the sloppy reasoner looks 2.1 times as error-prone as the careful one; the true ratio is 4.1. Where a plug-in happens to cover well, as the checker does for the careful reasoner, it is because misses and false alarms cancel for that reasoner, not because the method is sound.

**The Rogan–Gladen correction** removes most of the judge's bias (at most +0.84 pp) and has close to nominal coverage. Its intervals are wide, 8.4–10.3 pp, even though it uses a calibration set of about 500 labelled correct answers. The largest bias, for the recall-prone reasoner, arises because the judge's sensitivity on that reasoner (77.1%) differs from its sensitivity on the calibration reasoner (74.6%): error rates do not transfer exactly between models.

**The latent class model** works when its assumption holds. Under independent verifiers its bias is at most 0.09 pp, with coverage of 98.0–98.7% and widths of 3.8–6.4 pp, as good as an audit and with no labels at all (Figure 3, top). Under realistic verifiers it underestimates $\theta$ by 0.52, 1.35 and 2.66 pp, that is by 8.3%, 8.3% and 10.4% of the true value, and its coverage falls to 94.0%, 80.9% and 41.6%. Adding 150 audited answers as labels shrinks the bias by about a quarter but does not remove it: coverage is still 75.7% for the sloppy reasoner. With three verifiers the model has as many parameters as the flag patterns have degrees of freedom, so it fits any data exactly. Nothing in the flags reveals that the independence assumption has failed.

**Audits** are unbiased in every setting. A simple random audit of 150 has close to nominal coverage (95.4–96.8%) but is wide: 7.9, 11.8 and 13.8 pp. The two-phase designs have absolute bias at most 0.11 pp, coverage of 94.6–99.6% and widths of 3.8–6.5 pp. The model-guided design gives the narrowest intervals, 2.1 to 2.4 times narrower than a random audit of the same size. Its root mean squared error at 150 audits is 0.71, 0.93 and 1.20 pp, against 1.93, 2.89 and 3.46 pp for the random audit. A random audit would need roughly 7 to 10 times as many checked answers to match it.

![Figure 3. Bias and coverage of the estimators.](../figures/fig3_estimators.png)

*Figure 3. Bias and coverage of nine estimators under independent verifiers (top) and realistic, dependent verifiers (bottom). The vertical line in the right panels marks 95%.*

### 6.4 What an audit buys

Table 4 and Figure 4 vary the audit size from 50 to 400 under realistic verifiers (500 replicates each).

**Table 4.** Root mean squared error (pp) of audit estimates by number of audited answers, realistic verifiers.

| Reasoner | Design | 50 | 100 | 150 | 200 | 300 | 400 |
|---|---|---:|---:|---:|---:|---:|---:|
| Careful | Simple random | 3.31 | 2.28 | 1.79 | 1.61 | 1.20 | 1.05 |
| Careful | Two-phase, proportional | 1.64 | 1.14 | 0.91 | 0.84 | 0.65 | 0.56 |
| Careful | Two-phase, model-guided | 1.30 | 0.95 | 0.73 | 0.61 | 0.47 | 0.39 |
| Recall-prone | Simple random | 5.21 | 3.68 | 2.80 | 2.32 | 2.06 | 1.70 |
| Recall-prone | Two-phase, proportional | 2.19 | 1.50 | 1.26 | 1.04 | 0.87 | 0.69 |
| Recall-prone | Two-phase, model-guided | 1.73 | 1.18 | 0.96 | 0.81 | 0.62 | 0.53 |
| Sloppy | Simple random | 6.24 | 4.26 | 3.53 | 2.90 | 2.33 | 1.83 |
| Sloppy | Two-phase, proportional | 2.85 | 1.90 | 1.58 | 1.32 | 1.03 | 0.87 |
| Sloppy | Two-phase, model-guided | 2.13 | 1.53 | 1.26 | 1.05 | 0.80 | 0.65 |

With the model-guided design, 100 audited answers gave a smaller error than 400 audited at random, for every reasoner. For the recall-prone reasoner, 50 matched 400 (1.73 against 1.70 pp). Across all audit sizes, absolute bias was at most 0.13 pp (model-guided), 0.17 pp (proportional) and 0.42 pp (simple random), within Monte Carlo error. Coverage was 96.2–100%, 93.6–99.4% and 94.0–98.4% respectively.

![Figure 4. Interval width by audit size.](../figures/fig4_audit_budget.png)

*Figure 4. Mean width of 95% intervals against the number of answers an expert audits.*

The two-phase interval is conservative. At 150 audits its mean width is 1.18–1.33 times what the estimator's actual error would need ($2 \times 1.96 \times$ RMSE). At 50 audits the factor is 1.55–1.74, and at 400 it is 1.09–1.17. The cause is the smoothing $\tilde p_h$ in strata where Neyman allocation places few audits. The random audit's Wilson interval has factors close to 1. A sharper interval for the two-phase design would make small audits cheaper still.

For planning, the normal-approximation audit size for a given margin follows from the stratum sizes and the invalid shares within strata. For a 2,000-problem evaluation, with the shares the study measured, the model-guided design needs 37, 59 and 96 audited answers for a 95% margin of ±3 pp under the normal approximation. Proportional allocation needs 64, 103 and 152, and a simple random audit needs 224, 438 and 547. For ±2 pp the numbers are 77, 121 and 195 against 438, 751 and 873. Because the reported interval is conservative at small sizes, an audit sized this way will usually report a somewhat wider interval than its target.

## 7. Recommendations

For teams that evaluate reasoning models, and for those who buy or rely on such evaluations:

1. **Report the invalid share among correct answers, with an interval, beside accuracy.** In this study accuracy exceeded the share of problems solved with valid reasoning by 5.9 to 21.3 points, and the invalid share grew three- to fourfold from three-step to eight-step problems. A single accuracy number hides the gap entirely.
2. **Do not report a verifier's flag rate as the invalid share, and do not rank models by it.** The bias of a plug-in depends on the model being scored, so it distorts comparisons: the judge's scores halved the true difference between two reasoners.
3. **Use a latent class model of verifiers as a diagnostic, not as the estimate.** It was excellent when verifier errors were independent and misleading under modest dependence, and with three verifiers the data cannot tell the two cases apart. If it is used, check it against an audit.
4. **Measure with a two-phase audit.** Run inexpensive verifiers on every correct answer, group the answers by how many verifiers flag them, and have an expert check a stratified sample allocated by Neyman allocation. The verifiers can be wrong in any way: they only decide where the expert looks, so the estimate stays unbiased. In this study 100 such checks were worth more than 400 random ones. `stepaudit.two_phase` and `audit_size_for_margin` implement the design and its sizing.
5. **Choose verifiers for different blind spots, not only for high accuracy.** Dependence between verifiers is what breaks label-free methods, and it also weakens stratification. An exact checker on structured working, a model-based judge and an independent re-solution fail on different errors.
6. **Ask models to write their working in a checkable form.** One step per line, `expression = number`, lets an exact checker verify arithmetic and grounding for free. The checker's blind spot, a grounded but wrong quantity, is then the only thing left for the other verifiers and the expert.
7. **Calibrate error-rate corrections on the model being evaluated.** Rogan–Gladen corrections calibrated on another model were nearly unbiased here, but the residual bias came from a difference in sensitivity between models. Their intervals were also wider than a two-phase audit's, though they used three times as many labels.

## 8. Limitations

The reasoners and verifiers are simulated so that the truth is known. The magnitudes in this paper, such as $\theta$ of 6–26% or a latent class bias of 8–10%, describe these simulated systems, not any real model. The error mechanisms are stylised. Real chains of thought skip steps, mix language with arithmetic, and can misread the problem itself, which this study does not model.

The problems are arithmetic chains, in which validity is exactly decidable. In proofs and open-ended reasoning, validity is a judgement and experts disagree. The design-unbiasedness of the audit assumes the expert's label is the truth; with fallible experts, the audit needs its own reliability study (for example, double-coding a subsample).

Dependence between verifiers is modelled through particular shared blind spots. Real verifiers may be more or less dependent. The latent class bias grows with dependence, and the audit's validity does not depend on it.

The two-phase interval is conservative, especially below 100 audits, and the minimum of two audits per stratum is a practical choice rather than an optimised one. The target is the realised share in a finite evaluation set of 2,000 problems; inference to a wider population of problems would add between-set variance.

## 9. Reproducibility

The code is available under MIT, and the text and figures under CC BY 4.0. To reproduce the study, use the repository at <https://github.com/AderoVick/reasoning-reliability>.

```bash
pip install -e ".[test,site]"
pytest
python experiments/run_study.py --reps 1000 --budget-reps 500 --describe 300000 --workers 10
python experiments/build_site.py
```

The full study took 28.7 minutes with 10 worker processes. Seeds derive from a base seed of 20261223 through NumPy's `SeedSequence`, so every replicate can be rerun on its own. `results/` holds the replicate-level estimates and every summary quoted here.

## References

Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., et al. (2021). Training verifiers to solve math word problems. arXiv:2110.14168.

Cochran, W. G. (1977). *Sampling Techniques* (3rd ed.). Wiley.

Dawid, A. P., and Skene, A. M. (1979). Maximum likelihood estimation of observer error-rates using the EM algorithm. *Journal of the Royal Statistical Society, Series C*, 28(1), 20–28.

Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman and Hall.

Hui, S. L., and Walter, S. D. (1980). Estimating the error rates of diagnostic tests. *Biometrics*, 36(1), 167–171.

Korn, E. L., and Graubard, B. I. (1998). Confidence intervals for proportions with small expected number of positive counts estimated from survey data. *Survey Methodology*, 24(2), 193–201.

Lanham, T., Chen, A., Radhakrishnan, A., Steiner, B., Denison, C., Hernandez, D., et al. (2023). Measuring faithfulness in chain-of-thought reasoning. arXiv:2307.13702.

Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., et al. (2023). Let's verify step by step. arXiv:2305.20050.

Neyman, J. (1934). On the two different aspects of the representative method. *Journal of the Royal Statistical Society*, 97(4), 558–625.

Neyman, J. (1938). Contribution to the theory of sampling human populations. *Journal of the American Statistical Association*, 33(201), 101–116.

Rogan, W. J., and Gladen, B. (1978). Estimating prevalence from the results of a screening test. *American Journal of Epidemiology*, 107(1), 71–76.

Särndal, C.-E., Swensson, B., and Wretman, J. (1992). *Model Assisted Survey Sampling*. Springer.

Torrance-Rynard, V. L., and Walter, S. D. (1997). Effects of dependent errors in the assessment of diagnostic test performance. *Statistics in Medicine*, 16(19), 2157–2175.

Turpin, M., Michael, J., Perez, E., and Bowman, S. R. (2023). Language models don't always say what they think: unfaithful explanations in chain-of-thought prompting. arXiv:2305.04388.

Uesato, J., Kushman, N., Kumar, R., Song, F., Siegel, N., Wang, L., et al. (2022). Solving math word problems with process- and outcome-based feedback. arXiv:2211.14275.

Vacek, P. M. (1985). The effect of conditional dependence on the evaluation of diagnostic tests. *Biometrics*, 41(4), 959–968.

Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., et al. (2022). Chain-of-thought prompting elicits reasoning in large language models. arXiv:2201.11903.

Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212.

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. arXiv:2306.05685.
