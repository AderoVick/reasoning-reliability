"""Figures for the paper and website, from results/ (run_study.py writes them).

    python experiments/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"

# Okabe-Ito colours (colour-blind safe), always with a second cue (marker, label or line style)
BLUE, ORANGE, GREEN, GREY, INK = "#0072B2", "#E69F00", "#009E73", "#8a8a8a", "#222222"
PROFILE_STYLE = {"careful": (BLUE, "o"), "recall": (ORANGE, "s"), "sloppy": (GREEN, "^")}
PROFILE_LABEL = {"careful": "Careful reasoner", "recall": "Recall-prone reasoner", "sloppy": "Sloppy reasoner"}
METHOD_ORDER = ["outcome_only", "plugin_checker", "plugin_judge", "plugin_majority", "rogan_gladen_judge",
                "latent_class", "latent_class_audit", "audit_srs", "two_phase_prop", "two_phase_neyman"]
METHOD_LABEL = {
    "outcome_only": "Accuracy only",
    "plugin_checker": "Checker flags as truth",
    "plugin_judge": "Judge flags as truth",
    "plugin_majority": "Majority of 3 verifiers",
    "rogan_gladen_judge": "Judge, corrected (Rogan-Gladen)",
    "latent_class": "Latent class model",
    "latent_class_audit": "Latent class + audit labels",
    "audit_srs": "Audit, simple random",
    "two_phase_prop": "Two-phase audit, proportional",
    "two_phase_neyman": "Two-phase audit, model-guided",
}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "savefig.dpi": 160, "figure.dpi": 100,
    })


def fig_gap():
    d = pd.read_csv(RESULTS / "by_length.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, p in zip(axes, ["careful", "recall", "sloppy"]):
        s = d[d.profile == p]
        ax.fill_between(s.length, 100 * s.correct_and_valid, 100 * s.accuracy, color=ORANGE, alpha=0.22, lw=0)
        ax.plot(s.length, 100 * s.accuracy, color=BLUE, lw=2.2, marker="o", ms=5)
        ax.plot(s.length, 100 * s.correct_and_valid, color=INK, lw=2.2, ls="--", marker="s", ms=4.5)
        ax.set_title(PROFILE_LABEL[p], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Steps in the problem")
        ax.set_xticks(range(3, 9))
        last = s.iloc[-1]
        ax.annotate("Answer correct", (last.length, 100 * last.accuracy), xytext=(-4, 7), textcoords="offset points",
                    ha="right", color=BLUE, fontsize=9.5)
        ax.annotate("Correct with valid\nreasoning", (last.length, 100 * last.correct_and_valid), xytext=(-4, -24),
                    textcoords="offset points", ha="right", color=INK, fontsize=9.5)
    axes[0].set_ylabel("Share of problems (%)")
    axes[0].set_ylim(40, 101)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_reliability_gap.png")
    plt.close(fig)


def fig_mechanisms():
    t = pd.read_csv(RESULTS / "reasoners.csv").set_index("profile").loc[["careful", "recall", "sloppy"]]
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    parts = [("mech_compensation", "Errors that cancel out", BLUE, None),
             ("mech_chance", "Wrong chain, right answer by chance", ORANGE, "//"),
             ("mech_rationalization", "Answer recalled, steps made to fit", GREEN, "..")]
    y = np.arange(len(t))[::-1]
    left = np.zeros(len(t))
    for col, label, color, hatch in parts:
        v = 100 * t[col].to_numpy()
        ax.barh(y, v, left=left, color=color, edgecolor="white", linewidth=1.5, height=0.58, label=label, hatch=hatch)
        left += v
    for yi, total in zip(y, left):
        ax.text(total + 0.4, yi, f"{total:.1f}%", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, [PROFILE_LABEL[p] for p in t.index])
    ax.set_xlabel("Share of correct answers resting on invalid reasoning (%)")
    ax.set_xlim(0, max(left) * 1.15)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=3, frameon=False, fontsize=9,
              handlelength=1.6, columnspacing=1.4)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_mechanisms.png")
    plt.close(fig)


def fig_estimators():
    """Bias and coverage of every estimator except accuracy-only (its bias is minus the invalid share)."""
    s = pd.read_csv(RESULTS / "summary.csv")
    methods = [m for m in METHOD_ORDER if m != "outcome_only"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharey=True)
    y = np.arange(len(methods))[::-1]
    for row, regime in enumerate(["independent", "realistic"]):
        for col, (metric, xlabel) in enumerate([("bias", "Bias (percentage points)"), ("coverage", "Coverage of 95% intervals (%)")]):
            ax = axes[row, col]
            for k, p in enumerate(["careful", "recall", "sloppy"]):
                color, marker = PROFILE_STYLE[p]
                d = s[(s.regime == regime) & (s.profile == p)].set_index("method").loc[methods]
                x = 100 * d[metric].to_numpy()
                ax.scatter(x, y + (k - 1) * 0.22, color=color, marker=marker, s=34, zorder=3,
                           label=PROFILE_LABEL[p], edgecolor="white", linewidth=0.6)
            if metric == "bias":
                ax.axvline(0, color=INK, lw=1)
                lim = 100 * s[s.method.isin(methods)].bias.abs().max() + 0.8
                ax.set_xlim(-lim, lim)
            else:
                ax.axvline(95, color=INK, lw=1)
                ax.set_xlim(-3, 103)
            ax.set_title(f"{'Independent' if regime == 'independent' else 'Realistic (dependent)'} verifiers",
                         fontsize=11, loc="left", color=INK)
            ax.set_xlabel(xlabel)
            ax.set_yticks(y, [METHOD_LABEL[m] for m in methods])
            ax.grid(axis="y", visible=False)
    axes[0, 0].legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_estimators.png")
    plt.close(fig)


def fig_budget():
    b = pd.read_csv(RESULTS / "budget.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    styles = {"audit_srs": (GREY, "o", "-", "Simple random audit"),
              "two_phase_prop": (ORANGE, "s", "--", "Two-phase, proportional"),
              "two_phase_neyman": (BLUE, "^", "-", "Two-phase, model-guided")}
    for ax, p in zip(axes, ["careful", "recall", "sloppy"]):
        for m, (color, marker, ls, label) in styles.items():
            d = b[(b.profile == p) & (b.method == m)].sort_values("budget")
            ax.plot(d.budget, 100 * d.width, color=color, marker=marker, ls=ls, lw=2, ms=5, label=label)
        ax.set_title(PROFILE_LABEL[p], fontsize=11, loc="left", color=INK)
        ax.set_xlabel("Correct answers audited by an expert")
    axes[0].set_ylabel("Mean 95% CI width (pp)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_audit_budget.png")
    plt.close(fig)


def main():
    style()
    FIGURES.mkdir(exist_ok=True)
    fig_gap()
    fig_mechanisms()
    fig_estimators()
    fig_budget()
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
