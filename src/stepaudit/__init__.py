"""stepaudit: how often is AI reasoning wrong when the final answer is right?

Modules
-------
problems    multi-step arithmetic problems with exact step-level ground truth
checker     exact local checker for written solutions (works on real model output)
reasoners   simulated reasoners with known error mechanisms
verifiers   imperfect verifiers: the checker, a simulated judge and a re-solver
estimators  plug-in, misclassification-corrected, latent class and audit estimators
"""

from .checker import TraceCheck, check_trace, evaluate
from .estimators import (Estimate, allocate, audit_size_for_margin, audit_srs, dawid_skene,
                         latent_class, outcome_only, plugin, rogan_gladen, stratified, two_phase,
                         wilson)
from .problems import Problem, generate, report, sample_problems
from .reasoners import PROFILES, Profile, Trace, simulate, simulate_many

__all__ = [
    "Problem", "generate", "report", "sample_problems",
    "check_trace", "evaluate", "TraceCheck",
    "PROFILES", "Profile", "Trace", "simulate", "simulate_many",
    "Estimate", "wilson", "outcome_only", "plugin", "rogan_gladen", "dawid_skene", "latent_class",
    "audit_srs", "allocate", "stratified", "two_phase", "audit_size_for_margin",
]
__version__ = "1.0.0"
