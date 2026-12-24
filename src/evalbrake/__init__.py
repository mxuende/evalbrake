"""evalbrake: stop LLM evals as soon as the verdict is proven."""

from .gate import Gate, Metric, Verdict
from .models import Case, Outcome
from .runner import CaseError, RunResult, run_gate

__all__ = [
    "Case",
    "CaseError",
    "Gate",
    "Metric",
    "Outcome",
    "RunResult",
    "Verdict",
    "run_gate",
]
__version__ = "0.1.0"
