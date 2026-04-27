"""MCMC convergence diagnostics.

Wraps `HorseshoeLogistic.diagnostics()` results into structured reporting
and a hard-fail assertion. Standard thresholds (R-hat ≤ 1.01, ESS ≥ 100,
zero divergences) follow Vehtari et al. 2021 and the Stan/NumPyro defaults.

Usage:
    from ibd_bayes.inference.diagnostics import assert_converged
    diag = model.diagnostics()
    assert_converged(diag)  # raises ConvergenceError on failure
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ConvergenceError(RuntimeError):
    """Raised when MCMC fails standard convergence checks."""


@dataclass(frozen=True)
class ConvergenceReport:
    worst_rhat: float
    worst_rhat_param: str
    worst_ess: float
    worst_ess_param: str
    num_divergences: int
    rhat_threshold: float
    ess_threshold: float
    passed: bool

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ConvergenceReport":
        return cls(
            worst_rhat=float(d["worst_rhat"]),
            worst_rhat_param=str(d["worst_rhat_param"]),
            worst_ess=float(d["worst_ess"]),
            worst_ess_param=str(d["worst_ess_param"]),
            num_divergences=int(d["num_divergences"]),
            rhat_threshold=float(d["rhat_threshold"]),
            ess_threshold=float(d["ess_threshold"]),
            passed=bool(d["passed"]),
        )

    def format(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[MCMC {status}] "
            f"R-hat={self.worst_rhat:.4f} (≤ {self.rhat_threshold}) at `{self.worst_rhat_param}` | "
            f"ESS={self.worst_ess:.1f} (≥ {self.ess_threshold}) at `{self.worst_ess_param}` | "
            f"divergences={self.num_divergences}"
        )


def assert_converged(
    diag: dict[str, Any] | ConvergenceReport,
    *,
    strict: bool = True,
) -> ConvergenceReport:
    """Validate diagnostics. If `strict`, raise on failure; else warn.

    Returns the parsed report so callers can log/store it.
    """
    report = (
        diag
        if isinstance(diag, ConvergenceReport)
        else ConvergenceReport.from_dict(diag)
    )
    if not report.passed:
        msg = (
            f"MCMC convergence failed. {report.format()}. "
            "Increase num_warmup/num_samples, raise target_accept, "
            "or reparameterize the model."
        )
        if strict:
            raise ConvergenceError(msg)
        import warnings

        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return report
