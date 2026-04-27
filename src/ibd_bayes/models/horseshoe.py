"""Horseshoe-prior Bayesian logistic regression via NumPyro.

Reference: Carvalho, Polson, Scott (2010) — the horseshoe estimator.
NumPyro/JAX backend chosen for 10-50x speedup over PyMC/Stan on this model
class; also matches modern bioinformatics/biotech hiring signal.

Posterior inference: NUTS. After fitting, posterior samples of the
coefficients let us compute PIPs (posterior inclusion probabilities) via
thresholding on |coef| or via a spike-and-slab reparameterization.

This file is the smallest viable horseshoe logistic that will:
    - fit on n~400, p~1500 in minutes,
    - give calibrated posterior predictions,
    - yield PIPs usable by inference/pip_selection.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpy.typing import NDArray
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS
from scipy.special import expit


@dataclass
class HorseshoeConfig:
    num_warmup: int = 1000
    num_samples: int = 1000
    num_chains: int = 2
    target_accept: float = 0.9
    max_tree_depth: int = 10
    tau_scale: float = 1.0
    seed: int = 0


def horseshoe_logistic_model(
    X: jnp.ndarray,
    y: jnp.ndarray | None = None,
    tau_scale: float = 1.0,
) -> None:
    """NumPyro model: logistic regression with horseshoe prior on coefs.

    Intercept: Normal(0, 5).
    Global scale tau ~ HalfCauchy(tau_scale).
    Local scales lambda_j ~ HalfCauchy(1).
    Coefficients beta_j ~ Normal(0, tau * lambda_j).
    """
    n, p = X.shape
    intercept = numpyro.sample("intercept", dist.Normal(0.0, 5.0))
    tau = numpyro.sample("tau", dist.HalfCauchy(tau_scale))
    with numpyro.plate("features", p):
        lam = numpyro.sample("lambda", dist.HalfCauchy(1.0))
        beta = numpyro.sample("beta", dist.Normal(0.0, tau * lam))
    logits = intercept + X @ beta
    numpyro.sample("obs", dist.Bernoulli(logits=logits), obs=y)


@dataclass
class HorseshoeLogistic:
    """Scikit-learn-ish wrapper around the NumPyro model.

    Usage:
        model = HorseshoeLogistic(HorseshoeConfig())
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)
        pips = model.posterior_inclusion_probabilities(threshold=0.1)
    """

    config: HorseshoeConfig = field(default_factory=HorseshoeConfig)
    samples: dict[str, Any] = field(default_factory=dict)
    _n_features: int = 0
    _mcmc: MCMC | None = None
    _num_divergences: int = 0

    def fit(self, X: NDArray[np.float64], y: NDArray[np.int64]) -> "HorseshoeLogistic":
        self._n_features = X.shape[1]
        rng_key = jax.random.PRNGKey(self.config.seed)
        kernel = NUTS(
            horseshoe_logistic_model,
            target_accept_prob=self.config.target_accept,
            max_tree_depth=self.config.max_tree_depth,
        )
        mcmc = MCMC(
            kernel,
            num_warmup=self.config.num_warmup,
            num_samples=self.config.num_samples,
            num_chains=self.config.num_chains,
            progress_bar=False,
        )
        mcmc.run(
            rng_key,
            X=jnp.asarray(X),
            y=jnp.asarray(y),
            tau_scale=self.config.tau_scale,
            extra_fields=("diverging",),
        )
        self.samples = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
        self._mcmc = mcmc
        extra = mcmc.get_extra_fields()
        if "diverging" in extra:
            self._num_divergences = int(np.asarray(extra["diverging"]).sum())
        return self

    def diagnostics(
        self,
        rhat_threshold: float = 1.01,
        ess_threshold: float = 100.0,
    ) -> dict[str, Any]:
        """Convergence diagnostics: R-hat, effective sample size, divergences.

        Returns a dict with worst-case values and a `passed` boolean. Use
        `ibd_bayes.inference.diagnostics.assert_converged` to fail loudly.
        """
        self._check_fitted()
        if self._mcmc is None:
            raise RuntimeError("MCMC handle missing; refit the model.")
        # group_by_chain=True needed for valid R-hat across chains.
        per_chain = {
            k: np.asarray(v) for k, v in self._mcmc.get_samples(group_by_chain=True).items()
        }
        stats = summary(per_chain, group_by_chain=True)
        worst_rhat = 0.0
        worst_ess = float("inf")
        worst_rhat_param = ""
        worst_ess_param = ""
        for name, s in stats.items():
            r = float(np.nanmax(s["r_hat"]))
            e = float(np.nanmin(s["n_eff"]))
            if r > worst_rhat:
                worst_rhat, worst_rhat_param = r, name
            if e < worst_ess:
                worst_ess, worst_ess_param = e, name
        passed = (
            worst_rhat <= rhat_threshold
            and worst_ess >= ess_threshold
            and self._num_divergences == 0
        )
        return {
            "worst_rhat": worst_rhat,
            "worst_rhat_param": worst_rhat_param,
            "worst_ess": worst_ess,
            "worst_ess_param": worst_ess_param,
            "num_divergences": self._num_divergences,
            "rhat_threshold": rhat_threshold,
            "ess_threshold": ess_threshold,
            "passed": bool(passed),
        }

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Posterior-mean predictive probability for class 1."""
        return self.predict_proba_samples(X).mean(axis=1)

    def predict_proba_samples(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Per-MCMC-sample predictive probability, shape (n_test, n_samples).

        Use `.mean(axis=1)` for point estimate, `np.quantile(.., axis=1)` for HDI.
        """
        self._check_fitted()
        beta = self.samples["beta"]            # (S, p)
        intercept = self.samples["intercept"]  # (S,)
        logits = intercept[None, :] + X @ beta.T  # (n, S)
        return expit(logits)

    def posterior_inclusion_probabilities(
        self, threshold: float = 0.1
    ) -> NDArray[np.float64]:
        """PIP_j = P(|beta_j| > threshold | data).

        The horseshoe prior is continuous (no exact zero mass), so PIPs need
        a magnitude threshold. Choose `threshold` on the CLR-coefficient
        scale — default 0.1 corresponds to a ~10% odds shift per CLR unit.
        """
        self._check_fitted()
        beta = self.samples["beta"]
        return (np.abs(beta) > threshold).mean(axis=0)

    def posterior_mean_coefs(self) -> NDArray[np.float64]:
        self._check_fitted()
        return self.samples["beta"].mean(axis=0)

    def posterior_samples(self) -> dict[str, NDArray[np.float64]]:
        self._check_fitted()
        return self.samples

    def _check_fitted(self) -> None:
        if not self.samples:
            raise RuntimeError("Call fit() before predict/posterior methods.")


def configure_numpyro(num_chains: int = 2) -> None:
    """Set sensible defaults. Call once at program start."""
    numpyro.set_host_device_count(num_chains)
