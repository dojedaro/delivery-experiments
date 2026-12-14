"""Looking at an experiment more than once: why naive peeking inflates false positives, and two
valid alternatives.

* **Group-sequential (O'Brien-Fleming).** Pre-plan K looks. On the Brownian-motion scale the
  O'Brien-Fleming boundary is a constant c, i.e. |Z_k| >= c / sqrt(t_k) at information fraction t_k.
  c is found by exact recursive numerical integration (no Monte Carlo), so the overall type-I
  error is alpha.
* **mSPRT (mixture sequential probability ratio test).** An always-valid test: with a N(0, tau^2)
  mixture over the effect and an estimate theta_hat with variance v, the mixture likelihood ratio
  is Lambda = sqrt(v / (v + tau^2)) * exp(tau^2 theta_hat^2 / (2 v (v + tau^2))). Rejecting the first
  time Lambda >= 1/alpha keeps the type-I error at most alpha whenever and however often you look.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def _grid_density_step(x: np.ndarray, f: np.ndarray, var: float) -> np.ndarray:
    """Convolve a density on grid x with a N(0, var) increment (trapezoid rule)."""
    dx = x[1] - x[0]
    kern = stats.norm.pdf(x[:, None] - x[None, :], scale=np.sqrt(var))
    return kern @ (f * dx)


def non_crossing_probability(bounds_b: np.ndarray, times: np.ndarray, n_grid: int = 1201) -> float:
    """P(|B(t_k)| < bounds_b[k] for all k) for standard Brownian motion B at increasing times."""
    width = float(np.max(bounds_b))
    x = np.linspace(-width, width, n_grid)
    f = stats.norm.pdf(x, scale=np.sqrt(times[0]))
    f = np.where(np.abs(x) < bounds_b[0], f, 0.0)
    for k in range(1, len(times)):
        f = _grid_density_step(x, f, times[k] - times[k - 1])
        f = np.where(np.abs(x) < bounds_b[k], f, 0.0)
    dx = x[1] - x[0]
    return float(np.trapezoid(f, dx=dx))


def crossing_probability(z_bounds: np.ndarray, info_fractions: np.ndarray) -> float:
    """Type-I error of a two-sided group-sequential test with z-scale boundaries."""
    t = np.asarray(info_fractions, float)
    return 1.0 - non_crossing_probability(np.asarray(z_bounds) * np.sqrt(t), t)


def obrien_fleming_bounds(n_looks: int, alpha: float = 0.05, info_fractions: np.ndarray | None = None):
    """Two-sided O'Brien-Fleming z boundaries for ``n_looks`` looks with overall type-I error alpha."""
    t = np.arange(1, n_looks + 1) / n_looks if info_fractions is None else np.asarray(info_fractions, float)

    def excess(c: float) -> float:
        return 1.0 - non_crossing_probability(np.full(t.size, c), t) - alpha

    c = optimize.brentq(excess, 1.0, 6.0, xtol=1e-6)
    return c / np.sqrt(t)


def msprt_lambda(theta_hat: np.ndarray, var: np.ndarray, tau2: float) -> np.ndarray:
    """Normal-mixture SPRT likelihood ratio for H0: theta = 0."""
    theta_hat, var = np.asarray(theta_hat, float), np.asarray(var, float)
    return np.sqrt(var / (var + tau2)) * np.exp(tau2 * theta_hat**2 / (2 * var * (var + tau2)))


def msprt_reject(theta_hat: np.ndarray, var: np.ndarray, tau2: float, alpha: float = 0.05) -> np.ndarray:
    """First-look rejection under mSPRT. Inputs are (R, K): estimate and variance at each look.

    Returns the index of the first look with Lambda >= 1/alpha, or -1 if never.
    """
    hit = msprt_lambda(theta_hat, var, tau2) >= 1 / alpha
    return np.where(hit.any(1), hit.argmax(1), -1)


def first_crossing(z: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Index of the first look where |z| >= bound (z is (R, K)), or -1 if never."""
    hit = np.abs(z) >= np.asarray(bounds)[None, :]
    return np.where(hit.any(1), hit.argmax(1), -1)
