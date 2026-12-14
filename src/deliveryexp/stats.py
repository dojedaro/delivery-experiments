"""Estimators for online experiments: differences, ratio metrics, CUPED, clustered and
switchback standard errors, sample-ratio checks and power.

Every function works on plain numpy arrays and is tested against a known answer, a bootstrap or
statsmodels in ``tests/``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

ALPHA = 0.05  # two-sided significance level used for every CI, test and MDE in this project


@dataclass(frozen=True)
class Estimate:
    """A point estimate with its standard error, confidence interval and two-sided p-value."""

    estimate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    df: float = float("inf")

    def covers(self, truth: float) -> bool:
        """True if the confidence interval contains ``truth`` (endpoints included)."""
        return self.ci_low <= truth <= self.ci_high

    def to_dict(self) -> dict[str, float]:
        """Plain-dict form for CSV/JSON output."""
        return asdict(self)


def make_estimate(estimate: float, se: float, df: float = float("inf"), alpha: float = ALPHA) -> Estimate:
    """Wald interval and p-value; uses Student t when ``df`` is finite (few clusters)."""
    if np.isfinite(df):
        crit, sf = stats.t.ppf(1 - alpha / 2, df), (lambda q: stats.t.sf(q, df))
    else:
        crit, sf = stats.norm.ppf(1 - alpha / 2), stats.norm.sf
    z = estimate / se if se > 0 else 0.0
    p = 2 * sf(abs(z)) if se > 0 else 1.0
    return Estimate(
        float(estimate), float(se), float(estimate - crit * se), float(estimate + crit * se), float(p), df
    )


def diff_in_means(
    y_t: np.ndarray, y_c: np.ndarray, df: float = float("inf"), alpha: float = ALPHA
) -> Estimate:
    """Difference in means with the unpooled (Welch / Neyman) standard error."""
    y_t, y_c = np.asarray(y_t, float), np.asarray(y_c, float)
    se = np.sqrt(y_t.var(ddof=1) / y_t.size + y_c.var(ddof=1) / y_c.size)
    return make_estimate(y_t.mean() - y_c.mean(), se, df, alpha)


def relative_lift(
    y_t: np.ndarray, y_c: np.ndarray, df: float = float("inf"), alpha: float = ALPHA
) -> Estimate:
    """Relative lift mean(y_t) / mean(y_c) - 1 with a delta-method standard error.

    The two arms are independent samples, so
    Var(a/b) ~= Var(a)/b^2 + a^2 Var(b)/b^4, with a, b the arm means.
    """
    y_t, y_c = np.asarray(y_t, float), np.asarray(y_c, float)
    a, b = y_t.mean(), y_c.mean()
    va, vb = y_t.var(ddof=1) / y_t.size, y_c.var(ddof=1) / y_c.size
    se = np.sqrt(va / b**2 + a**2 * vb / b**4)
    return make_estimate(a / b - 1, se, df, alpha)


def ratio_metric(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """Ratio-of-sums metric sum(num)/sum(den) over independent units, and its delta-method variance.

    Used for per-order metrics (ETA per order, late rate, contribution per order) when the
    randomization unit is a customer, zone or window: units are independent, orders within a unit
    are not, so the unit-level delta method is the right variance (a naive per-order SE is too small).
    """
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = num.size
    mx, my = num.mean(), den.mean()
    r = mx / my
    cov = np.cov(num, den, ddof=1)
    var = (cov[0, 0] - 2 * r * cov[0, 1] + r**2 * cov[1, 1]) / (n * my**2)
    return float(r), float(var)


def ratio_metric_diff(
    num_t: np.ndarray,
    den_t: np.ndarray,
    num_c: np.ndarray,
    den_c: np.ndarray,
    df: float = float("inf"),
    alpha: float = ALPHA,
) -> Estimate:
    """Difference of two independent ratio metrics, delta-method SE."""
    rt, vt = ratio_metric(num_t, den_t)
    rc, vc = ratio_metric(num_c, den_c)
    return make_estimate(rt - rc, np.sqrt(vt + vc), df, alpha)


def cuped(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """CUPED-adjusted outcome y - theta (x - mean(x)), theta = cov(y, x) / var(x) pooled over arms.

    ``x`` must be measured before treatment (here: the unit's pre-period value), so the adjustment
    cannot absorb any treatment effect and the adjusted means stay unbiased. The variance of the
    adjusted mean falls by the factor (1 - corr(y, x)^2).
    """
    y, x = np.asarray(y, float), np.asarray(x, float)
    vx = x.var(ddof=1)
    theta = np.cov(y, x, ddof=1)[0, 1] / vx if vx > 0 else 0.0
    return y - theta * (x - x.mean())


def ols_cluster(y: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients with CR1 cluster-robust standard errors (same as statsmodels' 'cluster')."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    _, cl = np.unique(clusters, return_inverse=True)
    g = cl.max() + 1
    scores = np.zeros((g, k))
    np.add.at(scores, cl, X * resid[:, None])
    meat = scores.T @ scores
    corr = g / (g - 1) * (n - 1) / (n - k)
    vcov = corr * xtx_inv @ meat @ xtx_inv
    return beta, np.sqrt(np.diag(vcov))


class FixedEffectsProjector:
    """Partial out a fixed design (fixed effects) once, then estimate many treatment effects fast.

    By Frisch-Waugh-Lovell, the coefficient on treatment d in a weighted regression of y on
    [d, F] equals the coefficient from regressing the residualized y on the residualized d. When
    F and the weights are the same across replications (as in a switchback with fixed windows),
    the projection is computed once and each replication costs two matrix-vector products.
    """

    def __init__(self, fe: np.ndarray, weights: np.ndarray | None = None) -> None:
        n = fe.shape[0]
        self.sqrt_w = np.sqrt(weights) if weights is not None else np.ones(n)
        q, r = np.linalg.qr(fe * self.sqrt_w[:, None])
        keep = np.abs(np.diag(r)) > 1e-10 * np.abs(np.diag(r)).max()
        self.q = q[:, keep]
        self.n, self.k = n, int(keep.sum()) + 1  # + treatment column

    def residualize(self, v: np.ndarray) -> np.ndarray:
        """Weighted residuals of columns of v (n,) or (n, R) on the fixed effects."""
        vw = v * (self.sqrt_w if v.ndim == 1 else self.sqrt_w[:, None])
        return vw - self.q @ (self.q.T @ vw)

    def effect(
        self, y: np.ndarray, d: np.ndarray, clusters: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Treatment coefficient and CR1 SE for each column of y, d (both (n, R)).

        Returns (beta (R,), se (R,), number of clusters).
        """
        yt, dt = self.residualize(y), self.residualize(d)
        sdd = (dt * dt).sum(0)
        beta = (dt * yt).sum(0) / sdd
        u = yt - beta * dt
        _, cl = np.unique(clusters, return_inverse=True)
        g = cl.max() + 1
        scores = np.zeros((g, y.shape[1]))
        np.add.at(scores, cl, dt * u)
        corr = g / (g - 1) * (self.n - 1) / (self.n - self.k)
        se = np.sqrt(corr * (scores**2).sum(0)) / sdd
        return beta, se, g


def srm_test(observed: np.ndarray, expected_share: np.ndarray | None = None) -> tuple[float, float]:
    """Sample-ratio-mismatch chi-square test on unit counts per arm. Returns (chi2, p-value).

    A small p-value (the usual alarm is p < 0.001) means assignment or logging is broken and the
    experiment should not be read until that is fixed.
    """
    observed = np.asarray(observed, float)
    share = (
        np.full(observed.size, 1 / observed.size) if expected_share is None else np.asarray(expected_share)
    )
    res = stats.chisquare(observed, observed.sum() * share / share.sum())
    return float(res.statistic), float(res.pvalue)


def mde(se: float, alpha: float = ALPHA, power: float = 0.8, df: float = float("inf")) -> float:
    """Minimum detectable effect (two-sided test) for an estimator with standard error ``se``."""
    dist = stats.norm if not np.isfinite(df) else stats.t(df)
    return float((dist.ppf(1 - alpha / 2) + dist.ppf(power)) * se)


def sample_size_per_arm(sd: float, effect: float, alpha: float = ALPHA, power: float = 0.8) -> float:
    """Units per arm for a two-sample test of means with common sd to detect ``effect``."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(2 * (z * sd / effect) ** 2)


def power_at(effect: float, se: float, alpha: float = ALPHA) -> float:
    """Power of a two-sided z-test with standard error ``se`` when the true effect is ``effect``."""
    crit = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.sf(crit - effect / se) + stats.norm.cdf(-crit - effect / se))
