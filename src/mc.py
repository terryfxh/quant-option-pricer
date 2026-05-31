"""
Monte Carlo pricing under risk-neutral geometric Brownian motion, with two
variance-reduction techniques:

* Antithetic variates -- pair each normal draw Z with -Z. The two payoffs are
  negatively correlated, so their average has lower variance at no extra draws.

* Control variates -- subtract a quantity with known expectation that is highly
  correlated with the payoff:  Y* = Y - b (C - E[C]),  with the variance-
  minimizing  b = Cov(Y, C) / Var(C). For the European option C is the
  discounted terminal price (E = S0); for the arithmetic Asian, C is the
  discounted geometric-Asian payoff (E from the closed form).

Every pricer returns (price, standard_error) so the Monte Carlo error is always
reported alongside the estimate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .black_scholes import geometric_asian_price


@dataclass
class MCResult:
    price: float
    stderr: float
    n_paths: int
    method: str


def _terminal_prices(S0, r, sigma, T, n, rng, antithetic=False):
    """Simulate risk-neutral terminal prices S_T (lognormal, exact)."""
    if antithetic:
        half = n // 2
        z = rng.standard_normal(half)
        z = np.concatenate([z, -z])
    else:
        z = rng.standard_normal(n)
    drift = (r - 0.5 * sigma ** 2) * T
    return S0 * np.exp(drift + sigma * np.sqrt(T) * z)


def _payoff(ST, K, option):
    return np.maximum(ST - K, 0.0) if option == "call" else np.maximum(K - ST, 0.0)


def _summarize(discounted, method, n):
    price = float(discounted.mean())
    stderr = float(discounted.std(ddof=1) / np.sqrt(len(discounted)))
    return MCResult(price=price, stderr=stderr, n_paths=n, method=method)


def mc_european(S0, K, r, sigma, T, n, option="call", method="plain", seed=0):
    """Price a European option by Monte Carlo. method in {plain, antithetic, control}."""
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)

    if method == "antithetic":
        ST = _terminal_prices(S0, r, sigma, T, n, rng, antithetic=True)
        payoff = disc * _payoff(ST, K, option)
        # average each antithetic pair, then treat pairs as the samples
        pair = payoff.reshape(2, -1)
        samples = pair.mean(axis=0)
        return _summarize(samples, "antithetic", n)

    ST = _terminal_prices(S0, r, sigma, T, n, rng)
    payoff = disc * _payoff(ST, K, option)

    if method == "control":
        # control = discounted terminal price, known mean E[disc*ST] = S0
        control = disc * ST
        cov = np.cov(payoff, control, ddof=1)
        b = cov[0, 1] / cov[1, 1]
        adjusted = payoff - b * (control - S0)
        return _summarize(adjusted, "control", n)

    return _summarize(payoff, "plain", n)


def _asian_paths(S0, r, sigma, T, n_steps, n, rng, antithetic=False):
    """Simulate full GBM paths and return arithmetic & geometric average prices."""
    dt = T / n_steps
    if antithetic:
        half = n // 2
        z = rng.standard_normal((half, n_steps))
        z = np.concatenate([z, -z], axis=0)
    else:
        z = rng.standard_normal((n, n_steps))
    incr = (r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    logpaths = np.log(S0) + np.cumsum(incr, axis=1)
    paths = np.exp(logpaths)
    arith = paths.mean(axis=1)
    geo = np.exp(np.log(paths).mean(axis=1))
    return arith, geo


def mc_asian_arithmetic(S0, K, r, sigma, T, n_steps, n,
                        option="call", control=True, seed=0):
    """
    Price an arithmetic-average Asian option (no closed form) by Monte Carlo,
    optionally using the geometric-Asian option as a control variate.
    """
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)
    arith, geo = _asian_paths(S0, r, sigma, T, n_steps, n, rng)

    payoff = disc * _payoff(arith, K, option)
    if not control:
        return _summarize(payoff, "plain", n)

    geo_payoff = disc * _payoff(geo, K, option)
    geo_exact = geometric_asian_price(S0, K, r, sigma, T, n_steps, option)
    cov = np.cov(payoff, geo_payoff, ddof=1)
    b = cov[0, 1] / cov[1, 1]
    adjusted = payoff - b * (geo_payoff - geo_exact)
    return _summarize(adjusted, "control(geometric)", n)
