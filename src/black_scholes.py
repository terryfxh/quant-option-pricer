"""
Closed-form Black-Scholes-Merton pricing and Greeks, plus the closed-form
price of a *geometric*-average Asian option (used later as a control variate).

Under the risk-neutral measure the underlying follows geometric Brownian motion

    dS_t = (r - q) S_t dt + sigma S_t dW_t,

so S_T is lognormal and European payoffs have closed-form expectations.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, r, sigma, T, q=0.0):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bs_price(S, K, r, sigma, T, q=0.0, option="call"):
    """Black-Scholes price of a European call or put."""
    d1, d2 = _d1_d2(S, K, r, sigma, T, q)
    if option == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    raise ValueError("option must be 'call' or 'put'")


def bs_greeks(S, K, r, sigma, T, q=0.0, option="call"):
    """Analytic delta and vega (vega is the same for call and put)."""
    d1, d2 = _d1_d2(S, K, r, sigma, T, q)
    if option == "call":
        delta = np.exp(-q * T) * norm.cdf(d1)
    else:
        delta = -np.exp(-q * T) * norm.cdf(-d1)
    vega = S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)
    return {"delta": float(delta), "vega": float(vega)}


def geometric_asian_price(S, K, r, sigma, T, n_steps, option="call"):
    """
    Closed-form price of a *geometric*-average-price Asian option monitored at
    n equally spaced dates t_i = i*T/n, i = 1..n (the start S0 is not included).

    The geometric average of a GBM is lognormal: log G has mean m and variance v
        m = log S + (r - sigma^2/2) * T (n+1)/(2n)
        v = sigma^2 * T * (n+1)(2n+1) / (6 n^2)
    so the price is the lognormal expectation E[(G-K)+] discounted at r. This
    exact value is used as the control variate for the arithmetic Asian.
    """
    n = n_steps
    m = np.log(S) + (r - 0.5 * sigma ** 2) * T * (n + 1) / (2 * n)
    v = sigma ** 2 * T * (n + 1) * (2 * n + 1) / (6 * n ** 2)
    sd = np.sqrt(v)
    d1 = (m - np.log(K) + v) / sd
    d2 = d1 - sd
    disc = np.exp(-r * T)
    fwd = np.exp(m + 0.5 * v)            # E[G]
    if option == "call":
        return disc * (fwd * norm.cdf(d1) - K * norm.cdf(d2))
    return disc * (K * norm.cdf(-d2) - fwd * norm.cdf(-d1))
