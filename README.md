# Monte Carlo Option Pricer — Variance Reduction & Convergence

A compact, rigorous study of pricing options by Monte Carlo under the
risk-neutral measure, built to show three things clearly: that the simulation
is *correct* (it matches closed-form Black–Scholes within Monte Carlo error),
that **variance reduction** materially improves it, and that the estimator
converges at the textbook $1/\sqrt{N}$ rate.

It also prices an **arithmetic-average Asian option** — which has *no* closed
form — using the geometric-average Asian (which does) as a control variate, a
classic technique that here collapses the standard error by ~36×.

---

## The mathematics

Under the risk-neutral measure the underlying follows geometric Brownian motion

$$dS_t = r\,S_t\,dt + \sigma\,S_t\,dW_t \;\Rightarrow\;
S_T = S_0\exp\!\Big[(r-\tfrac{1}{2}\sigma^2)T + \sigma\sqrt{T}\,Z\Big],\quad Z\sim N(0,1),$$

and any option price is the discounted risk-neutral expectation of its payoff,
$V_0 = e^{-rT}\,\mathbb{E}[\text{payoff}]$. Monte Carlo estimates that
expectation by averaging over simulated paths; the only error is statistical,
and it shrinks like $1/\sqrt{N}$.

**Variance reduction.** Two unbiased techniques cut the constant in front of
that rate:

- *Antithetic variates* — draw each $Z$ together with $-Z$. The two payoffs are
  negatively correlated, so the paired average has lower variance for free.
- *Control variates* — subtract a correlated quantity with known mean,
  $Y^\* = Y - b\,(C - \mathbb{E}[C])$, with the variance-minimizing
  $b = \mathrm{Cov}(Y,C)/\mathrm{Var}(C)$. For the European option the control is
  the discounted terminal price (mean $S_0$); for the arithmetic Asian it is the
  discounted **geometric**-Asian payoff, whose exact price is known in closed
  form.

**Geometric Asian closed form.** The geometric average of a GBM is itself
lognormal, with $\log G$ having mean and variance (for $n$ equally spaced
monitoring dates)

$$m = \log S_0 + \big(r-\tfrac{\sigma^2}{2}\big)T\,\frac{n+1}{2n},\qquad
v = \sigma^2 T\,\frac{(n+1)(2n+1)}{6n^2},$$

so the price is the lognormal expectation $e^{-rT}\,\mathbb{E}[(G-K)^+]$. This
exact value anchors the control variate (and was unit-checked against a direct
simulation of the geometric payoff).

---

## Results

Parameters: $S_0 = K = 100$, $r = 5\%$, $\sigma = 20\%$, $T = 1$.

**1 · Validation — Monte Carlo agrees with Black–Scholes.** European call,
closed-form price **10.4506**. Each Monte Carlo estimate (200k paths) lands
within ~1.5 standard errors:

| Method | Price | Std. error | Error vs BS | z |
|---|---|---|---|---|
| Plain | 10.3993 | 0.0328 | −0.051 | −1.6 |
| Antithetic | 10.4122 | 0.0232 | −0.038 | −1.7 |
| Control | 10.4361 | 0.0126 | −0.015 | −1.2 |

**2 · Variance-reduction factor** (vs. plain, same number of paths):
antithetic **2.0×**, control variate **6.8×** — i.e. the control-variate
estimator reaches the same accuracy with ~7× fewer paths.

**3 · Convergence.** RMSE against the closed-form price (40 independent runs per
$N$) falls along the $1/\sqrt{N}$ line for all three methods; the
variance-reduced curves are parallel but shifted down:

![Monte Carlo convergence](results/01_convergence.png)

**4 · Arithmetic Asian via a geometric control variate.** The arithmetic Asian
has no closed form. Plain MC gives **5.868 ± 0.018**; with the geometric-Asian
control variate the estimate is **5.858 ± 0.0005** — the same price, with the
standard error cut **~36×** (the two payoffs are ~0.999 correlated). The
geometric closed form itself is 5.641.

![Variance reduction](results/02_variance_reduction.png)

**5 · Greeks.** Delta and vega by finite difference with *common random numbers*
match the analytic Black–Scholes values: delta 0.638 (BS 0.637), vega 37.55
(BS 37.52).

---

## Why these choices

- **Closed-form validation first.** Before trusting a simulator on a product
  with no analytic price (the arithmetic Asian), it is checked against
  Black–Scholes where the truth is known. A pricer you cannot validate is a
  pricer you cannot trust.
- **Standard errors everywhere.** Every Monte Carlo number is reported with its
  standard error, so "the MC price differs from BS by 0.05" is read correctly as
  *within noise*, not as a bug.
- **Common random numbers for Greeks.** Differencing prices computed on the
  *same* random draws removes the simulation noise that would otherwise swamp a
  finite-difference sensitivity.

## Limitations

- European/Asian options under constant-volatility GBM only; no stochastic
  volatility, jumps, or early exercise (American options would need
  Longstaff–Schwartz regression).
- Greeks use finite differences; pathwise and likelihood-ratio estimators are
  more efficient and would be the natural next step.
- Single-asset; no correlation/Cholesky machinery for basket options.

---

## Reproduce

```bash
pip install -r requirements.txt
python run.py
```

Outputs land in `results/`: `results.json` (all numbers) and the two figures
above. Runtime is a few seconds.

## Repository layout

```
quant-option-pricer/
├── run.py                 # validation + variance reduction + convergence + Asian + Greeks
├── requirements.txt
├── src/
│   ├── black_scholes.py   # BS price & Greeks; geometric-Asian closed form
│   └── mc.py              # GBM simulation; antithetic & control-variate pricers
└── results/               # generated figures + results.json
```

---

*Built with Python (NumPy, SciPy, matplotlib). The emphasis is on a correct,
self-validating Monte Carlo workflow: closed-form benchmarks, honest standard
errors, and variance reduction whose benefit is measured rather than asserted.*
