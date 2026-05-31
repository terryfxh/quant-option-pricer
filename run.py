"""
Monte Carlo option pricer: validation, variance reduction, and convergence.

What this script demonstrates
-----------------------------
1. Risk-neutral Monte Carlo pricing of European options under GBM, validated
   against the closed-form Black-Scholes price (they agree within MC error).
2. Two variance-reduction techniques (antithetic & control variates) and the
   variance-reduction factor each achieves.
3. The 1/sqrt(N) Monte Carlo convergence rate, measured by RMSE over many
   independent runs.
4. An arithmetic-average Asian option (no closed form) priced with a
   geometric-Asian control variate -- a near-exact variance collapse.
5. Pathwise/finite-difference Greeks (delta, vega) vs. the analytic values.

    python run.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.black_scholes import bs_price, bs_greeks, geometric_asian_price
from src.mc import mc_european, mc_asian_arithmetic

RESULTS = Path(__file__).parent / "results"
INK, ACCENT, RED, BLUE = "#16140f", "#15543a", "#9b2226", "#1d4e89"

# --- market / contract parameters -----------------------------------------
S0, K, r, SIGMA, T = 100.0, 100.0, 0.05, 0.20, 1.0


def main():
    RESULTS.mkdir(exist_ok=True)
    out = {"params": {"S0": S0, "K": K, "r": r, "sigma": SIGMA, "T": T}}

    # === 1. Validation: MC vs closed-form Black-Scholes ====================
    N = 200_000
    val = {}
    for option in ("call", "put"):
        bs = bs_price(S0, K, r, SIGMA, T, option=option)
        rows = {}
        for method in ("plain", "antithetic", "control"):
            res = mc_european(S0, K, r, SIGMA, T, N, option=option,
                              method=method, seed=1)
            err = res.price - bs
            rows[method] = {"price": round(res.price, 5),
                            "stderr": round(res.stderr, 5),
                            "error_vs_bs": round(err, 5),
                            "z_score": round(err / res.stderr, 2)}
        val[option] = {"bs_closed_form": round(bs, 5), "mc": rows}
    out["validation"] = val
    print("[validate] call BS =", round(bs_price(S0, K, r, SIGMA, T), 4))
    for m, row in val["call"]["mc"].items():
        print(f"   {m:11s} price={row['price']:.4f}  se={row['stderr']:.4f}  "
              f"err={row['error_vs_bs']:+.4f}  z={row['z_score']:+.2f}")

    # === 2. Variance-reduction factors (European call) =====================
    se = {m: val["call"]["mc"][m]["stderr"] for m in val["call"]["mc"]}
    vrf = {m: round((se["plain"] / se[m]) ** 2, 2) for m in se}
    out["variance_reduction_factor_vs_plain"] = vrf
    print("[vrf] (European call):", vrf)

    # === 3. Convergence: RMSE vs N over many seeds =========================
    bs_call = bs_price(S0, K, r, SIGMA, T, option="call")
    Ns = [1000, 4000, 16000, 64000, 256000]
    M = 40
    rmse = {m: [] for m in ("plain", "antithetic", "control")}
    for n in Ns:
        for m in rmse:
            errs = [mc_european(S0, K, r, SIGMA, T, n, option="call",
                                method=m, seed=s).price - bs_call
                    for s in range(M)]
            rmse[m].append(float(np.sqrt(np.mean(np.square(errs)))))
    out["convergence"] = {"N": Ns, "rmse": {m: [round(v, 5) for v in rmse[m]]
                                            for m in rmse}}
    print("[convergence] RMSE @ N=256k:",
          {m: round(rmse[m][-1], 4) for m in rmse})

    # === 4. Arithmetic Asian with geometric control variate ===============
    n_steps = 50
    asian_plain = mc_asian_arithmetic(S0, K, r, SIGMA, T, n_steps, 200_000,
                                      option="call", control=False, seed=2)
    asian_cv = mc_asian_arithmetic(S0, K, r, SIGMA, T, n_steps, 200_000,
                                   option="call", control=True, seed=2)
    geo_exact = geometric_asian_price(S0, K, r, SIGMA, T, n_steps, "call")
    out["asian_call"] = {
        "n_steps": n_steps,
        "geometric_closed_form": round(geo_exact, 5),
        "arithmetic_mc_plain": {"price": round(asian_plain.price, 5),
                                "stderr": round(asian_plain.stderr, 5)},
        "arithmetic_mc_control": {"price": round(asian_cv.price, 5),
                                  "stderr": round(asian_cv.stderr, 5)},
        "stderr_reduction_x": round(asian_plain.stderr / asian_cv.stderr, 1),
    }
    print(f"[asian] arith plain  = {asian_plain.price:.4f} (se {asian_plain.stderr:.4f})")
    print(f"[asian] arith control= {asian_cv.price:.4f} (se {asian_cv.stderr:.4f})  "
          f"se reduced {asian_plain.stderr/asian_cv.stderr:.0f}x")

    # === 5. Greeks: finite difference (common random numbers) vs analytic ==
    greeks = _greeks_check()
    out["greeks_call"] = greeks
    print("[greeks] delta MC/BS =", greeks["delta"]["mc"], "/", greeks["delta"]["bs"])

    (RESULTS / "results.json").write_text(json.dumps(out, indent=2))

    # === figures ===========================================================
    _plot_convergence(Ns, rmse)
    _plot_variance_reduction(val, out["asian_call"])
    print(f"[done] wrote results + figures to {RESULTS}")


def _greeks_check(N=400_000):
    """Delta & vega by finite difference with common random numbers."""
    hS, hV = 0.5, 0.005
    z = np.random.default_rng(5).standard_normal(N)

    def price(S, sigma):
        ST = S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)
        return np.exp(-r * T) * np.maximum(ST - K, 0.0).mean()

    delta = (price(S0 + hS, SIGMA) - price(S0 - hS, SIGMA)) / (2 * hS)
    vega = (price(S0, SIGMA + hV) - price(S0, SIGMA - hV)) / (2 * hV)
    bs = bs_greeks(S0, K, r, SIGMA, T, option="call")
    return {"delta": {"mc": round(float(delta), 4), "bs": round(bs["delta"], 4)},
            "vega": {"mc": round(float(vega), 4), "bs": round(bs["vega"], 4)}}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=9)


def _plot_convergence(Ns, rmse):
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    colors = {"plain": INK, "antithetic": BLUE, "control": ACCENT}
    for m, c in colors.items():
        ax.loglog(Ns, rmse[m], "o-", color=c, lw=1.4, ms=5, label=m)
    ref = rmse["plain"][0] * np.sqrt(Ns[0]) / np.sqrt(Ns)
    ax.loglog(Ns, ref, "--", color=RED, lw=1, label=r"$\propto 1/\sqrt{N}$")
    ax.set_xlabel("number of paths  N", fontsize=10)
    ax.set_ylabel("RMSE vs Black-Scholes  (40 runs)", fontsize=10)
    ax.set_title("Monte Carlo convergence & variance reduction (European call)",
                 fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout(); fig.savefig(RESULTS / "01_convergence.png", dpi=130); plt.close(fig)


def _plot_variance_reduction(val, asian):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.2))
    methods = ["plain", "antithetic", "control"]
    ses = [val["call"]["mc"][m]["stderr"] for m in methods]
    ax1.bar(methods, ses, color=[INK, BLUE, ACCENT], width=0.6)
    ax1.set_ylabel("standard error", fontsize=10)
    ax1.set_title("European call: MC standard error by method\n(same N)",
                  fontsize=10, color=INK)
    _style(ax1)

    a = asian
    labels = ["plain", "control\n(geometric)"]
    ses2 = [a["arithmetic_mc_plain"]["stderr"], a["arithmetic_mc_control"]["stderr"]]
    ax2.bar(labels, ses2, color=[INK, ACCENT], width=0.5)
    ax2.set_ylabel("standard error", fontsize=10)
    ax2.set_title(f"Arithmetic Asian call\nstd error cut {a['stderr_reduction_x']:.0f}x",
                  fontsize=10, color=INK)
    _style(ax2)
    fig.tight_layout(); fig.savefig(RESULTS / "02_variance_reduction.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
