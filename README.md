<h1 align="center">mc-pricing-engine</h1>

<p align="center"><b>A header-only C++17 Monte Carlo engine for exotic derivatives — Heston QE, Longstaff–Schwartz, pathwise / likelihood-ratio Greeks — with OpenMP and a pybind11 interface.</b></p>

<p align="center">
  <a href="https://github.com/MXGao-A/mc-pricing-engine/actions/workflows/tests.yml"><img src="https://github.com/MXGao-A/mc-pricing-engine/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C" alt="C++17">
  <img src="https://img.shields.io/badge/OpenMP-parallel-informational" alt="OpenMP">
  <img src="https://img.shields.io/badge/python-pybind11-blue" alt="pybind11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="license">
</p>

<p align="center"><img src="figures/convergence.png" width="680" alt="Standard error against number of paths for plain Monte Carlo and four variance-reduction schemes"></p>

Every pricer is checked against an independent closed form or tree, and every number in this README comes from
`bench/run_benchmarks.py` (stored in [`bench/results.json`](bench/results.json)). The test suite (`pytest tests/`)
re-checks each pricer against its analytic benchmark.

## At a glance

| | |
|---|---|
| Accuracy | European, geometric Asian, Heston and barrier prices within 0.1% of closed form (≤ 1.3 standard errors) at 1M paths |
| Variance reduction | geometric-Asian control variate cuts the arithmetic-Asian standard error **36×** (variance 1,335×) |
| Heston | Andersen QE scheme: within 0.1% from 12 steps/year; full-truncation Euler needs ~100 |
| American | Longstaff–Schwartz put within 0.06% of a 5,000-step Bermudan tree, with in- and out-of-sample estimates |
| Greeks | likelihood-ratio delta on a digital has 11× lower variance than bump-and-revalue with common random numbers |
| Speed | 5.6M paths/s for a 50-step Asian on 2 cores, 8.4× faster than vectorised NumPy |

Benchmark machine: 2 vCPU (x86-64, AVX2), GCC 13, Python 3.13. Timings vary with load; prices and standard errors
are deterministic for a given seed and thread count.

## What it does

| Component | Implementation |
|---|---|
| Dynamics | GBM; Heston with **Andersen (2008) QE scheme** (+ martingale correction) and Euler full-truncation |
| Payoffs | European, cash-or-nothing digital, arithmetic / geometric Asian, discretely-monitored barrier (up/down, in/out), **autocallable** (memory coupon, continuous knock-in) |
| Variance reduction | Antithetic variates; control variates with regression-estimated β (geometric-Asian, vanilla, discounted underlying) |
| American | **Longstaff-Schwartz LSM** (Laguerre / power / Hermite bases) with out-of-sample re-pricing of the exercise rule; CRR binomial (American & Bermudan) benchmark |
| Greeks | Pathwise, likelihood-ratio, bump-and-revalue with and without common random numbers — all on identical draws |
| Analytic benchmarks | Black-Scholes, Kemna-Vorst geometric Asian, Reiner-Rubinstein barrier (+ Broadie-Glasserman-Kou correction), Heston via Lewis (2001) single integral (cross-checked against a Gatheral P1/P2 implementation to 1e-9) |
| RNG | xoshiro256** with `jump()` for independent per-thread streams; **Marsaglia-Tsang ziggurat** normals (3.7 ns/draw vs 16.4 ns for Box-Muller) |
| Performance | OpenMP over paths, reproducible for fixed (seed, thread count); exp over the log-path vectorised through libmvec |

## Results

### Accuracy vs. closed form (1M paths, antithetic)

| Instrument | MC price ± SE | Benchmark | Rel. error |
|---|---|---|---|
| European call (BS) | 9.8233 ± 0.0104 | 9.8263 | 0.03% |
| Geometric Asian call, 50 fixings (Kemna-Vorst) | 5.3519 ± 0.0055 | 5.3495 | 0.05% |
| Heston ATM call, QE, 52 steps (Lewis integral) | 9.3208 ± 0.0070 | 9.3295 | 0.09% |
| Down-and-out call, daily monitoring (RR + BGK shift) | 8.3540 ± 0.0115 | 8.3505 | 0.04% |

All within 1.3 standard errors. The continuous-monitoring RR price for the barrier is 8.114 — the BGK correction (H → H·e^{−0.5826σ√Δt}) moves it to 8.3505, matching the discrete MC.

### Variance reduction — arithmetic Asian call (50 fixings, 1M paths)

| Method | SE | SE reduction | Variance reduction | Wall time |
|---|---|---|---|---|
| Plain | 0.00790 | 1× | 1× | 0.24 s |
| Antithetic | 0.00562 | 1.4× | 2.0× | 0.15 s |
| Control variate: vanilla call (ρ = 0.84) | 0.00427 | 1.9× | 3.4× | 0.19 s |
| **Control variate: geometric Asian (ρ = 0.9996)** | **0.000216** | **36.5×** | **1335×** | 0.36 s |
| Antithetic + geometric CV | 0.000224 | 35.3× | 1248× | 0.25 s |

The geometric-Asian control variate gives the precision of ~1.3 billion plain paths from 1 million. On a down-and-out call the vanilla-call control variate (ρ = 0.93) cuts SE by 64% (0.0224 → 0.0081); on a Heston autocallable the discounted-underlying control is weak (ρ = 0.40, SE −8%), which is itself a useful diagnostic: the product's value is dominated by the coupon/knock-in structure, not by terminal spot.

![convergence](figures/convergence.png)

### Heston discretisation: QE vs Euler (2M paths, ATM call, ±2 SE ≈ ±0.008)

| Steps / year | QE bias | Euler (full trunc.) bias |
|---|---|---|
| 4 | −0.023 (0.25%) | +0.478 (5.1%) |
| 12 | +0.003 | +0.114 (1.2%) |
| 26 | +0.003 | +0.039 |
| 52 | +0.006 | +0.020 |
| 104 | −0.002 | +0.004 |
| 252 | +0.004 | +0.005 |

QE is within 0.1% from 12 steps/year; Euler needs ≥100 steps to reach the same accuracy (≈8× more compute).

![heston](figures/heston_bias.png)

### Longstaff-Schwartz American put (S0 = K = 100, σ = 20%, r = 5%, q = 1%, T = 1, 50 exercise dates, 200k paths)

Benchmark: CRR tree with 5000 steps, exercise restricted to the same 50 dates (Bermudan) = **6.3569**; fully American tree = 6.3669.

| Basis (degree) | Out-of-sample LSM | Error vs. Bermudan tree |
|---|---|---|
| Laguerre (3) | 6.3608 ± 0.0167 | +0.06% |
| Power (3) | 6.3616 | +0.07% |
| Hermite (5) | 6.3633 | +0.10% |
| Laguerre (1) | 6.3419 | −0.24% (under-fit) |
| Laguerre (8) | 6.3325 | −0.38% (ill-conditioned normal equations) |

Moneyness sweep (Laguerre 3): S0 ∈ {80, 90, 100, 110, 120} → |error| = 0.19%, 0.09%, 0.06%, 0.07%, 0.39% (deep OTM: few in-the-money paths for the regression). The engine reports both the in-sample (regression paths) and out-of-sample (fresh paths, low-biased) estimates so the bias from using the same paths for rule estimation and valuation is visible.

![lsm](figures/lsm_basis.png)

### Greeks (2M paths, 1% bumps)

| Delta estimator | ATM call (exact 0.6118) | Digital call (exact 0.01888) |
|---|---|---|
| Pathwise | 0.6116 ± 0.00041 | **undefined** (payoff a.e. flat) |
| Likelihood ratio | 0.6106 ± 0.00101 | **0.01886 ± 0.000020** |
| Bump & revalue, common random numbers | 0.6116 ± 0.00040 | 0.01897 ± 0.000066 |
| Bump & revalue, independent draws | 0.6103 ± 0.00713 | 0.01875 ± 0.000237 |

For the digital, likelihood-ratio delta has **11× lower variance than bump-and-revalue with CRN and 145× lower than naive bumping**; for the smooth call payoff pathwise ≈ FD-CRN and both are 300× better than independent bumping, while LR is 6× worse (score-function noise). Vega: pathwise 37.69 ± 0.05 vs exact 37.76.

### Throughput — arithmetic Asian, 1M paths × 50 steps

| Implementation | Time | Speed-up |
|---|---|---|
| NumPy, vectorised & chunked (100k paths/chunk) | 1.51 s | 1× |
| mcengine, 1 thread | 0.343 s | 4.4× |
| mcengine, 2 threads | 0.179 s | **8.4×** |

5.6M paths/s (280M path-steps/s) on 2 cores. Profile of a single-threaded path: ziggurat normals 3.7 ns/draw, vectorised exp 2.4 ns/element, so ~70% of the time is random-number generation.

## Layout

```
include/mcengine/
  rng.hpp        xoshiro256** + jump(), ziggurat normal sampler
  models.hpp     GBM, Heston (QE / Euler) path builders
  payoffs.hpp    European, Digital, Asian, Barrier, Autocallable
  engine.hpp     simulate(model, payoff, grid, config, control_variate) — OpenMP
  american.hpp   Longstaff-Schwartz LSM, CRR binomial tree
  greeks.hpp     pathwise / LR / FD estimators on common draws
  analytic.hpp   BS, Kemna-Vorst, Reiner-Rubinstein, Heston (Lewis)
src/bindings.cpp pybind11 module;  src/vecmath.cpp fast-math exp
bench/           run_benchmarks.py -> results.json + figures/
tests/           pytest regression tests (12 tests, ~2 s)
```

## Build & run

```bash
pip install -r requirements.txt
./build.sh                      # g++ -O3 -march=native -fopenmp
python -m pytest -q tests/
python bench/run_benchmarks.py  # ~2 min on 2 cores
```

```python
import sys; sys.path.append("python")
import mcengine as mc
hes = mc.Heston(S0=100, r=0.05, q=0.01, v0=0.04, kappa=1.5, theta=0.04, sigma=0.5, rho=-0.7)
grid = mc.uniform_grid(T=3.0, n_steps=156)
ac = mc.Autocallable(S0=100, notional=100, coupon=0.02, autocall_barrier=1.0,
                     coupon_barrier=0.7, ki_barrier=0.6, obs=[13*i for i in range(1, 13)])
mc.price(hes, ac, grid, n_paths=400_000, antithetic=True, control="underlying")
# MCResult(price=99.10, se=0.017, t=1.8s)
```

## Design notes (the things worth discussing)

* **Why QE rather than Euler for Heston?** Euler on the CIR variance needs truncation at zero and has O(Δt) weak bias that is large when the Feller condition is violated (here 2κθ = 0.12 < σ² = 0.25). QE samples the variance from a moment-matched quadratic (ψ ≤ 1.5) or exponential (ψ > 1.5) distribution, so the variance stays exact in distribution and the bias comes only from the log-spot step. The data above show it: 4 steps/year with QE beats 52 steps/year with Euler.
* **Control-variate β is estimated from the same sample.** This introduces an O(1/N) bias that is negligible at 1M paths; a pilot run would remove it at the cost of complexity. The reported SE uses the regression-adjusted variance.
* **LSM in-sample vs out-of-sample.** Using the regression paths to value the option produces an upward (foresight) bias; applying the rule to fresh paths gives a valid lower bound. Both are reported. The Bermudan tree, not the American one, is the right benchmark for a 50-date exercise schedule.
* **Pathwise fails for discontinuous payoffs** (digital, barrier): the derivative of the indicator is zero almost everywhere. Likelihood-ratio moves the derivative onto the density, works for any payoff, but its variance grows like 1/(σ²T) — fine here, bad for short maturities.
* **Reproducibility under threading.** Each thread jumps the xoshiro state by 2^128 and owns a fixed slice of paths, so a (seed, n_threads) pair always reproduces the same price.

## Status and limitations

- Linux / GCC build script only (`build.sh`); no CMake or wheel packaging yet.
- The control-variate coefficient is estimated on the same paths (O(1/N) bias, negligible at 1M paths).
- Single-asset models only; no local-volatility or jump models, no quasi-Monte Carlo.

## References

- L. Andersen, *Simple and efficient simulation of the Heston stochastic volatility model*, J. Computational Finance (2008)
- F. Longstaff and E. Schwartz, *Valuing American options by simulation*, Review of Financial Studies (2001)
- P. Glasserman, *Monte Carlo Methods in Financial Engineering*, Springer (2003)
- M. Broadie, P. Glasserman and S. Kou, *A continuity correction for discrete barrier options*, Mathematical Finance (1997)
- A. Lewis, *Option Valuation under Stochastic Volatility* (2000); G. Marsaglia and W. Tsang, *The ziggurat method* (2000)

Built in November 2026 with Claude (Anthropic) as a coding assistant.

## License

MIT © Mingxian Gao
