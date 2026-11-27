#pragma once
// Generic Monte Carlo engine: model x payoff x variance reduction, parallelised
// with OpenMP. Each thread owns an independent xoshiro stream (jump()), so results
// are reproducible for a fixed seed and thread count.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "rng.hpp"

namespace mc {

struct MCConfig {
    std::int64_t n_paths = 100000;
    bool antithetic = false;
    std::uint64_t seed = 12345;
    int n_threads = 0;          // 0 -> OpenMP default
};

struct MCResult {
    double price = 0.0;
    double std_error = 0.0;
    double cv_beta = 0.0;        // control-variate coefficient (0 if unused)
    double corr_cv = 0.0;        // correlation between payoff and control
    std::int64_t n_paths = 0;
    double seconds = 0.0;
};

// A control variate must expose pv(path, times, r) and a known expectation `mean`.
struct NoControl {
    static constexpr bool active = false;
    double mean = 0.0;
    double pv(const std::vector<double>&, const std::vector<double>&, double) const { return 0.0; }
};

template <class Payoff>
struct Control {
    static constexpr bool active = true;
    Payoff payoff;
    double mean;   // E[payoff.pv]  (known analytically)
    double pv(const std::vector<double>& p, const std::vector<double>& t, double r) const { return payoff.pv(p, t, r); }
};

inline std::vector<double> diffs(const std::vector<double>& times) {
    std::vector<double> d(times.size() - 1);
    for (std::size_t i = 0; i + 1 < times.size(); ++i) d[i] = times[i + 1] - times[i];
    return d;
}

template <class Model, class Payoff, class CV = NoControl>
MCResult simulate(const Model& model, const Payoff& payoff, const std::vector<double>& times,
                  const MCConfig& cfg, const CV& cv = CV{}) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<double> dts = diffs(times);
    const int n_steps = static_cast<int>(dts.size());
    const int nz = model.normals_per_step() * n_steps, nu = model.uniforms_per_step() * n_steps;
    const double r = model.r;

    // Number of independent samples (an antithetic pair counts as one sample).
    const std::int64_t n_samples = cfg.antithetic ? (cfg.n_paths + 1) / 2 : cfg.n_paths;

    double sY = 0, sY2 = 0, sC = 0, sC2 = 0, sYC = 0;
#ifdef _OPENMP
    if (cfg.n_threads > 0) omp_set_num_threads(cfg.n_threads);
#endif
#pragma omp parallel reduction(+ : sY, sY2, sC, sC2, sYC)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num(); nth = omp_get_num_threads();
#endif
        Xoshiro256 rng(cfg.seed);
        for (int j = 0; j < tid; ++j) rng.jump();

        std::vector<double> Z(std::max(nz, 1)), U(std::max(nu, 1)), path(n_steps + 1);
        const std::int64_t lo = n_samples * tid / nth, hi = n_samples * (tid + 1) / nth;
        for (std::int64_t s = lo; s < hi; ++s) {
            for (int i = 0; i < nz; ++i) Z[i] = rng.normal();
            for (int i = 0; i < nu; ++i) U[i] = rng.uniform();
            model.build(dts, Z.data(), U.data(), +1.0, path);
            double y = payoff.pv(path, times, r), c = 0.0;
            if constexpr (CV::active) c = cv.pv(path, times, r);
            if (cfg.antithetic) {
                model.build(dts, Z.data(), U.data(), -1.0, path);
                y = 0.5 * (y + payoff.pv(path, times, r));
                if constexpr (CV::active) c = 0.5 * (c + cv.pv(path, times, r));
            }
            sY += y; sY2 += y * y;
            if constexpr (CV::active) { sC += c; sC2 += c * c; sYC += y * c; }
        }
    }

    MCResult res;
    res.n_paths = cfg.n_paths;
    const double n = static_cast<double>(n_samples);
    const double mY = sY / n, varY = (sY2 / n - mY * mY) * n / (n - 1);
    if constexpr (CV::active) {
        const double mC = sC / n;
        const double varC = (sC2 / n - mC * mC) * n / (n - 1);
        const double covYC = (sYC / n - mY * mC) * n / (n - 1);
        const double beta = covYC / varC;
        res.cv_beta = beta;
        res.corr_cv = covYC / std::sqrt(varY * varC);
        res.price = mY - beta * (mC - cv.mean);
        const double varAdj = varY - beta * beta * varC;
        res.std_error = std::sqrt(std::max(varAdj, 0.0) / n);
    } else {
        res.price = mY;
        res.std_error = std::sqrt(varY / n);
    }
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

inline std::vector<double> uniform_grid(double T, int n_steps) {
    std::vector<double> t(n_steps + 1);
    for (int i = 0; i <= n_steps; ++i) t[i] = T * i / n_steps;
    return t;
}

}  // namespace mc
