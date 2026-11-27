#pragma once
// Monte Carlo sensitivities for GBM European payoffs: pathwise, likelihood-ratio
// and bump-and-revalue (with and without common random numbers). All three are
// computed on the same draws so their variances are directly comparable.
#include <cmath>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "rng.hpp"

namespace mc {

struct GreekEstimate { double value, std_error; };

struct GreekReport {
    GreekEstimate price;
    GreekEstimate delta_pathwise, delta_lr, delta_fd_crn, delta_fd_indep;
    GreekEstimate vega_pathwise, vega_lr, vega_fd_crn;
    std::int64_t n_paths;
};

enum class VanillaType { Call, Put, DigitalCall };

inline GreekReport european_greeks(double S0, double K, double r, double q, double sigma, double T,
                                   VanillaType type, std::int64_t n_paths, double bump_rel, std::uint64_t seed) {
    const double sqT = std::sqrt(T), drift = (r - q - 0.5 * sigma * sigma) * T, df = std::exp(-r * T);
    auto payoff = [&](double ST) {
        switch (type) {
        case VanillaType::Call: return std::max(ST - K, 0.0);
        case VanillaType::Put: return std::max(K - ST, 0.0);
        default: return ST > K ? 1.0 : 0.0;
        }
    };
    const double hS = bump_rel * S0, hV = bump_rel * sigma;
    double s[9] = {0}, s2[9] = {0};   // 0 price,1 dpw,2 dlr,3 dfdc,4 dfdi,5 vpw,6 vlr,7 vfdc
#pragma omp parallel reduction(+ : s[:9], s2[:9])
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        int nth = 1;
#ifdef _OPENMP
        nth = omp_get_num_threads();
#endif
        Xoshiro256 rng(seed);
        for (int j = 0; j < tid; ++j) rng.jump();
        const std::int64_t lo = n_paths * tid / nth, hi = n_paths * (tid + 1) / nth;
        for (std::int64_t p = lo; p < hi; ++p) {
            const double Z = rng.normal(), Z2 = rng.normal();
            const double ST = S0 * std::exp(drift + sigma * sqT * Z);
            const double Y = df * payoff(ST);
            const double ind = (type == VanillaType::Call) ? (ST > K ? 1.0 : 0.0)
                             : (type == VanillaType::Put) ? (ST < K ? -1.0 : 0.0) : 0.0;   // d payoff / d ST
            // pathwise
            const double dpw = df * ind * ST / S0;
            const double dST_dsig = ST * (-sigma * T + sqT * Z);
            const double vpw = df * ind * dST_dsig;
            // likelihood ratio (score of lognormal density)
            const double dlr = Y * Z / (S0 * sigma * sqT);
            const double vlr = Y * ((Z * Z - 1.0) / sigma - Z * sqT);
            // bump & revalue with common random numbers (central differences)
            const double STu = (S0 + hS) * std::exp(drift + sigma * sqT * Z), STd = (S0 - hS) * std::exp(drift + sigma * sqT * Z);
            const double dfdc = df * (payoff(STu) - payoff(STd)) / (2 * hS);
            const double su = sigma + hV, sd = sigma - hV;
            const double STvu = S0 * std::exp((r - q - 0.5 * su * su) * T + su * sqT * Z);
            const double STvd = S0 * std::exp((r - q - 0.5 * sd * sd) * T + sd * sqT * Z);
            const double vfdc = df * (payoff(STvu) - payoff(STvd)) / (2 * hV);
            // bump & revalue with independent draws (what naive code does)
            const double STd_i = (S0 - hS) * std::exp(drift + sigma * sqT * Z2);
            const double dfdi = df * (payoff(STu) - payoff(STd_i)) / (2 * hS);

            const double vals[8] = {Y, dpw, dlr, dfdc, dfdi, vpw, vlr, vfdc};
            for (int k = 0; k < 8; ++k) { s[k] += vals[k]; s2[k] += vals[k] * vals[k]; }
        }
    }
    const double n = static_cast<double>(n_paths);
    auto est = [&](int k) { const double m = s[k] / n; return GreekEstimate{m, std::sqrt(std::max(s2[k] / n - m * m, 0.0) / (n - 1))}; };
    GreekReport g;
    g.price = est(0); g.delta_pathwise = est(1); g.delta_lr = est(2); g.delta_fd_crn = est(3); g.delta_fd_indep = est(4);
    g.vega_pathwise = est(5); g.vega_lr = est(6); g.vega_fd_crn = est(7);
    g.n_paths = n_paths;
    return g;
}

}  // namespace mc
