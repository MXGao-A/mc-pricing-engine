#pragma once
// Closed-form and semi-analytic benchmarks used to validate the Monte Carlo engine.
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

namespace mc::analytic {

inline double norm_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
inline double norm_pdf(double x) { return std::exp(-0.5 * x * x) / std::sqrt(2.0 * M_PI); }

// ---------------------------------------------------------------- Black-Scholes
inline double bs_price(double S, double K, double r, double q, double sigma, double T, bool call) {
    if (T <= 0.0) return call ? std::max(S - K, 0.0) : std::max(K - S, 0.0);
    const double sq = sigma * std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq;
    const double d2 = d1 - sq;
    if (call) return S * std::exp(-q * T) * norm_cdf(d1) - K * std::exp(-r * T) * norm_cdf(d2);
    return K * std::exp(-r * T) * norm_cdf(-d2) - S * std::exp(-q * T) * norm_cdf(-d1);
}

inline double bs_delta(double S, double K, double r, double q, double sigma, double T, bool call) {
    const double sq = sigma * std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq;
    return call ? std::exp(-q * T) * norm_cdf(d1) : -std::exp(-q * T) * norm_cdf(-d1);
}

inline double bs_vega(double S, double K, double r, double q, double sigma, double T) {
    const double sq = sigma * std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq;
    return S * std::exp(-q * T) * norm_pdf(d1) * std::sqrt(T);
}

// Cash-or-nothing digital call paying 1 if S_T > K.
inline double digital_call_price(double S, double K, double r, double q, double sigma, double T) {
    const double sq = sigma * std::sqrt(T);
    const double d2 = (std::log(S / K) + (r - q - 0.5 * sigma * sigma) * T) / sq;
    return std::exp(-r * T) * norm_cdf(d2);
}
inline double digital_call_delta(double S, double K, double r, double q, double sigma, double T) {
    const double sq = sigma * std::sqrt(T);
    const double d2 = (std::log(S / K) + (r - q - 0.5 * sigma * sigma) * T) / sq;
    return std::exp(-r * T) * norm_pdf(d2) / (S * sq);
}

// ------------------------------------------------ Discrete geometric-average Asian
// Averaging over n equally spaced fixings t_i = i*T/n, i = 1..n (Kemna-Vorst).
inline double geometric_asian_call(double S, double K, double r, double q, double sigma, double T, int n) {
    const double dt = T / n;
    const double T_bar = dt * (n + 1) / 2.0;                           // mean fixing time
    const double var_G = sigma * sigma * dt * (n + 1) * (2.0 * n + 1) / (6.0 * n);
    const double mu_G = std::log(S) + (r - q - 0.5 * sigma * sigma) * T_bar;
    const double sd = std::sqrt(var_G);
    const double d1 = (mu_G - std::log(K) + var_G) / sd;
    const double d2 = d1 - sd;
    return std::exp(-r * T) * (std::exp(mu_G + 0.5 * var_G) * norm_cdf(d1) - K * norm_cdf(d2));
}

// ------------------------------------------------------------------ Barrier (RR)
// Reiner-Rubinstein continuous-monitoring barrier prices. For discrete monitoring
// with step dt, apply the Broadie-Glasserman-Kou shift H -> H*exp(±0.5826*sigma*sqrt(dt)).
enum class Barrier { DownOut, DownIn, UpOut, UpIn };

inline double barrier_price(double S, double K, double H, double r, double q, double sigma, double T,
                            bool call, Barrier type, double rebate = 0.0) {
    const double b = r - q;
    const double sq = sigma * std::sqrt(T);
    const double mu = (b - 0.5 * sigma * sigma) / (sigma * sigma);
    const double lambda = std::sqrt(mu * mu + 2.0 * r / (sigma * sigma));
    const double x1 = std::log(S / K) / sq + (1 + mu) * sq;
    const double x2 = std::log(S / H) / sq + (1 + mu) * sq;
    const double y1 = std::log(H * H / (S * K)) / sq + (1 + mu) * sq;
    const double y2 = std::log(H / S) / sq + (1 + mu) * sq;
    const double z = std::log(H / S) / sq + lambda * sq;
    const double phi = call ? 1.0 : -1.0;
    const bool down = (type == Barrier::DownOut || type == Barrier::DownIn);
    const double eta = down ? 1.0 : -1.0;
    const double ebT = std::exp((b - r) * T), erT = std::exp(-r * T);
    const double hs = H / S;

    auto A = [&] { return phi * S * ebT * norm_cdf(phi * x1) - phi * K * erT * norm_cdf(phi * x1 - phi * sq); };
    auto B = [&] { return phi * S * ebT * norm_cdf(phi * x2) - phi * K * erT * norm_cdf(phi * x2 - phi * sq); };
    auto C = [&] { return phi * S * ebT * std::pow(hs, 2 * (mu + 1)) * norm_cdf(eta * y1) - phi * K * erT * std::pow(hs, 2 * mu) * norm_cdf(eta * y1 - eta * sq); };
    auto D = [&] { return phi * S * ebT * std::pow(hs, 2 * (mu + 1)) * norm_cdf(eta * y2) - phi * K * erT * std::pow(hs, 2 * mu) * norm_cdf(eta * y2 - eta * sq); };
    auto E = [&] { return rebate * erT * (norm_cdf(eta * x2 - eta * sq) - std::pow(hs, 2 * mu) * norm_cdf(eta * y2 - eta * sq)); };
    auto F = [&] { return rebate * (std::pow(hs, mu + lambda) * norm_cdf(eta * z) + std::pow(hs, mu - lambda) * norm_cdf(eta * z - 2 * eta * lambda * sq)); };

    if (call) {
        if (type == Barrier::DownIn)  return (K > H) ? C() + E() : A() - B() + D() + E();
        if (type == Barrier::UpIn)    return (K > H) ? A() + E() : B() - C() + D() + E();
        if (type == Barrier::DownOut) return (K > H) ? A() - C() + F() : B() - D() + F();
        /* UpOut */                   return (K > H) ? F() : A() - B() + C() - D() + F();
    } else {
        if (type == Barrier::DownIn)  return (K > H) ? B() - C() + D() + E() : A() + E();
        if (type == Barrier::UpIn)    return (K > H) ? A() - B() + D() + E() : C() + E();
        if (type == Barrier::DownOut) return (K > H) ? A() - B() + C() - D() + F() : F();
        /* UpOut */                   return (K > H) ? B() - D() + F() : A() - C() + F();
    }
}

// --------------------------------------------------------------------- Heston
struct HestonParams { double v0, kappa, theta, sigma, rho; };

// Characteristic function of log(S_T/F) under Heston (Albrecher et al. 2007 "little trap" form).
inline std::complex<double> heston_cf(std::complex<double> u, double T, const HestonParams& p) {
    using C = std::complex<double>;
    const C i(0.0, 1.0);
    const double a = p.kappa * p.theta, s2 = p.sigma * p.sigma;
    const C xi = p.kappa - p.rho * p.sigma * i * u;
    const C d = std::sqrt(xi * xi + s2 * (u * u + i * u));
    const C g2 = (xi - d) / (xi + d);
    const C e = std::exp(-d * T);
    const C Cc = a / s2 * ((xi - d) * T - 2.0 * std::log((1.0 - g2 * e) / (1.0 - g2)));
    const C Dd = (xi - d) / s2 * (1.0 - e) / (1.0 - g2 * e);
    return std::exp(Cc + Dd * p.v0);
}

// Lewis (2001) single-integral representation of the European call price.
// Composite 8-point Gauss-Legendre on panels of width `h`; integration stops once
// five consecutive panels contribute less than `tol` (the integrand decays
// exponentially in u, faster for long maturities / high variance).
inline double heston_call(double S, double K, double r, double q, double T, const HestonParams& p,
                          double h = 0.25, double tol = 1e-13, double u_cap = 5000.0) {
    static const double gl_x[] = {-0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
                                  0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
    static const double gl_w[] = {0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
                                  0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
    const double F = S * std::exp((r - q) * T);
    const double k = std::log(F / K);
    const std::complex<double> i(0.0, 1.0);
    double integral = 0.0;
    int quiet = 0;
    for (double a = 0.0; a < u_cap && quiet < 5; a += h) {
        const double b = a + h;
        double panel = 0.0;
        for (int j = 0; j < 8; ++j) {
            const double u = 0.5 * h * gl_x[j] + 0.5 * (a + b);
            const std::complex<double> val = std::exp(i * u * k) * heston_cf(u - 0.5 * i, T, p) / (u * u + 0.25);
            panel += 0.5 * h * gl_w[j] * val.real();
        }
        integral += panel;
        quiet = (std::fabs(panel) < tol) ? quiet + 1 : 0;
    }
    return std::exp(-r * T) * (F - std::sqrt(F * K) / M_PI * integral);
}

}  // namespace mc::analytic
