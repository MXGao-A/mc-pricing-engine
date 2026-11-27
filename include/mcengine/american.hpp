#pragma once
// Longstaff-Schwartz least-squares Monte Carlo for American options (GBM), with
// an out-of-sample re-pricing of the estimated exercise rule, plus a CRR binomial
// tree used as the benchmark.
#include <cmath>
#include <string>
#include <vector>
#include <stdexcept>
#include "models.hpp"
#include "rng.hpp"

namespace mc {

enum class Basis { Laguerre, Power, Hermite };

inline Basis parse_basis(const std::string& s) {
    if (s == "laguerre") return Basis::Laguerre;
    if (s == "power") return Basis::Power;
    if (s == "hermite") return Basis::Hermite;
    throw std::invalid_argument("unknown basis: " + s);
}

// Fill phi[0..deg] with basis functions of x (moneyness S/K).
inline void basis_eval(Basis b, int deg, double x, double* phi) {
    switch (b) {
    case Basis::Laguerre: {   // weighted Laguerre, as in Longstaff & Schwartz (2001)
        const double w = std::exp(-0.5 * x);
        double L0 = 1.0, L1 = 1.0 - x;
        phi[0] = w * L0;
        if (deg >= 1) phi[1] = w * L1;
        for (int k = 2; k <= deg; ++k) {
            const double L2 = ((2.0 * k - 1.0 - x) * L1 - (k - 1.0) * L0) / k;
            phi[k] = w * L2; L0 = L1; L1 = L2;
        }
        break;
    }
    case Basis::Power: {
        double p = 1.0;
        for (int k = 0; k <= deg; ++k) { phi[k] = p; p *= x; }
        break;
    }
    case Basis::Hermite: {    // probabilists' Hermite
        double H0 = 1.0, H1 = x;
        phi[0] = H0;
        if (deg >= 1) phi[1] = H1;
        for (int k = 2; k <= deg; ++k) { const double H2 = x * H1 - (k - 1) * H0; phi[k] = H2; H0 = H1; H1 = H2; }
        break;
    }
    }
}

// Solve (A^T A) beta = A^T y with Gaussian elimination + partial pivoting (small system).
inline std::vector<double> solve_normal_equations(std::vector<double> M, std::vector<double> v, int n) {
    for (int c = 0; c < n; ++c) {
        int piv = c;
        for (int rr = c + 1; rr < n; ++rr) if (std::fabs(M[rr * n + c]) > std::fabs(M[piv * n + c])) piv = rr;
        if (piv != c) { for (int k = 0; k < n; ++k) std::swap(M[c * n + k], M[piv * n + k]); std::swap(v[c], v[piv]); }
        const double d = M[c * n + c];
        if (std::fabs(d) < 1e-14) continue;
        for (int rr = c + 1; rr < n; ++rr) {
            const double f = M[rr * n + c] / d;
            for (int k = c; k < n; ++k) M[rr * n + k] -= f * M[c * n + k];
            v[rr] -= f * v[c];
        }
    }
    std::vector<double> beta(n, 0.0);
    for (int c = n - 1; c >= 0; --c) {
        double s = v[c];
        for (int k = c + 1; k < n; ++k) s -= M[c * n + k] * beta[k];
        beta[c] = (std::fabs(M[c * n + c]) < 1e-14) ? 0.0 : s / M[c * n + c];
    }
    return beta;
}

struct LSMResult {
    double price_in_sample, se_in_sample;
    double price_out_of_sample, se_out_of_sample;   // exercise rule applied to fresh paths (low-biased)
    double seconds;
};

inline double exercise_value(double S, double K, bool call) { return call ? std::max(S - K, 0.0) : std::max(K - S, 0.0); }

inline LSMResult lsm_american(const GBM& m, double K, bool call, double T, int n_steps,
                              std::int64_t n_paths, Basis basis, int degree, std::uint64_t seed,
                              bool antithetic = true) {
    const auto t0 = std::chrono::steady_clock::now();
    const double dt = T / n_steps, disc = std::exp(-m.r * dt);
    const int nb = degree + 1;
    std::vector<double> dts(n_steps, dt), Z(n_steps), path(n_steps + 1);

    auto gen_paths = [&](std::uint64_t sd, std::vector<double>& S) {
        Xoshiro256 rng(sd);
        S.assign(static_cast<std::size_t>(n_paths) * (n_steps + 1), 0.0);
        for (std::int64_t p = 0; p < n_paths; ++p) {
            double sign = 1.0;
            if (antithetic && (p % 2 == 1)) sign = -1.0;
            else for (int i = 0; i < n_steps; ++i) Z[i] = rng.normal();
            m.build(dts, Z.data(), nullptr, sign, path);
            for (int i = 0; i <= n_steps; ++i) S[p * (n_steps + 1) + i] = path[i];
        }
    };

    // ---- in-sample: backward induction with regression on ITM paths
    std::vector<double> S; gen_paths(seed, S);
    std::vector<double> cash(n_paths); std::vector<int> ex_time(n_paths, n_steps);
    for (std::int64_t p = 0; p < n_paths; ++p) cash[p] = exercise_value(S[p * (n_steps + 1) + n_steps], K, call);
    std::vector<std::vector<double>> coef(n_steps);   // coef[t] for t = 1..n_steps-1
    std::vector<double> phi(nb), M(nb * nb), v(nb);
    for (int t = n_steps - 1; t >= 1; --t) {
        std::fill(M.begin(), M.end(), 0.0); std::fill(v.begin(), v.end(), 0.0);
        std::int64_t n_itm = 0;
        for (std::int64_t p = 0; p < n_paths; ++p) {
            const double Sp = S[p * (n_steps + 1) + t];
            if (exercise_value(Sp, K, call) <= 0.0) continue;
            ++n_itm;
            const double y = cash[p] * std::pow(disc, ex_time[p] - t);
            basis_eval(basis, degree, Sp / K, phi.data());
            for (int i = 0; i < nb; ++i) { v[i] += phi[i] * y; for (int j = 0; j < nb; ++j) M[i * nb + j] += phi[i] * phi[j]; }
        }
        if (n_itm < 2 * nb) { coef[t] = std::vector<double>(nb, 0.0); continue; }
        coef[t] = solve_normal_equations(M, v, nb);
        for (std::int64_t p = 0; p < n_paths; ++p) {
            const double Sp = S[p * (n_steps + 1) + t];
            const double ev = exercise_value(Sp, K, call);
            if (ev <= 0.0) continue;
            basis_eval(basis, degree, Sp / K, phi.data());
            double cont = 0.0; for (int i = 0; i < nb; ++i) cont += coef[t][i] * phi[i];
            if (ev > cont) { cash[p] = ev; ex_time[p] = t; }
        }
    }
    double s1 = 0, s2 = 0;
    for (std::int64_t p = 0; p < n_paths; ++p) { const double x = cash[p] * std::pow(disc, ex_time[p]); s1 += x; s2 += x * x; }
    const double n = static_cast<double>(n_paths);
    LSMResult res;
    res.price_in_sample = s1 / n;
    res.se_in_sample = std::sqrt((s2 / n - res.price_in_sample * res.price_in_sample) / (n - 1));

    // ---- out-of-sample: apply the stored exercise rule to an independent path set
    gen_paths(seed + 7919, S);
    s1 = s2 = 0;
    for (std::int64_t p = 0; p < n_paths; ++p) {
        double x = 0.0;
        for (int t = 1; t <= n_steps; ++t) {
            const double Sp = S[p * (n_steps + 1) + t];
            const double ev = exercise_value(Sp, K, call);
            if (t == n_steps) { x = ev * std::pow(disc, t); break; }
            if (ev <= 0.0) continue;
            basis_eval(basis, degree, Sp / K, phi.data());
            double cont = 0.0; for (int i = 0; i < nb; ++i) cont += coef[t][i] * phi[i];
            if (ev > cont) { x = ev * std::pow(disc, t); break; }
        }
        s1 += x; s2 += x * x;
    }
    res.price_out_of_sample = s1 / n;
    res.se_out_of_sample = std::sqrt((s2 / n - res.price_out_of_sample * res.price_out_of_sample) / (n - 1));
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// Cox-Ross-Rubinstein binomial tree (American or European).
// exercise_every = 1 -> American; exercise_every = k -> Bermudan with exercise at every k-th step.
inline double crr_binomial(double S0, double K, double r, double q, double sigma, double T, int n, bool call, bool american,
                           int exercise_every = 1) {
    const double dt = T / n, u = std::exp(sigma * std::sqrt(dt)), d = 1.0 / u;
    const double p = (std::exp((r - q) * dt) - d) / (u - d), disc = std::exp(-r * dt);
    std::vector<double> V(n + 1);
    for (int j = 0; j <= n; ++j) V[j] = exercise_value(S0 * std::pow(u, j) * std::pow(d, n - j), K, call);
    for (int i = n - 1; i >= 0; --i) {
        const bool can_exercise = american && (i % exercise_every == 0);
        for (int j = 0; j <= i; ++j) {
            double cont = disc * (p * V[j + 1] + (1 - p) * V[j]);
            if (can_exercise) cont = std::max(cont, exercise_value(S0 * std::pow(u, j) * std::pow(d, i - j), K, call));
            V[j] = cont;
        }
    }
    return V[0];
}

}  // namespace mc
