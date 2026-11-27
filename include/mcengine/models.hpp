#pragma once
// Asset-price dynamics. Each model exposes how many random draws it needs per
// step and builds a discretised path from those draws, so the engine can reuse
// the same draws for antithetic pairs and common-random-number Greeks.
#include <cmath>
#include <vector>
#include "analytic.hpp"

namespace mc {

// exp over a contiguous buffer; defined in src/vecmath.cpp, which is compiled
// with -ffast-math so GCC emits the SIMD libmvec exp. Everything else keeps strict IEEE semantics.
void vec_exp(double* x, std::size_t n);

struct GBM {
    double S0, r, q, sigma;

    int normals_per_step() const { return 1; }
    int uniforms_per_step() const { return 0; }

    // dts[i] = t_{i+1} - t_i ; path[0] = S0, path[i+1] = S_{t_{i+1}}
    void build(const std::vector<double>& dts, const double* Z, const double* /*U*/, double sign,
               std::vector<double>& path) const {
        const double drift = r - q - 0.5 * sigma * sigma;
        double x = std::log(S0);
        path[0] = x;
        for (std::size_t i = 0; i < dts.size(); ++i) {       // log-path (cheap, sequential)
            x += drift * dts[i] + sigma * std::sqrt(dts[i]) * sign * Z[i];
            path[i + 1] = x;
        }
        vec_exp(path.data(), path.size());
    }
};

struct Heston {
    enum class Scheme { EulerFullTruncation, QE };
    double S0, r, q;
    analytic::HestonParams p;
    Scheme scheme = Scheme::QE;
    bool martingale_correction = true;

    int normals_per_step() const { return 2; }
    int uniforms_per_step() const { return 1; }

    void build(const std::vector<double>& dts, const double* Z, const double* U, double sign,
               std::vector<double>& path) const {
        path[0] = S0;
        double x = std::log(S0), v = p.v0;
        const double rho = p.rho, sig = p.sigma, kap = p.kappa, th = p.theta;
        const double rho_c = std::sqrt(1.0 - rho * rho);
        for (std::size_t i = 0; i < dts.size(); ++i) {
            const double dt = dts[i];
            const double zv = sign * Z[2 * i], zs_ind = sign * Z[2 * i + 1];
            const double u = (sign > 0) ? U[i] : 1.0 - U[i];
            if (scheme == Scheme::EulerFullTruncation) {
                const double vp = std::max(v, 0.0);
                const double zs = rho * zv + rho_c * zs_ind;
                x += (r - q - 0.5 * vp) * dt + std::sqrt(vp * dt) * zs;
                v = v + kap * (th - vp) * dt + sig * std::sqrt(vp * dt) * zv;
            } else {
                // Andersen (2008) Quadratic-Exponential scheme, gamma1 = gamma2 = 1/2.
                const double e = std::exp(-kap * dt);
                const double m = th + (v - th) * e;
                const double s2 = v * sig * sig * e * (1 - e) / kap + th * sig * sig * (1 - e) * (1 - e) / (2 * kap);
                const double psi = s2 / (m * m);
                const double g1 = 0.5, g2 = 0.5;
                const double K1 = g1 * dt * (kap * rho / sig - 0.5) - rho / sig;
                const double K2 = g2 * dt * (kap * rho / sig - 0.5) + rho / sig;
                const double K3 = g1 * dt * (1 - rho * rho);
                const double K4 = g2 * dt * (1 - rho * rho);
                const double A = K2 + 0.5 * K4;
                double K0 = -rho * kap * th * dt / sig;     // plain drift term
                double v_next;
                if (psi <= 1.5) {
                    const double b2 = 2.0 / psi - 1.0 + std::sqrt(2.0 / psi) * std::sqrt(2.0 / psi - 1.0);
                    const double a = m / (1.0 + b2);
                    const double bz = std::sqrt(b2) + zv;
                    v_next = a * bz * bz;
                    if (martingale_correction && 1.0 - 2.0 * A * a > 0.0)   // Andersen (2008) K0*
                        K0 = -A * b2 * a / (1.0 - 2.0 * A * a) + 0.5 * std::log(1.0 - 2.0 * A * a) - (K1 + 0.5 * K3) * v;
                } else {
                    const double pp = (psi - 1.0) / (psi + 1.0);
                    const double beta = (1.0 - pp) / m;
                    v_next = (u <= pp) ? 0.0 : std::log((1.0 - pp) / (1.0 - u)) / beta;
                    if (martingale_correction && A < beta)
                        K0 = -std::log(pp + beta * (1.0 - pp) / (beta - A)) - (K1 + 0.5 * K3) * v;
                }
                x += (r - q) * dt + K0 + K1 * v + K2 * v_next + std::sqrt(K3 * v + K4 * v_next) * zs_ind;
                v = v_next;
            }
            path[i + 1] = std::exp(x);
        }
    }
};

}  // namespace mc
