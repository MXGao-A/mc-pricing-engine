// pybind11 bindings for the mcengine library.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <variant>
#include "mcengine/analytic.hpp"
#include "mcengine/models.hpp"
#include "mcengine/payoffs.hpp"
#include "mcengine/engine.hpp"
#include "mcengine/american.hpp"
#include "mcengine/greeks.hpp"

namespace py = pybind11;
using namespace mc;

using ModelV = std::variant<GBM, Heston>;
using PayoffV = std::variant<European, DigitalCall, ArithmeticAsian, GeometricAsianCall, BarrierOption, Autocallable>;

struct DiscountedTerminal {
    double pv(const std::vector<double>& p, const std::vector<double>& t, double r) const { return std::exp(-r * t.back()) * p.back(); }
};

template <class P> double strike_of(const P& p) { return p.K; }
inline double strike_of(const Autocallable& p) { return p.S0; }
template <class P> bool call_of(const P& p) { return p.call; }
inline bool call_of(const DigitalCall&) { return true; }
inline bool call_of(const GeometricAsianCall&) { return true; }
inline bool call_of(const Autocallable&) { return true; }

template <class M, class P>
MCResult run(const M& model, const P& payoff, const std::vector<double>& times, const MCConfig& cfg, const std::string& control) {
    const double T = times.back();
    if (control == "none") return simulate(model, payoff, times, cfg);
    if (control == "underlying") {
        Control<DiscountedTerminal> cv{DiscountedTerminal{}, model.S0 * std::exp(-model.q * T)};
        return simulate(model, payoff, times, cfg, cv);
    }
    if (control == "european") {
        const double K = strike_of(payoff); const bool call = call_of(payoff);
        double mean;
        if constexpr (std::is_same_v<M, GBM>) mean = analytic::bs_price(model.S0, K, model.r, model.q, model.sigma, T, call);
        else {
            const double c = analytic::heston_call(model.S0, K, model.r, model.q, T, model.p);
            mean = call ? c : c - model.S0 * std::exp(-model.q * T) + K * std::exp(-model.r * T);
        }
        Control<European> cv{European{K, call}, mean};
        return simulate(model, payoff, times, cfg, cv);
    }
    if (control == "geometric_asian") {
        if constexpr (std::is_same_v<M, GBM>) {
            const double K = strike_of(payoff);
            Control<GeometricAsianCall> cv{GeometricAsianCall{K},
                analytic::geometric_asian_call(model.S0, K, model.r, model.q, model.sigma, T, static_cast<int>(times.size()) - 1)};
            return simulate(model, payoff, times, cfg, cv);
        } else throw std::invalid_argument("geometric_asian control variate requires GBM");
    }
    throw std::invalid_argument("unknown control variate: " + control);
}

static analytic::Barrier parse_barrier(const std::string& s) {
    if (s == "down_out") return analytic::Barrier::DownOut;
    if (s == "down_in") return analytic::Barrier::DownIn;
    if (s == "up_out") return analytic::Barrier::UpOut;
    if (s == "up_in") return analytic::Barrier::UpIn;
    throw std::invalid_argument("barrier type must be down_out/down_in/up_out/up_in");
}

PYBIND11_MODULE(mcengine, m) {
    m.doc() = "High-performance Monte Carlo pricing engine (C++17 / OpenMP)";

    py::class_<GBM>(m, "GBM").def(py::init([](double S0, double r, double q, double sigma) { return GBM{S0, r, q, sigma}; }),
        py::arg("S0"), py::arg("r"), py::arg("q"), py::arg("sigma"))
        .def_readonly("S0", &GBM::S0).def_readonly("sigma", &GBM::sigma);
    py::class_<Heston>(m, "Heston").def(py::init([](double S0, double r, double q, double v0, double kappa, double theta, double sigma, double rho, const std::string& scheme, bool martingale_correction) {
            Heston h{S0, r, q, analytic::HestonParams{v0, kappa, theta, sigma, rho}};
            h.scheme = (scheme == "qe") ? Heston::Scheme::QE : Heston::Scheme::EulerFullTruncation;
            h.martingale_correction = martingale_correction; return h; }),
        py::arg("S0"), py::arg("r"), py::arg("q"), py::arg("v0"), py::arg("kappa"), py::arg("theta"), py::arg("sigma"), py::arg("rho"), py::arg("scheme") = "qe", py::arg("martingale_correction") = true);

    py::class_<European>(m, "European").def(py::init([](double K, bool call) { return European{K, call}; }), py::arg("K"), py::arg("call") = true);
    py::class_<DigitalCall>(m, "DigitalCall").def(py::init([](double K) { return DigitalCall{K}; }), py::arg("K"));
    py::class_<ArithmeticAsian>(m, "ArithmeticAsian").def(py::init([](double K, bool call) { return ArithmeticAsian{K, call}; }), py::arg("K"), py::arg("call") = true);
    py::class_<GeometricAsianCall>(m, "GeometricAsianCall").def(py::init([](double K) { return GeometricAsianCall{K}; }), py::arg("K"));
    py::class_<BarrierOption>(m, "BarrierOption").def(py::init([](double K, double H, bool call, bool up, bool knock_in) { return BarrierOption{K, H, call, up, knock_in}; }),
        py::arg("K"), py::arg("H"), py::arg("call") = true, py::arg("up") = false, py::arg("knock_in") = false);
    py::class_<Autocallable>(m, "Autocallable").def(py::init([](double S0, double notional, double coupon, double autocall_barrier, double coupon_barrier, double ki_barrier, std::vector<int> obs, bool memory, bool continuous_ki) {
            Autocallable a{S0, notional, coupon, autocall_barrier, coupon_barrier, ki_barrier, obs, memory, continuous_ki}; return a; }),
        py::arg("S0"), py::arg("notional"), py::arg("coupon"), py::arg("autocall_barrier"), py::arg("coupon_barrier"), py::arg("ki_barrier"), py::arg("obs"), py::arg("memory") = true, py::arg("continuous_ki") = true);

    py::class_<MCResult>(m, "MCResult")
        .def_readonly("price", &MCResult::price).def_readonly("std_error", &MCResult::std_error)
        .def_readonly("cv_beta", &MCResult::cv_beta).def_readonly("corr_cv", &MCResult::corr_cv)
        .def_readonly("n_paths", &MCResult::n_paths).def_readonly("seconds", &MCResult::seconds)
        .def("__repr__", [](const MCResult& r) { return "MCResult(price=" + std::to_string(r.price) + ", se=" + std::to_string(r.std_error) + ", t=" + std::to_string(r.seconds) + "s)"; });

    m.def("price", [](const ModelV& model, const PayoffV& payoff, const std::vector<double>& times, std::int64_t n_paths, bool antithetic,
                      std::uint64_t seed, int n_threads, const std::string& control) {
            MCConfig cfg; cfg.n_paths = n_paths; cfg.antithetic = antithetic; cfg.seed = seed; cfg.n_threads = n_threads;
            return std::visit([&](const auto& mdl, const auto& pf) { return run(mdl, pf, times, cfg, control); }, model, payoff);
        }, py::arg("model"), py::arg("payoff"), py::arg("times"), py::arg("n_paths") = 100000, py::arg("antithetic") = false,
        py::arg("seed") = 12345, py::arg("n_threads") = 0, py::arg("control") = "none",
        py::call_guard<py::gil_scoped_release>());

    m.def("uniform_grid", &uniform_grid, py::arg("T"), py::arg("n_steps"));

    // analytic benchmarks
    m.def("bs_price", &analytic::bs_price, py::arg("S"), py::arg("K"), py::arg("r"), py::arg("q"), py::arg("sigma"), py::arg("T"), py::arg("call") = true);
    m.def("bs_delta", &analytic::bs_delta, py::arg("S"), py::arg("K"), py::arg("r"), py::arg("q"), py::arg("sigma"), py::arg("T"), py::arg("call") = true);
    m.def("bs_vega", &analytic::bs_vega);
    m.def("digital_call_price", &analytic::digital_call_price);
    m.def("digital_call_delta", &analytic::digital_call_delta);
    m.def("geometric_asian_call", &analytic::geometric_asian_call);
    m.def("barrier_price", [](double S, double K, double H, double r, double q, double sigma, double T, bool call, const std::string& type, double rebate) {
            return analytic::barrier_price(S, K, H, r, q, sigma, T, call, parse_barrier(type), rebate); },
        py::arg("S"), py::arg("K"), py::arg("H"), py::arg("r"), py::arg("q"), py::arg("sigma"), py::arg("T"), py::arg("call"), py::arg("type"), py::arg("rebate") = 0.0);
    m.def("heston_call", [](double S, double K, double r, double q, double T, double v0, double kappa, double theta, double sigma, double rho) {
            return analytic::heston_call(S, K, r, q, T, analytic::HestonParams{v0, kappa, theta, sigma, rho}); },
        py::arg("S"), py::arg("K"), py::arg("r"), py::arg("q"), py::arg("T"), py::arg("v0"), py::arg("kappa"), py::arg("theta"), py::arg("sigma"), py::arg("rho"));

    // American
    m.def("lsm_american", [](double S0, double r, double q, double sigma, double K, bool call, double T, int n_steps, std::int64_t n_paths,
                             const std::string& basis, int degree, std::uint64_t seed, bool antithetic) {
            LSMResult res = lsm_american(GBM{S0, r, q, sigma}, K, call, T, n_steps, n_paths, parse_basis(basis), degree, seed, antithetic);
            py::dict d; d["price_in_sample"] = res.price_in_sample; d["se_in_sample"] = res.se_in_sample;
            d["price_out_of_sample"] = res.price_out_of_sample; d["se_out_of_sample"] = res.se_out_of_sample; d["seconds"] = res.seconds; return d; },
        py::arg("S0"), py::arg("r"), py::arg("q"), py::arg("sigma"), py::arg("K"), py::arg("call"), py::arg("T"), py::arg("n_steps"),
        py::arg("n_paths"), py::arg("basis") = "laguerre", py::arg("degree") = 3, py::arg("seed") = 1, py::arg("antithetic") = true);
    m.def("crr_binomial", &crr_binomial, py::arg("S0"), py::arg("K"), py::arg("r"), py::arg("q"), py::arg("sigma"), py::arg("T"), py::arg("n"), py::arg("call"), py::arg("american"), py::arg("exercise_every") = 1);

    // Greeks
    m.def("european_greeks", [](double S0, double K, double r, double q, double sigma, double T, const std::string& type, std::int64_t n_paths, double bump_rel, std::uint64_t seed) {
            VanillaType vt = type == "call" ? VanillaType::Call : type == "put" ? VanillaType::Put : VanillaType::DigitalCall;
            GreekReport g;
            { py::gil_scoped_release rel; g = european_greeks(S0, K, r, q, sigma, T, vt, n_paths, bump_rel, seed); }
            auto pack = [](const GreekEstimate& e) { py::dict d; d["value"] = e.value; d["se"] = e.std_error; return d; };
            py::dict d; d["price"] = pack(g.price);
            d["delta_pathwise"] = pack(g.delta_pathwise); d["delta_lr"] = pack(g.delta_lr);
            d["delta_fd_crn"] = pack(g.delta_fd_crn); d["delta_fd_indep"] = pack(g.delta_fd_indep);
            d["vega_pathwise"] = pack(g.vega_pathwise); d["vega_lr"] = pack(g.vega_lr); d["vega_fd_crn"] = pack(g.vega_fd_crn);
            d["n_paths"] = g.n_paths; return d; },
        py::arg("S0"), py::arg("K"), py::arg("r"), py::arg("q"), py::arg("sigma"), py::arg("T"), py::arg("type") = "call",
        py::arg("n_paths") = 1000000, py::arg("bump_rel") = 0.01, py::arg("seed") = 1);
}
