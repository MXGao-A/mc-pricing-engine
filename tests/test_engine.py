"""Regression tests: every Monte Carlo price must agree with its analytic benchmark
within 3 standard errors (or a tight relative tolerance where the benchmark is
itself an approximation). Run with: pytest -q tests/
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import mcengine as mc  # noqa: E402

S0, K, r, q, sig, T = 100.0, 100.0, 0.05, 0.01, 0.20, 1.0
GBM = mc.GBM(S0, r, q, sig)


def within(res, exact, n_se=3.0):
    return abs(res.price - exact) <= n_se * res.std_error


def test_european_matches_black_scholes():
    res = mc.price(GBM, mc.European(K, True), mc.uniform_grid(T, 1), n_paths=400_000, antithetic=True)
    assert within(res, mc.bs_price(S0, K, r, q, sig, T, True))


def test_put_call_parity_in_mc():
    t = mc.uniform_grid(T, 1)
    c = mc.price(GBM, mc.European(K, True), t, n_paths=400_000, seed=1)
    p = mc.price(GBM, mc.European(K, False), t, n_paths=400_000, seed=1)
    assert abs((c.price - p.price) - (S0 * np.exp(-q * T) - K * np.exp(-r * T))) < 3 * (c.std_error + p.std_error)


def test_geometric_asian_matches_closed_form():
    t = mc.uniform_grid(T, 50)
    res = mc.price(GBM, mc.GeometricAsianCall(K), t, n_paths=400_000, antithetic=True)
    assert within(res, mc.geometric_asian_call(S0, K, r, q, sig, T, 50))


def test_control_variate_reduces_error_and_is_unbiased():
    t = mc.uniform_grid(T, 50)
    plain = mc.price(GBM, mc.ArithmeticAsian(K, True), t, n_paths=200_000)
    cv = mc.price(GBM, mc.ArithmeticAsian(K, True), t, n_paths=200_000, control="geometric_asian")
    assert cv.std_error < plain.std_error / 10
    assert abs(cv.price - plain.price) < 4 * plain.std_error


def test_barrier_matches_bgk_corrected_closed_form():
    n, H = 252, 90.0
    Hadj = H * np.exp(-0.5826 * sig * np.sqrt(T / n))
    exact = mc.barrier_price(S0, K, Hadj, r, q, sig, T, True, "down_out")
    res = mc.price(GBM, mc.BarrierOption(K, H, True, False, False), mc.uniform_grid(T, n), n_paths=400_000, antithetic=True)
    assert abs(res.price - exact) / exact < 0.005


def test_knock_in_plus_knock_out_equals_vanilla():
    t = mc.uniform_grid(T, 52)
    ko = mc.price(GBM, mc.BarrierOption(K, 90.0, True, False, False), t, n_paths=200_000, seed=9)
    ki = mc.price(GBM, mc.BarrierOption(K, 90.0, True, False, True), t, n_paths=200_000, seed=9)
    assert abs(ko.price + ki.price - mc.bs_price(S0, K, r, q, sig, T, True)) < 3 * np.hypot(ko.std_error, ki.std_error)


def test_heston_qe_matches_semi_analytic():
    v0, kap, th, xi, rho = 0.04, 1.5, 0.04, 0.5, -0.7
    hes = mc.Heston(S0, r, q, v0, kap, th, xi, rho, "qe")
    exact = mc.heston_call(S0, K, r, q, T, v0, kap, th, xi, rho)
    res = mc.price(hes, mc.European(K, True), mc.uniform_grid(T, 52), n_paths=400_000, antithetic=True, control="underlying")
    assert abs(res.price - exact) / exact < 0.003


def test_heston_reduces_to_black_scholes_when_vol_of_vol_is_zero():
    exact = mc.bs_price(S0, K, r, q, sig, T, True)
    assert abs(mc.heston_call(S0, K, r, q, T, sig ** 2, 1.0, sig ** 2, 1e-4, 0.0) - exact) < 1e-6


def test_lsm_american_put_matches_bermudan_tree():
    n_ex = 50
    tree = mc.crr_binomial(S0, K, r, q, sig, T, 5000, False, True, 5000 // n_ex)
    res = mc.lsm_american(S0, r, q, sig, K, False, T, n_ex, 200_000, "laguerre", 3, 11, True)
    assert abs(res["price_out_of_sample"] - tree) / tree < 0.005


def test_american_put_worth_more_than_european():
    assert mc.crr_binomial(S0, K, r, q, sig, T, 2000, False, True) > mc.bs_price(S0, K, r, q, sig, T, False)


def test_greeks_match_closed_form():
    g = mc.european_greeks(S0, K, r, q, sig, T, "call", 500_000, 0.01, 2)
    assert abs(g["delta_pathwise"]["value"] - mc.bs_delta(S0, K, r, q, sig, T, True)) < 3 * g["delta_pathwise"]["se"]
    assert abs(g["vega_pathwise"]["value"] - mc.bs_vega(S0, K, r, q, sig, T)) < 3 * g["vega_pathwise"]["se"]
    d = mc.european_greeks(S0, K, r, q, sig, T, "digital", 500_000, 0.01, 2)
    assert abs(d["delta_lr"]["value"] - mc.digital_call_delta(S0, K, r, q, sig, T)) < 3 * d["delta_lr"]["se"]
    assert d["delta_lr"]["se"] < d["delta_fd_crn"]["se"]


def test_reproducible_for_fixed_seed_and_threads():
    t = mc.uniform_grid(T, 10)
    a = mc.price(GBM, mc.ArithmeticAsian(K, True), t, n_paths=50_000, seed=3, n_threads=2)
    b = mc.price(GBM, mc.ArithmeticAsian(K, True), t, n_paths=50_000, seed=3, n_threads=2)
    assert a.price == b.price
