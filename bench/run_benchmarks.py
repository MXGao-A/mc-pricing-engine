"""Benchmark & validation suite for mcengine.

Every number in the README/resume is produced here and written to
bench/results.json; figures go to figures/. Run: python bench/run_benchmarks.py
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
import mcengine as mc  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
R = {}

S0, K, r, q, sig, T = 100.0, 100.0, 0.05, 0.01, 0.20, 1.0
gbm = mc.GBM(S0, r, q, sig)
NCPU = os.cpu_count()


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ 1. accuracy
log("== 1. accuracy vs closed form (1M paths)")
acc = {}
t1 = mc.uniform_grid(T, 1)
bs = mc.bs_price(S0, K, r, q, sig, T, True)
res = mc.price(gbm, mc.European(K, True), t1, n_paths=1_000_000, antithetic=True)
acc["european_call"] = dict(mc=res.price, se=res.std_error, exact=bs, rel_err=abs(res.price - bs) / bs)

n_fix = 50
t50 = mc.uniform_grid(T, n_fix)
ga = mc.geometric_asian_call(S0, K, r, q, sig, T, n_fix)
res = mc.price(gbm, mc.GeometricAsianCall(K), t50, n_paths=1_000_000, antithetic=True)
acc["geometric_asian_call"] = dict(mc=res.price, se=res.std_error, exact=ga, rel_err=abs(res.price - ga) / ga)

v0, kap, th, xi, rho = 0.04, 1.5, 0.04, 0.5, -0.7
hes = mc.Heston(S0, r, q, v0, kap, th, xi, rho, "qe")
hc = mc.heston_call(S0, K, r, q, T, v0, kap, th, xi, rho)
res = mc.price(hes, mc.European(K, True), mc.uniform_grid(T, 52), n_paths=1_000_000, antithetic=True)
acc["heston_call_qe_52steps"] = dict(mc=res.price, se=res.std_error, exact=hc, rel_err=abs(res.price - hc) / hc)

n_mon = 252
H = 90.0
Hadj = H * np.exp(-0.5826 * sig * np.sqrt(T / n_mon))
rr_bgk = mc.barrier_price(S0, K, Hadj, r, q, sig, T, True, "down_out")
res = mc.price(gbm, mc.BarrierOption(K, H, True, False, False), mc.uniform_grid(T, n_mon), n_paths=1_000_000, antithetic=True)
acc["down_out_call_daily_vs_BGK"] = dict(mc=res.price, se=res.std_error, exact=rr_bgk, rel_err=abs(res.price - rr_bgk) / rr_bgk,
                                         rr_continuous=mc.barrier_price(S0, K, H, r, q, sig, T, True, "down_out"))
R["accuracy"] = acc
for k, v in acc.items():
    log(f"  {k:32s} mc={v['mc']:.4f} ± {v['se']:.4f}  exact={v['exact']:.4f}  rel_err={v['rel_err']*100:.3f}%")

# ------------------------------------------------------ 2. variance reduction
log("== 2. variance reduction (arithmetic Asian call, 50 fixings, 1M paths)")
vr = {}
cfgs = {
    "plain": dict(antithetic=False, control="none"),
    "antithetic": dict(antithetic=True, control="none"),
    "control_geometric": dict(antithetic=False, control="geometric_asian"),
    "control_european": dict(antithetic=False, control="european"),
    "antithetic+control_geometric": dict(antithetic=True, control="geometric_asian"),
}
for name, c in cfgs.items():
    res = mc.price(gbm, mc.ArithmeticAsian(K, True), t50, n_paths=1_000_000, **c)
    vr[name] = dict(price=res.price, se=res.std_error, seconds=res.seconds, corr=res.corr_cv, beta=res.cv_beta)
base_se = vr["plain"]["se"]
for k, v in vr.items():
    v["se_reduction_factor"] = base_se / v["se"]
    v["variance_reduction_factor"] = (base_se / v["se"]) ** 2
    v["efficiency_gain"] = v["variance_reduction_factor"] * vr["plain"]["seconds"] / v["seconds"]
    log(f"  {k:30s} price={v['price']:.5f} se={v['se']:.6f}  SE x{v['se_reduction_factor']:.1f}  var x{v['variance_reduction_factor']:.0f}  t={v['seconds']:.2f}s")
R["variance_reduction_asian"] = vr

# barrier & autocallable with control variates (Heston, 'underlying' / 'european')
log("== 2b. control variates on exotics")
vr2 = {}
obs = [13 * i for i in range(1, 13)]           # quarterly observations over 3 years, 156 weekly steps
t_ac = mc.uniform_grid(3.0, 156)
ac = mc.Autocallable(S0, 100.0, 0.02, 1.0, 0.7, 0.6, obs, True, True)
for name, c in {"plain": dict(control="none"), "control_underlying": dict(control="underlying"), "antithetic": dict(antithetic=True)}.items():
    res = mc.price(hes, ac, t_ac, n_paths=400_000, **c)
    vr2["autocallable_heston_" + name] = dict(price=res.price, se=res.std_error, seconds=res.seconds, corr=res.corr_cv)
for name, c in {"plain": dict(control="none"), "control_european": dict(control="european"), "antithetic": dict(antithetic=True)}.items():
    res = mc.price(gbm, mc.BarrierOption(K, H, True, False, False), mc.uniform_grid(T, n_mon), n_paths=400_000, **c)
    vr2["down_out_call_gbm_" + name] = dict(price=res.price, se=res.std_error, seconds=res.seconds, corr=res.corr_cv)
for k, v in vr2.items():
    log(f"  {k:40s} price={v['price']:.4f} se={v['se']:.5f} corr={v['corr']:.3f} t={v['seconds']:.2f}s")
R["variance_reduction_exotics"] = vr2

# --------------------------------------------------------- 3. convergence plot
log("== 3. convergence (SE vs paths)")
ns = [10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000]
conv = {k: [] for k in ["plain", "antithetic", "control_geometric"]}
for n in ns:
    for k in conv:
        res = mc.price(gbm, mc.ArithmeticAsian(K, True), t50, n_paths=n, **cfgs[k], seed=7)
        conv[k].append(dict(n=n, price=res.price, se=res.std_error))
R["convergence"] = conv
plt.figure(figsize=(6, 4))
for k, rows in conv.items():
    plt.loglog([x["n"] for x in rows], [x["se"] for x in rows], "o-", label=k)
plt.loglog(ns, [conv["plain"][0]["se"] * np.sqrt(ns[0] / n) for n in ns], "k--", lw=0.8, label="O(N^-1/2)")
plt.xlabel("paths"); plt.ylabel("standard error"); plt.title("Arithmetic Asian call: Monte Carlo convergence")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig(os.path.join(FIG, "convergence.png"), dpi=150); plt.close()

# ----------------------------------------------- 4. Heston discretisation bias
log("== 4. Heston: QE vs Euler full-truncation bias by step count")
steps_list = [4, 12, 26, 52, 104, 252]
hb = {"semi_analytic": hc, "qe": [], "qe_no_mc": [], "euler": []}
hesE = mc.Heston(S0, r, q, v0, kap, th, xi, rho, "euler")
hesQ0 = mc.Heston(S0, r, q, v0, kap, th, xi, rho, "qe", False)
for n in steps_list:
    for name, model in [("qe", hes), ("qe_no_mc", hesQ0), ("euler", hesE)]:
        res = mc.price(model, mc.European(K, True), mc.uniform_grid(T, n), n_paths=2_000_000, antithetic=True, control="underlying", seed=3)
        hb[name].append(dict(steps=n, price=res.price, se=res.std_error, bias=res.price - hc, seconds=res.seconds))
        log(f"  {name:5s} steps={n:3d} price={res.price:.4f} ± {res.std_error:.4f}  bias={res.price-hc:+.4f}")
R["heston_bias"] = hb
plt.figure(figsize=(6, 4))
for name, lab in [("qe", "QE + martingale correction"), ("qe_no_mc", "QE (no correction)"), ("euler", "Euler (full truncation)")]:
    rows = hb[name]
    plt.errorbar([x["steps"] for x in rows], [x["bias"] for x in rows], yerr=[2 * x["se"] for x in rows], fmt="o-", capsize=3, label=lab)
plt.axhline(0, color="k", lw=0.8); plt.xscale("log"); plt.xlabel("time steps per year"); plt.ylabel("price bias vs semi-analytic")
plt.title("Heston ATM call: discretisation bias (2M paths, ±2 SE)"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(FIG, "heston_bias.png"), dpi=150); plt.close()

# ----------------------------------------------------------- 5. LSM American
log("== 5. Longstaff-Schwartz American put vs Bermudan/American tree")
n_ex = 50
tree_amer = mc.crr_binomial(S0, K, r, q, sig, T, 5000, False, True)
tree_berm = mc.crr_binomial(S0, K, r, q, sig, T, 5000, False, True, 5000 // n_ex)
lsm = {"tree_american_5000": tree_amer, "tree_bermudan_50dates": tree_berm, "runs": []}
for basis in ["laguerre", "power", "hermite"]:
    for deg in [1, 2, 3, 5, 8]:
        res = mc.lsm_american(S0, r, q, sig, K, False, T, n_ex, 200_000, basis, deg, 11, True)
        row = dict(basis=basis, degree=deg, **res, err_in=res["price_in_sample"] - tree_berm, err_out=res["price_out_of_sample"] - tree_berm)
        lsm["runs"].append(row)
        log(f"  {basis:9s} deg={deg} in={res['price_in_sample']:.4f} out={res['price_out_of_sample']:.4f} (±{res['se_out_of_sample']:.4f}) tree_berm={tree_berm:.4f} err_out={row['err_out']:+.4f} t={res['seconds']:.2f}s")
# moneyness sweep with the best config
sweep = []
for S in [80, 90, 100, 110, 120]:
    res = mc.lsm_american(S, r, q, sig, K, False, T, n_ex, 200_000, "laguerre", 3, 11, True)
    tb = mc.crr_binomial(S, K, r, q, sig, T, 5000, False, True, 5000 // n_ex)
    sweep.append(dict(S0=S, lsm_out=res["price_out_of_sample"], se=res["se_out_of_sample"], tree_berm=tb, rel_err=abs(res["price_out_of_sample"] - tb) / tb))
    log(f"  S0={S} lsm={res['price_out_of_sample']:.4f} tree={tb:.4f} rel_err={sweep[-1]['rel_err']*100:.3f}%")
lsm["moneyness_sweep"] = sweep
R["lsm"] = lsm
plt.figure(figsize=(6, 4))
for basis in ["laguerre", "power", "hermite"]:
    rows = [x for x in lsm["runs"] if x["basis"] == basis]
    plt.plot([x["degree"] for x in rows], [x["err_out"] for x in rows], "o-", label=basis)
plt.axhline(0, color="k", lw=0.8); plt.xlabel("polynomial degree"); plt.ylabel("LSM out-of-sample price − Bermudan tree")
plt.title("LSM American put: basis choice vs early-exercise bias"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(FIG, "lsm_basis.png"), dpi=150); plt.close()

# ------------------------------------------------------------------ 6. Greeks
log("== 6. Greeks: pathwise vs likelihood-ratio vs bump-and-revalue")
gr = {}
for typ in ["call", "digital"]:
    g = mc.european_greeks(S0, K, r, q, sig, T, typ, 2_000_000, 0.01, 5)
    exact_delta = mc.bs_delta(S0, K, r, q, sig, T, True) if typ == "call" else mc.digital_call_delta(S0, K, r, q, sig, T)
    g["exact_delta"] = exact_delta
    g["exact_vega"] = mc.bs_vega(S0, K, r, q, sig, T) if typ == "call" else None
    for key in ["delta_pathwise", "delta_lr", "delta_fd_crn", "delta_fd_indep"]:
        if g[key]["se"] == 0.0:   # pathwise estimator is identically zero for a digital payoff
            g[key]["var_ratio_vs_fd_indep"] = g[key]["var_ratio_vs_fd_crn"] = None
            continue
        g[key]["var_ratio_vs_fd_indep"] = (g["delta_fd_indep"]["se"] / g[key]["se"]) ** 2
        g[key]["var_ratio_vs_fd_crn"] = (g["delta_fd_crn"]["se"] / g[key]["se"]) ** 2
    gr[typ] = g
    log(f"  {typ}: exact delta={exact_delta:.5f}")
    for key in ["delta_pathwise", "delta_lr", "delta_fd_crn", "delta_fd_indep"]:
        vc, vi = g[key]['var_ratio_vs_fd_crn'], g[key]['var_ratio_vs_fd_indep']
        log(f"     {key:16s} {g[key]['value']:.5f} ± {g[key]['se']:.6f}  var vs FD-CRN x{vc if vc is None else round(vc,1)}  vs FD-indep x{vi if vi is None else round(vi,1)}")
R["greeks"] = gr

# ------------------------------------------------------------------ 7. timing
log("== 7. timing: C++ (1 thread, all threads) vs NumPy, arithmetic Asian 1M paths x 50 steps")


def numpy_asian(n_paths, n_steps, chunk=100_000, seed=0):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    drift = (r - q - 0.5 * sig ** 2) * dt
    vol = sig * np.sqrt(dt)
    tot = 0.0
    for _ in range(n_paths // chunk):
        Z = rng.standard_normal((chunk, n_steps))
        logS = np.log(S0) + np.cumsum(drift + vol * Z, axis=1)
        avg = np.exp(logS).mean(axis=1)
        tot += np.maximum(avg - K, 0.0).sum()
    return np.exp(-r * T) * tot / n_paths


tm = {}
t0 = time.perf_counter(); p_np = numpy_asian(1_000_000, 50); tm["numpy_vectorized"] = dict(seconds=time.perf_counter() - t0, price=p_np)
for nth in [1, NCPU]:
    best = min(mc.price(gbm, mc.ArithmeticAsian(K, True), t50, n_paths=1_000_000, n_threads=nth).seconds for _ in range(3))
    tm[f"cpp_{nth}_threads"] = dict(seconds=best, price=mc.price(gbm, mc.ArithmeticAsian(K, True), t50, n_paths=1_000_000, n_threads=nth).price)
tm["speedup_1thread_vs_numpy"] = tm["numpy_vectorized"]["seconds"] / tm["cpp_1_threads"]["seconds"]
tm[f"speedup_{NCPU}threads_vs_numpy"] = tm["numpy_vectorized"]["seconds"] / tm[f"cpp_{NCPU}_threads"]["seconds"]
tm["paths_per_second_all_threads"] = 1_000_000 / tm[f"cpp_{NCPU}_threads"]["seconds"]
tm["cpu_count"] = NCPU
for k, v in tm.items():
    log(f"  {k}: {v}")
R["timing"] = tm

# ------------------------------------------------------------------ 8. tests
R["meta"] = dict(cpu_count=NCPU, numpy=np.__version__)
with open(os.path.join(HERE, "results.json"), "w") as fh:
    json.dump(R, fh, indent=2, default=float)
log("wrote bench/results.json")
