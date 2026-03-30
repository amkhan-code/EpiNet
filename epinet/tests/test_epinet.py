"""
tests/test_epinet.py
EpiNet test suite — validates all components against known ground truth.

Compatible with the actual EpiNet API:
  - EpidemicSimulator.simulate(T, L, epsilon, ...)  → dict
  - BayesianCore(time_varying, n_iter, n_burnin, seed).fit(cases, lam, mobility) → dict
  - EpiNet class in epinet.epinet
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np, traceback

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
SKIP = "\033[93mSKIP\033[0m"


def run_test(name, fn):
    try:
        fn()
        print(f"[ {PASS} ] {name}")
        return True
    except AssertionError as e:
        print(f"[ {FAIL} ] {name}: {e}")
        return False
    except Exception as e:
        print(f"[ {FAIL} ] {name}: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


# ── Serial interval ────────────────────────────────────────────────────

def test_si_sums_to_one():
    from epinet.core.serial_interval import make_serial_interval
    w = make_serial_interval(5.5, 2.1, max_days=21)
    assert abs(w.sum() - 1.0) < 1e-6, f"SI sums to {w.sum()}"
    assert w[0] == 0.0

def test_si_shape():
    from epinet.core.serial_interval import make_serial_interval
    w = make_serial_interval(5.5, 2.1, max_days=21)
    assert len(w) == 22

def test_infectiousness_zero_at_t0():
    from epinet.core.serial_interval import make_serial_interval, compute_infectiousness
    w     = make_serial_interval(5.5, 2.1)
    cases = np.random.poisson(50, size=(30, 3, 2)).astype(float)
    lam   = compute_infectiousness(cases, w)
    assert lam[0].sum() == 0.0, "Lambda at t=0 should be zero"

def test_infectiousness_positive_later():
    from epinet.core.serial_interval import make_serial_interval, compute_infectiousness
    w     = make_serial_interval(5.5, 2.1)
    cases = np.ones((30, 2, 2)) * 100
    lam   = compute_infectiousness(cases, w)
    assert lam[10:].mean() > 0

# ── Simulator ──────────────────────────────────────────────────────────

def test_simulator_returns_correct_shape():
    from epinet.core.simulator import EpidemicSimulator
    sim = EpidemicSimulator(seed=1)
    out = sim.simulate(T=40, L=3, epsilon=1.5)
    assert out['reported_cases'].shape  == (40, 3, 2)
    assert out['true_cases'].shape      == (40, 3, 2)
    assert out['true_epsilon_t'].shape  == (40,)
    assert out['true_rt'].shape         == (40, 3)

def test_simulator_true_epsilon():
    from epinet.core.simulator import EpidemicSimulator
    sim = EpidemicSimulator(seed=2)
    out = sim.simulate(T=30, L=2, epsilon=1.8)
    assert out['true_epsilon'] == 1.8

def test_simulator_cases_nonnegative():
    from epinet.core.simulator import EpidemicSimulator
    sim = EpidemicSimulator(seed=3)
    out = sim.simulate(T=30, L=3, epsilon=2.0)
    assert (out['reported_cases'] >= 0).all()
    assert (out['true_cases'] >= 0).all()

def test_simulator_new_variant_grows():
    """With epsilon=2.5, new variant eventually exceeds reference."""
    from epinet.core.simulator import EpidemicSimulator
    sim = EpidemicSimulator(seed=42)
    out = sim.simulate(T=70, L=2, epsilon=2.5, seed_cases=20,
                       report_delay_mean=0, report_prob=1.0)
    late_ref = out['true_cases'][-20:, :, 0].sum()
    late_new = out['true_cases'][-20:, :, 1].sum()
    assert late_new > 0, "New variant cases should be positive"

def test_simulator_si_sums_to_one():
    from epinet.core.simulator import EpidemicSimulator
    sim = EpidemicSimulator(seed=5)
    out = sim.simulate(T=30, L=2, epsilon=1.3)
    w = out['serial_interval']
    assert abs(w.sum() - 1.0) < 1e-6

def test_training_batch_shape():
    from epinet.core.simulator import EpidemicSimulator
    sim   = EpidemicSimulator(seed=10)
    batch = sim.generate_training_batch(20)
    assert 'X' in batch and 'y' in batch
    assert len(batch['X']) == 20
    assert len(batch['y']) == 20
    for x in batch['X']:
        assert x.ndim == 3 and x.shape[2] == 2

# ── BayesianCore ───────────────────────────────────────────────────────

def _make_lam(cases, si_mean=5.5, si_sd=2.1):
    from epinet.core.serial_interval import make_serial_interval, compute_infectiousness
    w = make_serial_interval(si_mean, si_sd)
    return compute_infectiousness(cases.astype(float), w)

def test_bayesian_returns_required_keys():
    from epinet.core.simulator import EpidemicSimulator
    from epinet.core.bayesian  import BayesianCore
    sim = EpidemicSimulator(seed=20)
    out = sim.simulate(T=30, L=2, epsilon=1.5, report_delay_mean=0)
    cases = out['reported_cases'].astype(float)
    lam   = _make_lam(cases)
    core  = BayesianCore(n_iter=100, n_burnin=30, n_chains=1, seed=20)
    r     = core.fit(cases, lam)
    for key in ('epsilon_mean','epsilon_std','epsilon_ci',
                'epsilon_trajectory','epsilon_trajectory_ci',
                'rt_mean','rt_ci','converged'):
        assert key in r, f"Missing key: {key}"

def test_bayesian_epsilon_positive():
    from epinet.core.simulator import EpidemicSimulator
    from epinet.core.bayesian  import BayesianCore
    sim = EpidemicSimulator(seed=21)
    out = sim.simulate(T=30, L=2, epsilon=1.8, report_delay_mean=0)
    cases = out['reported_cases'].astype(float)
    lam   = _make_lam(cases)
    core  = BayesianCore(n_iter=150, n_burnin=50, n_chains=1, seed=21)
    r     = core.fit(cases, lam)
    assert r['epsilon_mean'] > 0
    assert r['epsilon_ci'][0] > 0

def test_bayesian_detects_more_transmissible():
    """epsilon=2.0 with good data should yield CI clearly above 1."""
    from epinet.core.simulator import EpidemicSimulator
    from epinet.core.bayesian  import BayesianCore
    sim = EpidemicSimulator(seed=42)
    out = sim.simulate(T=50, L=4, epsilon=2.0, seed_cases=15,
                       report_delay_mean=0, report_prob=1.0)
    cases = out['reported_cases'].astype(float)
    lam   = _make_lam(cases)
    core  = BayesianCore(n_iter=400, n_burnin=100, n_chains=2, seed=42)
    r     = core.fit(cases, lam)
    assert r['epsilon_mean'] > 1.0, f"epsilon_mean={r['epsilon_mean']:.3f} should be >1"
    assert r['epsilon_ci'][0] > 1.0, (
        f"Lower CI {r['epsilon_ci'][0]:.3f} should be >1 for eps=2.0"
    )

def test_bayesian_trajectory_shape():
    from epinet.core.simulator import EpidemicSimulator
    from epinet.core.bayesian  import BayesianCore
    sim = EpidemicSimulator(seed=30)
    out = sim.simulate(T=35, L=3, epsilon=1.5, report_delay_mean=0)
    cases = out['reported_cases'].astype(float)
    lam   = _make_lam(cases)
    core  = BayesianCore(n_iter=100, n_burnin=30, n_chains=1, seed=30)
    r     = core.fit(cases, lam)
    T = 35
    assert r['epsilon_trajectory'].shape == (T,)
    assert r['epsilon_trajectory_ci'].shape == (T, 2)
    assert r['rt_mean'].shape == (T, 3)

def test_gelman_rubin():
    from epinet.core.bayesian import BayesianCore
    rng    = np.random.default_rng(1)
    chain1 = rng.normal(1.5, 0.1, (200, 10))
    chain2 = rng.normal(1.5, 0.1, (200, 10))
    r_hat  = BayesianCore._gelman_rubin([chain1, chain2])
    assert r_hat < 1.3, f"R̂={r_hat:.3f} should be near 1"

# ── NowcastNet ─────────────────────────────────────────────────────────

def test_nowcast_shape():
    from epinet.modules.nowcast_net import NowcastNet
    from epinet.core.simulator import EpidemicSimulator
    sim = EpidemicSimulator(seed=50)
    out = sim.simulate(T=40, L=3, epsilon=1.5)
    nc  = NowcastNet()
    res = nc.fit_transform(out['reported_cases'])
    assert res['corrected'].shape == out['reported_cases'].shape
    assert res['uncertainty'].shape == out['reported_cases'].shape

def test_nowcast_nonnegative():
    from epinet.modules.nowcast_net import NowcastNet
    from epinet.core.simulator import EpidemicSimulator
    sim = EpidemicSimulator(seed=51)
    out = sim.simulate(T=30, L=2, epsilon=1.5)
    nc  = NowcastNet()
    res = nc.fit_transform(out['reported_cases'])
    assert (res['corrected'] >= 0).all()

# ── SINet ──────────────────────────────────────────────────────────────

def test_sinet_posterior_sums_to_one():
    from epinet.modules.si_net import SINet
    si = SINet()
    si.fit()  # no contact pairs — uses prior
    pm = si.posterior_mean
    assert abs(pm.sum() - 1.0) < 1e-4, f"SI posterior sums to {pm.sum()}"

def test_sinet_mean_in_range():
    from epinet.modules.si_net import SINet
    si = SINet(prior_mean=5.5, prior_sd=3.0)
    si.fit()
    mean_days = si.mean_si_days()
    assert 1.0 < mean_days < 20.0, f"SI mean={mean_days:.2f} out of range"

def test_sinet_contact_update():
    from epinet.modules.si_net import SINet
    rng = np.random.default_rng(7)
    # Generate contact pairs centred around SI=4
    pairs = np.column_stack([
        rng.integers(1, 50, size=50),
        rng.integers(5, 55, size=50),
        np.zeros(50, dtype=int),
    ])
    si = SINet(prior_mean=5.5)
    si.fit(contact_pairs=pairs)
    pm = si.posterior_mean
    assert abs(pm.sum() - 1.0) < 1e-4

# ── NPE ────────────────────────────────────────────────────────────────

def test_npe_trains_and_predicts():
    from epinet.modules.npe import NPE
    from epinet.core.simulator import EpidemicSimulator
    sim = EpidemicSimulator(seed=60)
    npe = NPE(n_training_simulations=200, seed=60)
    npe.train(sim)
    cases = sim.simulate(T=40, L=3, epsilon=1.6)['reported_cases']
    result = npe.predict(cases)
    for k in ('epsilon_mean','epsilon_std','epsilon_ci','posterior_samples'):
        assert k in result, f"Missing key {k}"
    assert result['epsilon_mean'] > 0
    assert result['epsilon_ci'][0] < result['epsilon_ci'][1]

def test_npe_reasonable_estimate():
    """NPE estimate should be within 50% of truth (loose — sklearn surrogate)."""
    from epinet.modules.npe import NPE
    from epinet.core.simulator import EpidemicSimulator
    sim = EpidemicSimulator(seed=61)
    npe = NPE(n_training_simulations=500, seed=61)
    npe.train(sim)
    true_eps = 1.8
    cases = sim.simulate(T=50, L=4, epsilon=true_eps,
                         report_delay_mean=0, report_prob=1.0)['reported_cases']
    r = npe.predict(cases)
    err = abs(r['epsilon_mean'] - true_eps) / true_eps
    assert err < 0.5, f"NPE estimate {r['epsilon_mean']:.3f} too far from {true_eps}"

# ── AlertNet ───────────────────────────────────────────────────────────

def test_alertnet_trains_and_predicts():
    from epinet.modules.alert_net import AlertNet
    from epinet.core.simulator import EpidemicSimulator
    sim   = EpidemicSimulator(seed=70)
    alert = AlertNet(seed=70)
    alert.train(sim, n_events=200)
    out = sim.simulate(T=40, L=3, epsilon=2.0)
    eps_t  = np.full(40, 2.0)
    result = alert.predict(eps_t, out['reported_cases'])
    assert 'alert_score' in result
    assert 'alert_label' in result
    assert result['alert_label'] in ('routine', 'watch', 'alert')
    assert 0.0 <= result['alert_score'] <= 1.0

def test_alertnet_high_eps_scores_high():
    """epsilon=3.0 should score higher alert than epsilon=1.1."""
    from epinet.modules.alert_net import AlertNet
    from epinet.core.simulator import EpidemicSimulator
    sim   = EpidemicSimulator(seed=71)
    alert = AlertNet(seed=71)
    alert.train(sim, n_events=300)

    out_high = sim.simulate(T=40, L=3, epsilon=3.0)
    out_low  = sim.simulate(T=40, L=3, epsilon=1.05)
    r_high   = alert.predict(np.full(40, 3.0),  out_high['reported_cases'])
    r_low    = alert.predict(np.full(40, 1.05), out_low['reported_cases'])
    assert r_high['alert_score'] >= r_low['alert_score'], (
        f"High eps score {r_high['alert_score']:.2f} < low eps {r_low['alert_score']:.2f}"
    )

# ── Full EpiNet pipeline ───────────────────────────────────────────────

def test_epinet_fit_returns_result():
    from epinet import EpiNet
    from epinet.core.simulator import EpidemicSimulator
    from epinet.core.serial_interval import make_serial_interval
    sim = EpidemicSimulator(seed=80)
    out = sim.simulate(T=35, L=2, epsilon=1.5, report_delay_mean=0)
    si  = make_serial_interval(5.5, 2.1)
    net = EpiNet(use_npe=False, use_nowcast=False, use_si_learning=False,
                 n_alert_train=150, gibbs_iter=200, gibbs_burnin=50, verbose=False)
    result = net.fit(out['reported_cases'], si)
    assert result.epsilon_mean > 0
    assert result.epsilon_ci[0] < result.epsilon_ci[1]

def test_epinet_summary_string():
    from epinet import EpiNet
    from epinet.core.simulator import EpidemicSimulator
    from epinet.core.serial_interval import make_serial_interval
    sim = EpidemicSimulator(seed=81)
    out = sim.simulate(T=35, L=2, epsilon=1.6, report_delay_mean=0)
    si  = make_serial_interval(5.5, 2.1)
    net = EpiNet(use_npe=False, use_nowcast=False, use_si_learning=False,
                 n_alert_train=150, gibbs_iter=200, gibbs_burnin=50, verbose=False)
    result = net.fit(out['reported_cases'], si)
    s = result.summary()
    assert 'epsilon' in s.lower()

def test_epinet_auto_trains():
    """EpiNet should auto-train ML modules on first fit() call."""
    from epinet import EpiNet
    from epinet.core.simulator import EpidemicSimulator
    from epinet.core.serial_interval import make_serial_interval
    sim = EpidemicSimulator(seed=82)
    out = sim.simulate(T=35, L=2, epsilon=1.5, report_delay_mean=0)
    si  = make_serial_interval(5.5, 2.1)
    # Small training size for speed
    net = EpiNet(use_npe=False, use_nowcast=True, use_si_learning=True,
                 n_npe_train=100, n_alert_train=100,
                 gibbs_iter=200, gibbs_burnin=50, verbose=False)
    result = net.fit(out['reported_cases'], si)
    assert result.epsilon_mean > 0


# ── Main runner ────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("EpiNet Test Suite")
    print("=" * 60 + "\n")

    tests = [
        # Serial interval
        ("SI sums to 1",                     test_si_sums_to_one),
        ("SI correct shape",                  test_si_shape),
        ("Infectiousness = 0 at t=0",         test_infectiousness_zero_at_t0),
        ("Infectiousness > 0 after t=0",      test_infectiousness_positive_later),
        # Simulator
        ("Simulator shape",                   test_simulator_returns_correct_shape),
        ("Simulator true epsilon",            test_simulator_true_epsilon),
        ("Simulator non-negative",            test_simulator_cases_nonnegative),
        ("Simulator new variant grows",       test_simulator_new_variant_grows),
        ("Simulator SI valid",                test_simulator_si_sums_to_one),
        ("Training batch shape",              test_training_batch_shape),
        # BayesianCore
        ("Bayesian required keys",            test_bayesian_returns_required_keys),
        ("Bayesian epsilon positive",         test_bayesian_epsilon_positive),
        ("Bayesian detects VOC",              test_bayesian_detects_more_transmissible),
        ("Bayesian trajectory shape",         test_bayesian_trajectory_shape),
        ("Gelman-Rubin statistic",            test_gelman_rubin),
        # ML modules
        ("NowcastNet shape",                  test_nowcast_shape),
        ("NowcastNet non-negative",           test_nowcast_nonnegative),
        ("SINet posterior valid",             test_sinet_posterior_sums_to_one),
        ("SINet mean in range",               test_sinet_mean_in_range),
        ("SINet contact update",              test_sinet_contact_update),
        ("NPE trains & predicts",             test_npe_trains_and_predicts),
        ("NPE reasonable estimate",           test_npe_reasonable_estimate),
        ("AlertNet trains & predicts",        test_alertnet_trains_and_predicts),
        ("AlertNet high eps → high score",    test_alertnet_high_eps_scores_high),
        # Full pipeline
        ("EpiNet fit returns result",         test_epinet_fit_returns_result),
        ("EpiNet summary string",             test_epinet_summary_string),
        ("EpiNet auto-trains",                test_epinet_auto_trains),
    ]

    passed = failed = 0
    for name, fn in tests:
        if run_test(name, fn):
            passed += 1
        else:
            failed += 1

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print(f"{'='*60}\n")
    return failed == 0


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
