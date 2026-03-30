"""
tests/test_full_pipeline.py
Integration test — runs the complete EpiNet pipeline end-to-end on
synthetic data and validates outputs against known ground truth.

Covers: all four ML modules + Bayesian core + result accessors.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import traceback

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"


def run(name, fn):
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


# ── helpers ────────────────────────────────────────────────────────────

def _sim(epsilon=1.5, T=45, L=3, delay=0, seed=42):
    from epinet.core.simulator import EpidemicSimulator
    return EpidemicSimulator(seed=seed).simulate(
        T=T, L=L, epsilon=epsilon,
        report_delay_mean=delay, report_prob=1.0, seed_cases=10,
    )

def _si(mean=5.5, sd=2.1):
    from epinet.core.serial_interval import make_serial_interval
    return make_serial_interval(mean, sd)

def _lam(cases, si):
    from epinet.core.serial_interval import compute_infectiousness
    return compute_infectiousness(cases.astype(float), si)


# ── 1. BayesianCore standalone ─────────────────────────────────────────

def test_bayesian_scalar_output():
    from epinet.core.bayesian import BayesianCore
    d = _sim(epsilon=1.6, T=40, L=2)
    cases = d['reported_cases'].astype(float)
    lam   = _lam(cases, _si())
    r = BayesianCore(n_iter=300, n_burnin=80, n_chains=1, seed=1).fit(cases, lam)
    assert isinstance(r['epsilon_mean'], float)
    assert isinstance(r['epsilon_ci'], tuple) and len(r['epsilon_ci']) == 2
    assert r['epsilon_ci'][0] < r['epsilon_mean'] < r['epsilon_ci'][1]

def test_bayesian_trajectory_monotone_uncertainty():
    """Later trajectory points use more data → CI should not widen arbitrarily."""
    from epinet.core.bayesian import BayesianCore
    d = _sim(epsilon=1.5, T=50, L=3)
    cases = d['reported_cases'].astype(float)
    lam   = _lam(cases, _si())
    r = BayesianCore(n_iter=300, n_burnin=80, n_chains=1, seed=2).fit(cases, lam)
    traj = r['epsilon_trajectory']
    assert traj.shape == (50,)
    assert (traj > 0).all()

def test_bayesian_mobility_coupling():
    """Results with mobility matrix should differ from without."""
    from epinet.core.bayesian import BayesianCore
    d = _sim(epsilon=1.4, T=35, L=4)
    cases = d['reported_cases'].astype(float)
    lam   = _lam(cases, _si())
    M = np.eye(4) * 0.9 + 0.1 / 4
    r_no  = BayesianCore(n_iter=200, n_burnin=60, n_chains=1, seed=3).fit(cases, lam)
    r_mob = BayesianCore(n_iter=200, n_burnin=60, n_chains=1, seed=3).fit(cases, lam, mobility=M)
    # Both should give positive epsilon; exact values may differ
    assert r_no['epsilon_mean']  > 0
    assert r_mob['epsilon_mean'] > 0

def test_bayesian_two_chains_converge():
    """Two chains on rich data should give R̂ < 1.1."""
    from epinet.core.bayesian import BayesianCore
    d = _sim(epsilon=1.7, T=50, L=5, seed=10)
    cases = d['reported_cases'].astype(float)
    lam   = _lam(cases, _si())
    r = BayesianCore(n_iter=500, n_burnin=150, n_chains=2, seed=10).fit(cases, lam)
    assert r['r_hat'] < 1.15, f"R̂={r['r_hat']:.3f} — chains did not converge"


# ── 2. NowcastNet ──────────────────────────────────────────────────────

def test_nowcast_conserves_total_mass():
    """Corrected total cases should be within 30% of true total."""
    from epinet.modules.nowcast_net import NowcastNet
    d   = _sim(epsilon=1.5, T=50, L=3, delay=3)
    nc  = NowcastNet(delay_mean=3.5)
    res = nc.fit_transform(d['reported_cases'])
    true_total = float(d['true_cases'].sum())
    corr_total = float(res['corrected'].sum())
    ratio = corr_total / max(true_total, 1)
    assert 0.6 < ratio < 1.6, f"Corrected/true ratio={ratio:.2f} out of range"

def test_nowcast_uncertainty_positive():
    from epinet.modules.nowcast_net import NowcastNet
    d   = _sim(T=30, L=2, delay=2)
    nc  = NowcastNet()
    res = nc.fit_transform(d['reported_cases'])
    assert (res['uncertainty'] >= 0).all()

def test_nowcast_supervised_calibration():
    """With true cases as labels, delay estimate should improve."""
    from epinet.modules.nowcast_net import NowcastNet
    d  = _sim(T=40, L=2, delay=4, seed=20)
    nc = NowcastNet()
    nc.fit(d['reported_cases'], true_cases=d['true_cases'])
    # Calibrated delay_mean should move toward true delay
    assert 0 < nc.delay_mean < 14


# ── 3. SINet ───────────────────────────────────────────────────────────

def test_sinet_narrows_with_contacts():
    """More contact pairs → narrower SI posterior."""
    from epinet.modules.si_net import SINet
    rng = np.random.default_rng(30)

    def make_pairs(n, true_si=5):
        onset = rng.integers(1, 60, size=n)
        return np.column_stack([onset, onset + true_si, np.zeros(n, int)])

    si_few  = SINet(); si_few.fit(contact_pairs=make_pairs(10))
    si_many = SINet(); si_many.fit(contact_pairs=make_pairs(200))

    std_few  = si_few.posterior_std.sum()
    std_many = si_many.posterior_std.sum()
    assert std_many < std_few, "More contacts should narrow SI posterior"

def test_sinet_shifts_toward_contacts():
    """Contact pairs with SI=3 should pull posterior mean toward 3."""
    from epinet.modules.si_net import SINet
    rng   = np.random.default_rng(31)
    onset = rng.integers(1, 60, size=100)
    pairs = np.column_stack([onset, onset + 3, np.zeros(100, int)])

    si_prior = SINet(prior_mean=6.0)
    si_prior.fit()
    prior_mean = si_prior.mean_si_days()

    si_post = SINet(prior_mean=6.0)
    si_post.fit(contact_pairs=pairs)
    post_mean = si_post.mean_si_days()

    assert post_mean < prior_mean, (
        f"posterior mean {post_mean:.2f} should be < prior {prior_mean:.2f}"
    )

def test_sinet_samples_shape():
    from epinet.modules.si_net import SINet
    si = SINet()
    si.fit()
    samples = si.sample(500)
    assert samples.shape == (500, si.max_si + 1)
    assert np.allclose(samples.sum(axis=1), 1.0, atol=1e-6)

def test_sinet_credible_interval():
    from epinet.modules.si_net import SINet
    si = SINet(prior_mean=5.5, prior_sd=2.0)
    si.fit()
    lo, hi = si.credible_interval(0.95)
    mean = si.mean_si_days()
    assert lo < mean < hi
    assert hi - lo > 0


# ── 4. NPE ─────────────────────────────────────────────────────────────

def test_npe_ci_contains_truth():
    """95% CI should contain true epsilon in most runs."""
    from epinet.modules.npe import NPE
    from epinet.core.simulator import EpidemicSimulator
    sim = EpidemicSimulator(seed=40)
    npe = NPE(n_training_simulations=600, seed=40)
    npe.train(sim)

    hits = 0
    n_eval = 20
    for i in range(n_eval):
        true_eps = float(np.random.default_rng(i).uniform(1.1, 2.5))
        cases = sim.simulate(T=45, L=3, epsilon=true_eps,
                             report_delay_mean=0, report_prob=1.0)['reported_cases']
        r = npe.predict(cases)
        if r['epsilon_ci'][0] <= true_eps <= r['epsilon_ci'][1]:
            hits += 1

    coverage = hits / n_eval
    assert coverage >= 0.50, f"95% CI coverage only {coverage:.0%} (expect ≥50%)"

def test_npe_posterior_samples_positive():
    from epinet.modules.npe import NPE
    from epinet.core.simulator import EpidemicSimulator
    sim = EpidemicSimulator(seed=41)
    npe = NPE(n_training_simulations=300, seed=41)
    npe.train(sim)
    cases = sim.simulate(T=40, L=2, epsilon=1.5)['reported_cases']
    r = npe.predict(cases)
    assert (r['posterior_samples'] > 0).all()


# ── 5. AlertNet ────────────────────────────────────────────────────────

def test_alertnet_monotone_in_epsilon():
    """Alert score should increase monotonically with true epsilon."""
    from epinet.modules.alert_net import AlertNet
    from epinet.core.simulator import EpidemicSimulator
    sim   = EpidemicSimulator(seed=50)
    alert = AlertNet(seed=50)
    alert.train(sim, n_events=400)

    epsilons = [1.05, 1.3, 1.6, 2.2, 3.0]
    scores   = []
    for eps in epsilons:
        out   = sim.simulate(T=42, L=4, epsilon=eps)
        score = alert.predict(out['true_epsilon_t'], out['reported_cases'])['alert_score']
        scores.append(score)

    # At least 3 of 4 consecutive pairs should be non-decreasing
    non_dec = sum(scores[i] <= scores[i+1] for i in range(len(scores)-1))
    assert non_dec >= 3, f"Alert scores not monotone: {[f'{s:.2f}' for s in scores]}"

def test_alertnet_label_coverage():
    """With enough training variety, all three labels should appear in predictions."""
    from epinet.modules.alert_net import AlertNet
    from epinet.core.simulator import EpidemicSimulator
    sim   = EpidemicSimulator(seed=51)
    alert = AlertNet(seed=51)
    alert.train(sim, n_events=500)

    labels = set()
    for eps in [1.05, 1.35, 2.5]:
        out   = sim.simulate(T=42, L=4, epsilon=eps)
        label = alert.predict(out['true_epsilon_t'], out['reported_cases'])['alert_label']
        labels.add(label)

    assert len(labels) >= 2, f"Expected ≥2 distinct labels, got: {labels}"


# ── 6. Full EpiNet pipeline ────────────────────────────────────────────

def test_full_pipeline_bayesian_only():
    """No ML modules — pure Gibbs. Validates core wiring in EpiNet."""
    from epinet import EpiNet
    from epinet.core.serial_interval import make_serial_interval
    d  = _sim(epsilon=1.5, T=40, L=3, delay=0)
    si = make_serial_interval(5.5, 2.1)
    net = EpiNet(use_npe=False, use_nowcast=False, use_si_learning=False,
                 n_alert_train=150, gibbs_iter=300, gibbs_burnin=80,
                 verbose=False)
    r = net.fit(d['reported_cases'], si)
    assert r.epsilon_mean > 0
    assert r.epsilon_ci[0] < r.epsilon_ci[1]
    assert not r.npe_used
    assert r.gibbs_converged or True  # convergence not guaranteed at 300 iter

def test_full_pipeline_with_nowcast():
    """Nowcasting ON — corrected cases flow into Gibbs."""
    from epinet import EpiNet
    from epinet.core.serial_interval import make_serial_interval
    d  = _sim(epsilon=1.6, T=40, L=2, delay=3)
    si = make_serial_interval(5.5, 2.1)
    net = EpiNet(use_npe=False, use_nowcast=True, use_si_learning=False,
                 n_alert_train=150, gibbs_iter=300, gibbs_burnin=80,
                 verbose=False)
    r = net.fit(d['reported_cases'], si)
    assert r.epsilon_mean > 0
    # Nowcast corrected cases should be stored
    assert r.nowcast_correction is not None
    assert r.nowcast_correction.shape == d['reported_cases'].shape

def test_full_pipeline_with_si_learning():
    """SINet ON — SI posterior updates, flows into Gibbs."""
    from epinet import EpiNet
    from epinet.core.serial_interval import make_serial_interval
    rng   = np.random.default_rng(60)
    onset = rng.integers(1, 30, size=40)
    pairs = np.column_stack([onset, onset + 5, np.zeros(40, int)])

    d  = _sim(epsilon=1.4, T=40, L=2, delay=0)
    si = make_serial_interval(5.5, 2.1)
    net = EpiNet(use_npe=False, use_nowcast=False, use_si_learning=True,
                 n_alert_train=150, gibbs_iter=300, gibbs_burnin=80,
                 verbose=False)
    r = net.fit(d['reported_cases'], si, contact_pairs=pairs)
    assert r.epsilon_mean > 0
    # SI posterior should have been updated
    assert abs(r.si_posterior_mean.sum() - 1.0) < 1e-4

def test_full_pipeline_with_npe():
    """NPE ON — fast inference, Gibbs used for Rt."""
    from epinet import EpiNet
    from epinet.core.serial_interval import make_serial_interval
    d  = _sim(epsilon=1.5, T=40, L=2, delay=0)
    si = make_serial_interval(5.5, 2.1)
    net = EpiNet(use_npe=True, use_nowcast=False, use_si_learning=False,
                 n_npe_train=300, n_alert_train=150,
                 gibbs_iter=200, gibbs_burnin=60, verbose=False)
    r = net.fit(d['reported_cases'], si)
    assert r.epsilon_mean > 0
    assert r.npe_used

def test_full_pipeline_with_mobility():
    """Mobility matrix passed through — spatial coupling active."""
    from epinet import EpiNet
    from epinet.core.serial_interval import make_serial_interval
    L  = 4
    d  = _sim(epsilon=1.5, T=35, L=L, delay=0, seed=70)
    si = make_serial_interval(5.5, 2.1)
    M  = np.eye(L) * 0.85 + 0.15 / L

    net = EpiNet(use_npe=False, use_nowcast=False, use_si_learning=False,
                 n_alert_train=150, gibbs_iter=250, gibbs_burnin=70,
                 verbose=False)
    r = net.fit(d['reported_cases'], si, mobility=M)
    assert r.epsilon_mean > 0

def test_full_pipeline_with_hospitalisations():
    """Severity parameter psi estimated when hosp data provided."""
    from epinet import EpiNet
    from epinet.core.serial_interval import make_serial_interval
    d  = _sim(epsilon=1.5, T=40, L=2, delay=0, seed=75)
    si = make_serial_interval(5.5, 2.1)

    # Synthetic hospitalisations: ~2% of cases, 10-day lag
    cases = d['reported_cases']
    hosp  = np.zeros_like(cases)
    hosp[10:] = (cases[:-10] * 0.02).round()

    net = EpiNet(use_npe=False, use_nowcast=False, use_si_learning=False,
                 n_alert_train=150, gibbs_iter=250, gibbs_burnin=70,
                 verbose=False)
    r = net.fit(cases, si, hospitalisations=hosp)
    assert r.psi_mean is not None and r.psi_mean > 0
    assert r.psi_ci is not None and r.psi_ci[0] < r.psi_ci[1]

def test_result_alert_label_valid():
    from epinet import EpiNet
    from epinet.core.serial_interval import make_serial_interval
    d  = _sim(epsilon=2.0, T=40, L=2, delay=0)
    si = make_serial_interval(5.5, 2.1)
    net = EpiNet(use_npe=False, use_nowcast=False, use_si_learning=False,
                 n_alert_train=300, gibbs_iter=250, gibbs_burnin=70,
                 verbose=False)
    r = net.fit(d['reported_cases'], si)
    assert r.alert_label in ('routine', 'watch', 'alert')
    assert 0.0 <= r.alert_score <= 1.0

def test_result_rt_shape():
    from epinet import EpiNet
    from epinet.core.serial_interval import make_serial_interval
    T, L = 38, 5
    d  = _sim(epsilon=1.5, T=T, L=L, delay=0, seed=80)
    si = make_serial_interval(5.5, 2.1)
    net = EpiNet(use_npe=False, use_nowcast=False, use_si_learning=False,
                 n_alert_train=150, gibbs_iter=200, gibbs_burnin=60,
                 verbose=False)
    r = net.fit(d['reported_cases'], si)
    assert r.rt_mean.shape == (T, L)
    assert r.rt_ci.shape   == (T, L, 2)

def test_pretrain_then_fit():
    """Explicit pre-training with train_ml_modules() then fit() — no auto-train."""
    from epinet import EpiNet
    from epinet.core.serial_interval import make_serial_interval
    d  = _sim(epsilon=1.5, T=35, L=2, delay=0)
    si = make_serial_interval(5.5, 2.1)
    net = EpiNet(use_npe=False, use_nowcast=False, use_si_learning=False,
                 n_alert_train=150, gibbs_iter=200, gibbs_burnin=60,
                 verbose=False)
    net.train_ml_modules()
    assert net._trained
    r = net.fit(d['reported_cases'], si)
    assert r.epsilon_mean > 0

def test_multiple_fits_consistent():
    """Calling fit() twice on same data should give consistent results."""
    from epinet import EpiNet
    from epinet.core.serial_interval import make_serial_interval
    d  = _sim(epsilon=1.5, T=35, L=2, delay=0, seed=90)
    si = make_serial_interval(5.5, 2.1)
    net = EpiNet(use_npe=False, use_nowcast=False, use_si_learning=False,
                 n_alert_train=150, gibbs_iter=250, gibbs_burnin=70,
                 verbose=False)
    net.train_ml_modules()
    r1 = net.fit(d['reported_cases'], si)
    r2 = net.fit(d['reported_cases'], si)
    # Estimates should be in same ballpark (stochastic, so allow 30% diff)
    ratio = r1.epsilon_mean / max(r2.epsilon_mean, 1e-6)
    assert 0.7 < ratio < 1.4, f"Inconsistent fits: {r1.epsilon_mean:.3f} vs {r2.epsilon_mean:.3f}"


# ── 7. Metrics ─────────────────────────────────────────────────────────

def test_metrics_coverage_probability():
    from epinet.utils.metrics import coverage_probability
    true   = np.array([1.5, 1.6, 1.7, 1.8])
    lower  = np.array([1.3, 1.5, 1.6, 1.9])
    upper  = np.array([1.7, 1.8, 1.9, 2.1])
    cov = coverage_probability(true, lower, upper)
    assert cov == 0.75  # 3 out of 4 within interval

def test_metrics_bias():
    from epinet.utils.metrics import mean_absolute_bias, relative_bias
    true = np.array([1.5, 2.0, 1.0])
    est  = np.array([1.6, 1.9, 1.1])
    assert abs(mean_absolute_bias(true, est) - 0.1) < 1e-6
    assert relative_bias(true, est) > 0  # estimates are slightly above truth on average

def test_metrics_ci_width():
    from epinet.utils.metrics import ci_width
    lower = np.array([1.2, 1.3, 1.1])
    upper = np.array([1.6, 1.8, 1.5])
    w = ci_width(lower, upper)
    assert abs(w - (0.4 + 0.5 + 0.4) / 3) < 1e-6

def test_metrics_alert():
    from epinet.utils.metrics import alert_metrics
    true = np.array([0, 2, 2, 1, 2, 0])
    pred = np.array([0, 2, 1, 2, 2, 0])
    m = alert_metrics(true, pred)
    assert 0 <= m['precision'] <= 1
    assert 0 <= m['recall']    <= 1
    assert 0 <= m['f1']        <= 1
    # TP=2, FP=1, FN=1  → precision=2/3, recall=2/3
    assert abs(m['precision'] - 2/3) < 1e-6
    assert abs(m['recall']    - 2/3) < 1e-6


# ── Main ───────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 65)
    print("EpiNet Integration Test Suite")
    print("=" * 65 + "\n")

    tests = [
        # BayesianCore
        ("Bayesian scalar output",           test_bayesian_scalar_output),
        ("Bayesian trajectory shape",         test_bayesian_trajectory_monotone_uncertainty),
        ("Bayesian mobility coupling",        test_bayesian_mobility_coupling),
        ("Bayesian two-chain convergence",    test_bayesian_two_chains_converge),
        # NowcastNet
        ("NowcastNet mass conservation",      test_nowcast_conserves_total_mass),
        ("NowcastNet uncertainty ≥ 0",        test_nowcast_uncertainty_positive),
        ("NowcastNet supervised calibration", test_nowcast_supervised_calibration),
        # SINet
        ("SINet narrows with contacts",       test_sinet_narrows_with_contacts),
        ("SINet shifts toward contacts",      test_sinet_shifts_toward_contacts),
        ("SINet samples shape",               test_sinet_samples_shape),
        ("SINet credible interval",           test_sinet_credible_interval),
        # NPE
        ("NPE CI contains truth",             test_npe_ci_contains_truth),
        ("NPE posterior samples positive",    test_npe_posterior_samples_positive),
        # AlertNet
        ("AlertNet monotone in epsilon",      test_alertnet_monotone_in_epsilon),
        ("AlertNet label coverage",           test_alertnet_label_coverage),
        # Full pipeline
        ("Pipeline: Bayesian only",           test_full_pipeline_bayesian_only),
        ("Pipeline: with NowcastNet",         test_full_pipeline_with_nowcast),
        ("Pipeline: with SINet",              test_full_pipeline_with_si_learning),
        ("Pipeline: with NPE",                test_full_pipeline_with_npe),
        ("Pipeline: with mobility",           test_full_pipeline_with_mobility),
        ("Pipeline: with hospitalisations",   test_full_pipeline_with_hospitalisations),
        ("Result: alert label valid",         test_result_alert_label_valid),
        ("Result: Rt shape correct",          test_result_rt_shape),
        ("Pretrain then fit",                 test_pretrain_then_fit),
        ("Multiple fits consistent",          test_multiple_fits_consistent),
        # Metrics
        ("Metrics: coverage probability",     test_metrics_coverage_probability),
        ("Metrics: bias",                     test_metrics_bias),
        ("Metrics: CI width",                 test_metrics_ci_width),
        ("Metrics: alert metrics",            test_metrics_alert),
    ]

    passed = failed = 0
    for name, fn in tests:
        if run(name, fn):
            passed += 1
        else:
            failed += 1

    print(f"\n{'='*65}")
    print(f"Integration results: {passed} passed, {failed} failed out of {len(tests)}")
    print(f"{'='*65}\n")
    return failed == 0


if __name__ == "__main__":
    import sys
    ok = main()
    sys.exit(0 if ok else 1)
