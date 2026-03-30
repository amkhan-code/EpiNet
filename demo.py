"""
demo.py  —  EpiNet end-to-end demonstration
--------------------------------------------
Replicates the Alpha variant analysis from Bhatia et al. (2023)
using synthetic data, then runs two further scenario comparisons.

Run from the project root after  pip install -e .

    python demo.py
"""

import numpy as np
from epinet import EpiNet
from epinet.core.simulator import EpidemicSimulator
from epinet.core.serial_interval import make_serial_interval


def demo_alpha_replication():
    print("\n" + "=" * 60)
    print("Demo 1 — replicating Alpha vs wildtype (England)")
    print("=" * 60)

    sim  = EpidemicSimulator(seed=2020)
    data = sim.simulate(
        T=60, L=7, epsilon=1.46, rt_base=1.1,
        si_mean=6.3, si_sd=4.2,
        report_delay_mean=3.0, report_prob=0.7, seed_cases=5,
    )
    si = make_serial_interval(mean=6.3, sd=4.2)

    print(f"  True epsilon:      {data['true_epsilon']}")
    print(f"  Total cases:       {int(data['reported_cases'].sum()):,}")
    print(f"  New variant share: {data['reported_cases'][:,:,1].sum()/data['reported_cases'].sum():.1%}")

    net = EpiNet(
        use_npe=False, use_nowcast=True, use_si_learning=True,
        n_alert_train=500, gibbs_iter=1000, gibbs_burnin=300, verbose=True,
    )
    result = net.fit(data["reported_cases"], si)
    print("\n" + result.summary())

    lo, hi = result.epsilon_ci
    within = lo <= data["true_epsilon"] <= hi
    print(f"  True epsilon {data['true_epsilon']} within 95% CrI [{lo:.3f}–{hi:.3f}]: {'YES' if within else 'NO'}")


def demo_scenario_comparison():
    print("\n" + "=" * 60)
    print("Demo 2 — comparison across epsilon values")
    print("=" * 60)

    sim = EpidemicSimulator(seed=42)
    si  = make_serial_interval(5.5, 2.1)

    scenarios = [
        ("Near-neutral  (ε=1.05)", 1.05),
        ("Moderate      (ε=1.4)",  1.40),
        ("Strong        (ε=1.8)",  1.80),
        ("Alpha-like    (ε=2.0)",  2.00),
    ]

    print(f"\n  {'Scenario':<25} {'True ε':>7} {'Est ε':>7} {'95% CrI':>16} {'Alert':>8}")
    print("  " + "-" * 68)

    for label, true_eps in scenarios:
        data = sim.simulate(T=45, L=4, epsilon=true_eps, report_delay_mean=2)
        net  = EpiNet(use_npe=False, use_nowcast=False, use_si_learning=False,
                      n_alert_train=200, gibbs_iter=500, gibbs_burnin=150, verbose=False)
        r    = net.fit(data["reported_cases"], si)
        lo, hi = r.epsilon_ci
        print(f"  {label:<25} {true_eps:>7.2f} {r.epsilon_mean:>7.3f}  "
              f"[{lo:.3f}–{hi:.3f}]  {r.alert_label:>8}")


def demo_nowcast_effect():
    print("\n" + "=" * 60)
    print("Demo 3 — effect of delay correction")
    print("=" * 60)

    sim      = EpidemicSimulator(seed=99)
    si       = make_serial_interval(5.5, 2.1)
    true_eps = 1.5
    data     = sim.simulate(T=50, L=3, epsilon=true_eps, report_delay_mean=4.0)

    print(f"\n  True epsilon: {true_eps}   |   Reporting delay: 4 days\n")

    for label, nowcast in [("Without NowcastNet", False), ("With NowcastNet", True)]:
        net = EpiNet(use_npe=False, use_nowcast=nowcast, use_si_learning=False,
                     n_alert_train=200, gibbs_iter=500, gibbs_burnin=150, verbose=False)
        r   = net.fit(data["reported_cases"], si)
        lo, hi = r.epsilon_ci
        err = abs(r.epsilon_mean - true_eps) / true_eps
        print(f"  {label:25s}: ε = {r.epsilon_mean:.3f} [{lo:.3f}–{hi:.3f}]  "
              f"(rel error {err:.1%})")


if __name__ == "__main__":
    demo_alpha_replication()
    demo_scenario_comparison()
    demo_nowcast_effect()
    print("\nDemo complete.\n")
