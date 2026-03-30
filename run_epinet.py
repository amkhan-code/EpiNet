"""
run_epinet.py  —  EpiNet command-line entry point
--------------------------------------------------
Run from the project root after:  pip install -e .

Usage
-----
  # Use built-in defaults
  python run_epinet.py

  # Load a parameters file
  python run_epinet.py --params params.yml

  # Override any parameter on the command line
  python run_epinet.py --params params.yml --gibbs 2000 --csv data/my_data.csv

  # Command-line values always override the params file

Parameter file
--------------
  See params.yml for all options with documentation.
  Format is YAML (pip install pyyaml if not already installed).

Required CSV columns
--------------------
  date               ISO date string, e.g. 2020-09-01
  region             location name (any string)
  wildtype_cases     integer — reference variant cases that day
  new_variant_cases  integer — new variant cases that day

Outputs (written to --output-dir)
----------------------------------
  epsilon_trajectory.csv   daily epsilon with 95% credible interval
  rt_summary.csv           Rt by region and day with 95% credible interval
  alert_summary.txt        plain-text result summary
  params_used.yml          exact parameters used (for reproducibility)
"""

import argparse
import csv
import os
import sys
from datetime import datetime

import numpy as np


# ── Parameter loading ──────────────────────────────────────────────────────────

DEFAULTS = {
    "csv":                    "data/example_alpha_england.csv",
    "output_dir":             "outputs",
    "si_mean":                5.5,
    "si_sd":                  2.1,
    "gibbs":                  1000,
    "burnin":                 300,
    "seed":                   42,
    "rt_prior_shape":         1.0,
    "rt_prior_scale":         5.0,
    "epsilon_prior_shape":    1.0,
    "epsilon_prior_scale":    5.0,
    "epsilon_rw_sd":          0.05,
    "use_nowcast":            True,
    "nowcast_delay_mean":     3.5,
    "nowcast_delay_sd":       1.5,
    "use_si_learning":        True,
    "use_npe":                False,
    "npe_train":              3000,
    "alert_train":            500,
    "alert_watch_threshold":  1.25,
    "alert_alert_threshold":  1.50,
    "time_varying_epsilon":   True,
}


def load_yaml(path: str) -> dict:
    """Load a YAML params file. Falls back gracefully if pyyaml not installed."""
    try:
        import yaml
    except ImportError:
        print("WARNING: pyyaml not installed — cannot load params file.")
        print("         Install with:  pip install pyyaml")
        print("         Continuing with defaults.\n")
        return {}

    with open(path) as f:
        data = yaml.safe_load(f) or {}

    # Strip comments and None values
    return {k: v for k, v in data.items() if v is not None}


def build_params(args) -> dict:
    """
    Merge parameters: defaults → params file → CLI overrides.
    CLI values always win.
    """
    p = dict(DEFAULTS)

    # Layer 1: params file
    if args.params:
        if not os.path.exists(args.params):
            print(f"ERROR: params file not found — {args.params}")
            sys.exit(1)
        file_params = load_yaml(args.params)
        p.update(file_params)
        print(f"Loaded params from: {args.params}")

    # Layer 2: CLI overrides (only apply if explicitly set by user)
    cli_map = {
        "csv":                   args.csv,
        "output_dir":            args.output_dir,
        "si_mean":               args.si_mean,
        "si_sd":                 args.si_sd,
        "gibbs":                 args.gibbs,
        "burnin":                args.burnin,
        "seed":                  args.seed,
        "rt_prior_shape":        args.rt_prior_shape,
        "rt_prior_scale":        args.rt_prior_scale,
        "epsilon_prior_shape":   args.epsilon_prior_shape,
        "epsilon_prior_scale":   args.epsilon_prior_scale,
        "epsilon_rw_sd":         args.epsilon_rw_sd,
        "nowcast_delay_mean":    args.nowcast_delay_mean,
        "nowcast_delay_sd":      args.nowcast_delay_sd,
        "use_npe":               args.use_npe,
        "npe_train":             args.npe_train,
        "alert_train":           args.alert_train,
        "alert_watch_threshold": args.alert_watch_threshold,
        "alert_alert_threshold": args.alert_alert_threshold,
    }
    # Boolean flags: only override if explicitly passed
    if args.no_nowcast:      cli_map["use_nowcast"]          = False
    if args.no_si_learning:  cli_map["use_si_learning"]      = False
    if args.no_time_varying: cli_map["time_varying_epsilon"]  = False

    for key, val in cli_map.items():
        if val is not None:
            p[key] = val

    return p


def save_params(p: dict, path: str):
    """Save the exact parameters used to a YAML file for reproducibility."""
    try:
        import yaml
        with open(path, "w") as f:
            yaml.dump(p, f, default_flow_style=False, sort_keys=True)
    except ImportError:
        # Fall back to plain text if pyyaml not available
        with open(path, "w") as f:
            f.write("# Parameters used\n")
            for k, v in sorted(p.items()):
                f.write(f"{k}: {v}\n")


# ── Data loading ───────────────────────────────────────────────────────────────

def load_csv(path: str):
    """
    Load surveillance CSV into (T, L, 2) numpy array.

    Returns
    -------
    cases   : np.ndarray shape (T, L, 2)
    dates   : list[str] length T
    regions : list[str] length L
    """
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    if not rows:
        raise ValueError(f"CSV is empty: {path}")

    required = {"date", "region", "wildtype_cases", "new_variant_cases"}
    missing  = required - set(rows[0].keys())
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}\n"
            f"  Found:    {set(rows[0].keys())}\n"
            f"  Required: {required}"
        )

    dates   = sorted(set(r["date"]   for r in rows))
    regions = sorted(set(r["region"] for r in rows))
    T, L    = len(dates), len(regions)

    date_idx   = {d: i for i, d in enumerate(dates)}
    region_idx = {r: i for i, r in enumerate(regions)}

    cases = np.zeros((T, L, 2), dtype=float)
    for row in rows:
        t = date_idx[row["date"]]
        l = region_idx[row["region"]]
        cases[t, l, 0] = float(row["wildtype_cases"])
        cases[t, l, 1] = float(row["new_variant_cases"])

    return cases, dates, regions


# ── CLI definition ─────────────────────────────────────────────────────────────

def build_parser():
    parser = argparse.ArgumentParser(
        description="Run EpiNet on a surveillance CSV",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="All parameters can also be set in a YAML file: --params params.yml",
    )

    # Params file
    parser.add_argument("--params", metavar="FILE",
        help="YAML parameters file (values overridden by CLI flags)")

    # Input / output
    io = parser.add_argument_group("input / output")
    io.add_argument("--csv",        metavar="FILE",
        help="Surveillance CSV (default: data/example_alpha_england.csv)")
    io.add_argument("--output-dir", metavar="DIR", dest="output_dir",
        help="Directory for output files (default: outputs/)")

    # Serial interval
    si = parser.add_argument_group("serial interval")
    si.add_argument("--si-mean",  type=float, metavar="DAYS", dest="si_mean",
        help="Mean serial interval in days (default: 5.5)")
    si.add_argument("--si-sd",    type=float, metavar="DAYS", dest="si_sd",
        help="SD of serial interval in days (default: 2.1)")

    # Gibbs sampler
    g = parser.add_argument_group("Gibbs sampler")
    g.add_argument("--gibbs",              type=int,   metavar="N",
        help="Total Gibbs iterations per chain (default: 1000)")
    g.add_argument("--burnin",             type=int,   metavar="N",
        help="Warmup iterations to discard (default: 300)")
    g.add_argument("--seed",               type=int,   metavar="N",
        help="Random seed for reproducibility (default: 42)")
    g.add_argument("--rt-prior-shape",     type=float, metavar="A", dest="rt_prior_shape",
        help="Rt Gamma prior shape a (default: 1.0)")
    g.add_argument("--rt-prior-scale",     type=float, metavar="B", dest="rt_prior_scale",
        help="Rt Gamma prior scale b (default: 5.0)")
    g.add_argument("--epsilon-prior-shape",type=float, metavar="C", dest="epsilon_prior_shape",
        help="Epsilon Gamma prior shape c (default: 1.0)")
    g.add_argument("--epsilon-prior-scale",type=float, metavar="D", dest="epsilon_prior_scale",
        help="Epsilon Gamma prior scale d (default: 5.0)")
    g.add_argument("--epsilon-rw-sd",      type=float, metavar="S", dest="epsilon_rw_sd",
        help="Random-walk SD for time-varying epsilon (default: 0.05)")
    g.add_argument("--no-time-varying",    action="store_true",     dest="no_time_varying",
        help="Assume epsilon is constant (not time-varying)")

    # ML modules
    ml = parser.add_argument_group("ML modules")
    ml.add_argument("--no-nowcast",         action="store_true", dest="no_nowcast",
        help="Disable NowcastNet delay correction")
    ml.add_argument("--nowcast-delay-mean", type=float, metavar="D", dest="nowcast_delay_mean",
        help="Prior mean reporting delay in days (default: 3.5)")
    ml.add_argument("--nowcast-delay-sd",   type=float, metavar="D", dest="nowcast_delay_sd",
        help="Prior SD of reporting delay (default: 1.5)")
    ml.add_argument("--no-si-learning",     action="store_true", dest="no_si_learning",
        help="Disable SINet serial interval learning")
    ml.add_argument("--use-npe",            action="store_true", dest="use_npe",
        help="Use NPE surrogate for faster inference")
    ml.add_argument("--npe-train",          type=int, metavar="N", dest="npe_train",
        help="Training simulations for NPE (default: 3000)")
    ml.add_argument("--alert-train",        type=int, metavar="N", dest="alert_train",
        help="Training simulations for AlertNet (default: 500)")
    ml.add_argument("--alert-watch-threshold", type=float, metavar="E",
        dest="alert_watch_threshold",
        help="Epsilon above which training events are labelled 'watch' (default: 1.25)")
    ml.add_argument("--alert-alert-threshold", type=float, metavar="E",
        dest="alert_alert_threshold",
        help="Epsilon above which training events are labelled 'alert' (default: 1.50)")

    return parser


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = build_parser()
    args   = parser.parse_args()
    p      = build_params(args)

    # ── Load CSV ───────────────────────────────────────────────────────
    print(f"\nLoading: {p['csv']}")
    if not os.path.exists(p["csv"]):
        print(f"ERROR: file not found — {p['csv']}")
        print("\nUsage:")
        print("  python run_epinet.py                          # built-in example")
        print("  python run_epinet.py --csv path/to/data.csv  # your own data")
        print("  python run_epinet.py --params params.yml     # from params file")
        sys.exit(1)

    cases, dates, regions = load_csv(p["csv"])
    T, L, _ = cases.shape

    print(f"  {T} days  x  {L} locations  x  2 variants")
    print(f"  Dates:    {dates[0]}  →  {dates[-1]}")
    print(f"  Regions:  {', '.join(regions[:4])}" + (" ..." if L > 4 else ""))
    print(f"  Cases:    wildtype {int(cases[:,:,0].sum()):,}  |  "
          f"new variant {int(cases[:,:,1].sum()):,}")

    # ── Serial interval ────────────────────────────────────────────────
    from epinet.core.serial_interval import make_serial_interval
    si = make_serial_interval(mean=p["si_mean"], sd=p["si_sd"])
    print(f"\nSerial interval:  mean={p['si_mean']}d   SD={p['si_sd']}d")

    # ── Run EpiNet ─────────────────────────────────────────────────────
    from epinet import EpiNet
    from epinet.modules.nowcast_net import NowcastNet
    from epinet.modules.alert_net   import AlertNet

    print(f"\nParameters:")
    print(f"  Gibbs iterations:    {p['gibbs']}  (burnin {p['burnin']}, seed {p['seed']})")
    print(f"  Rt prior:            Gamma(shape={p['rt_prior_shape']}, scale={p['rt_prior_scale']})")
    print(f"  Epsilon prior:       Gamma(shape={p['epsilon_prior_shape']}, scale={p['epsilon_prior_scale']})")
    print(f"  Epsilon random walk: SD={p['epsilon_rw_sd']}  time-varying={p['time_varying_epsilon']}")
    print(f"  NowcastNet:          {'ON' if p['use_nowcast'] else 'OFF'}"
          + (f"  (delay mean={p['nowcast_delay_mean']}d  SD={p['nowcast_delay_sd']}d)"
             if p["use_nowcast"] else ""))
    print(f"  SINet:               {'ON' if p['use_si_learning'] else 'OFF'}")
    print(f"  NPE:                 {'ON' if p['use_npe'] else 'OFF'}"
          + (f"  ({p['npe_train']} training sims)" if p["use_npe"] else ""))
    print(f"  AlertNet:            ON  ({p['alert_train']} training events, "
          f"thresholds watch={p['alert_watch_threshold']} alert={p['alert_alert_threshold']})")
    print()

    # Patch alert thresholds into AlertNet before EpiNet instantiates it
    _orig_alert_init = AlertNet.__init__
    def _patched_alert_init(self, *a, **kw):
        kw.setdefault("watch_threshold", p["alert_watch_threshold"])
        kw.setdefault("alert_threshold", p["alert_alert_threshold"])
        _orig_alert_init(self, *a, **kw)
    AlertNet.__init__ = _patched_alert_init

    # Patch NowcastNet delay prior
    _orig_nc_init = NowcastNet.__init__
    def _patched_nc_init(self, *a, **kw):
        kw.setdefault("delay_mean", p["nowcast_delay_mean"])
        kw.setdefault("delay_sd",   p["nowcast_delay_sd"])
        _orig_nc_init(self, *a, **kw)
    NowcastNet.__init__ = _patched_nc_init

    net = EpiNet(
        use_npe              = p["use_npe"],
        use_nowcast          = p["use_nowcast"],
        use_si_learning      = p["use_si_learning"],
        time_varying_epsilon = p["time_varying_epsilon"],
        n_npe_train          = p["npe_train"],
        n_alert_train        = p["alert_train"],
        gibbs_iter           = p["gibbs"],
        gibbs_burnin         = p["burnin"],
        seed                 = p["seed"],
        verbose              = True,
    )

    # Patch Gibbs prior parameters
    net.bayes.a        = p["rt_prior_shape"]
    net.bayes.b        = p["rt_prior_scale"]
    net.bayes.c        = p["epsilon_prior_shape"]
    net.bayes.d        = p["epsilon_prior_scale"]
    net.bayes.sigma_rw = p["epsilon_rw_sd"]

    result = net.fit(cases, si)

    # ── Print result ───────────────────────────────────────────────────
    print()
    print("=" * 55)
    print(result.summary())
    print("=" * 55)

    # Interpretation hint
    lo, hi = result.epsilon_ci
    if lo > 1.0:
        verdict = "CONCLUSION: New variant is significantly MORE transmissible (lower CI > 1.0)"
    elif hi < 1.0:
        verdict = "CONCLUSION: New variant is significantly LESS transmissible (upper CI < 1.0)"
    else:
        verdict = "CONCLUSION: Unclear — credible interval includes 1.0. Collect more data."
    print(f"\n{verdict}")

    # ── Save outputs ───────────────────────────────────────────────────
    os.makedirs(p["output_dir"], exist_ok=True)

    # Epsilon trajectory
    traj_path = os.path.join(p["output_dir"], "epsilon_trajectory.csv")
    with open(traj_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "epsilon_mean", "epsilon_lower_95", "epsilon_upper_95"])
        for i, dt in enumerate(dates):
            w.writerow([
                dt,
                round(float(result.epsilon_trajectory[i]),       4),
                round(float(result.epsilon_trajectory_ci[i, 0]), 4),
                round(float(result.epsilon_trajectory_ci[i, 1]), 4),
            ])

    # Rt by region
    rt_path = os.path.join(p["output_dir"], "rt_summary.csv")
    with open(rt_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "region", "rt_mean", "rt_lower_95", "rt_upper_95"])
        for i, dt in enumerate(dates):
            for j, reg in enumerate(regions):
                w.writerow([
                    dt, reg,
                    round(float(result.rt_mean[i, j]),   4),
                    round(float(result.rt_ci[i, j, 0]),  4),
                    round(float(result.rt_ci[i, j, 1]),  4),
                ])

    # Alert summary
    alert_path = os.path.join(p["output_dir"], "alert_summary.txt")
    with open(alert_path, "w") as f:
        f.write(f"EpiNet alert summary\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write(f"Input:     {p['csv']}\n\n")
        f.write(result.summary() + "\n\n")
        f.write(verdict + "\n")

    # Params snapshot (reproducibility)
    params_path = os.path.join(p["output_dir"], "params_used.yml")
    save_params(p, params_path)

    print(f"\nOutputs written to:  {p['output_dir']}/")
    print(f"  epsilon_trajectory.csv   daily epsilon + 95% CrI")
    print(f"  rt_summary.csv           Rt by region + 95% CrI")
    print(f"  alert_summary.txt        result summary + conclusion")
    print(f"  params_used.yml          exact parameters (for reproducibility)")
    print()


if __name__ == "__main__":
    main()
