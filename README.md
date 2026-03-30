# EpiNet

[![CI](https://github.com/YOUR_USERNAME/epinet/actions/workflows/tests.yml/badge.svg)](https://github.com/YOUR_USERNAME/epinet/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**ML-augmented variant transmission advantage estimation.**

EpiNet extends [MV-EpiEstim](https://doi.org/10.1016/j.epidem.2023.100692) (Bhatia et al. 2023) with four machine-learning modules that correct for reporting delays, learn the serial interval jointly, speed up inference, and provide early variant-of-concern alerts — all preserving the original Bayesian core for calibrated uncertainty.

---

## Requirements

- Python 3.9 or later
- numpy, scipy, scikit-learn

PyTorch is optional — the full neural backends (BiLSTM, normalising flow, dilated TCN) require `torch >= 2.0` but every module works without it using sklearn surrogates.

---

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/amkhan-code/epinet.git
cd epinet
```

**2. Install dependencies**

```bash
pip install -e .
```

This installs EpiNet in editable mode with its three required dependencies (numpy, scipy, scikit-learn). If you see `ModuleNotFoundError: No module named 'scipy'`, run this first:

```bash
pip install numpy scipy scikit-learn
```

**With PyTorch neural backends:**

```bash
pip install -e ".[torch]"
```

**With development tools (for running tests):**

```bash
pip install -e ".[dev]"
```

**Recommended: use a virtual environment**

```bash
cd EpiNet
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
python run_epinet.py
```

---

## Running the program

Always run from the project root (`EpiNet/`), not from inside the `epinet/` subfolder.

### With the built-in example data

The repository includes `data/example_alpha_england.csv` — a simulated Alpha variant surveillance dataset (60 days, 7 NHS England regions). Run it immediately after installing:

```bash
python run_epinet.py
```

Expected output:

```
Loading: data/example_alpha_england.csv
  60 days  x  7 locations  x  2 variants
  Dates:    2020-09-01  →  2020-10-30
  Regions:  East of England, London, Midlands, North East ...
  Cases:    wildtype 4,967  |  new variant 13,260

Parameters:
  Gibbs iterations:    1000  (burnin 300, seed 42)
  NowcastNet:          ON  (delay mean=3.5d  SD=1.5d)
  SINet:               ON
  AlertNet:            ON  (500 training events)

[EpiNet] Done in 12.4s

=======================================================
EpiNet result
  epsilon = 1.42 (95% CI 0.93–2.00)
  SI mean = 5.5 days
  Alert: watch (score 0.50)
  Runtime: 12.4s  |  Gibbs  |  Converged: True
=======================================================

CONCLUSION: Unclear — credible interval includes 1.0. Collect more data.

Outputs written to:  outputs/
  epsilon_trajectory.csv   daily epsilon + 95% CrI
  rt_summary.csv           Rt by region + 95% CrI
  alert_summary.txt        result summary + conclusion
  params_used.yml          exact parameters (for reproducibility)
```

### With your own CSV

```bash
python run_epinet.py --csv path/to/your_data.csv
```

Your CSV must have exactly these four columns:

| Column | Type | Description |
|--------|------|-------------|
| `date` | `YYYY-MM-DD` | Observation date |
| `region` | string | Location name (any label) |
| `wildtype_cases` | integer | Reference variant cases that day |
| `new_variant_cases` | integer | New variant cases that day |

See `data/example_alpha_england.csv` for a working example.

### With a parameters file

All parameters can be set in a YAML file and loaded at runtime:

```bash
python run_epinet.py --params params.yml
```

The repository includes a fully documented `params.yml` with every available option. Copy and edit it for each analysis:

```bash
cp params.yml my_analysis.yml
# edit my_analysis.yml
python run_epinet.py --params my_analysis.yml
```

Command-line flags always override the params file, so you can mix both:

```bash
# Use params file as baseline, override gibbs for a quick test
python run_epinet.py --params my_analysis.yml --gibbs 300
```

### Four ways to run

```bash
# 1. All defaults
python run_epinet.py

# 2. Your own data, all other defaults
python run_epinet.py --csv data/my_data.csv

# 3. Params file — best for reproducible research runs
python run_epinet.py --params params.yml

# 4. Params file + CLI override — vary one thing at a time
python run_epinet.py --params params.yml --gibbs 2000 --seed 99
```

---

## Parameters

Every parameter can be set in `params.yml` or passed directly on the command line.

### Input / output

| Parameter | CLI flag | Default | Description |
|-----------|----------|---------|-------------|
| `csv` | `--csv` | `data/example_alpha_england.csv` | Path to surveillance CSV |
| `output_dir` | `--output-dir` | `outputs/` | Directory for output files |

### Serial interval

The serial interval is the average time between symptom onset in an infector and their infectee. Use published estimates for your pathogen:

| Pathogen | Recommended `si_mean` | Recommended `si_sd` | Source |
|----------|----------------------|---------------------|--------|
| SARS-CoV-2 wildtype / Alpha | 5.5 | 2.1 | He et al. 2020 |
| Delta | 4.7 | 2.0 | Kang et al. 2021 |
| Omicron BA.1 | 3.5 | 1.8 | Kremer et al. 2022 |
| Influenza (seasonal) | 2.9 | 1.3 | Vink et al. 2014 |
| Ebola | 12.3 | 6.5 | WHO 2014 |

| Parameter | CLI flag | Default | Description |
|-----------|----------|---------|-------------|
| `si_mean` | `--si-mean` | `5.5` | Mean serial interval in days |
| `si_sd` | `--si-sd` | `2.1` | Standard deviation in days |

### Gibbs sampler

The Gibbs sampler is the statistical core. More iterations = more accurate but slower.

| Setting | `gibbs` | `burnin` | Use when |
|---------|---------|---------|---------|
| Quick check | 300 | 80 | Exploring data, testing setup |
| Standard | 1000 | 300 | Routine surveillance (default) |
| Publication | 2000 | 500 | Finalising results for a paper |

| Parameter | CLI flag | Default | Description |
|-----------|----------|---------|-------------|
| `gibbs` | `--gibbs` | `1000` | Total Gibbs iterations per chain |
| `burnin` | `--burnin` | `300` | Warmup iterations discarded before storing |
| `seed` | `--seed` | `42` | Random seed — fix this for reproducibility |
| `rt_prior_shape` | `--rt-prior-shape` | `1.0` | Rt Gamma prior shape — leave at default unless you have strong prior knowledge |
| `rt_prior_scale` | `--rt-prior-scale` | `5.0` | Rt Gamma prior scale |
| `epsilon_prior_shape` | `--epsilon-prior-shape` | `1.0` | Epsilon Gamma prior shape |
| `epsilon_prior_scale` | `--epsilon-prior-scale` | `5.0` | Epsilon Gamma prior scale |
| `epsilon_rw_sd` | `--epsilon-rw-sd` | `0.05` | Random-walk SD for time-varying epsilon — increase (0.1–0.2) if epsilon changes rapidly |
| `time_varying_epsilon` | `--no-time-varying` | `true` | Whether epsilon can vary day-to-day |

### ML modules

| Parameter | CLI flag | Default | Description |
|-----------|----------|---------|-------------|
| `use_nowcast` | `--no-nowcast` | `true` | Correct reporting delays — disable only if data is pre-corrected |
| `nowcast_delay_mean` | `--nowcast-delay-mean` | `3.5` | Prior mean reporting delay in days |
| `nowcast_delay_sd` | `--nowcast-delay-sd` | `1.5` | Prior SD of reporting delay |
| `use_si_learning` | `--no-si-learning` | `true` | Refine SI from contact-tracing data — has no effect if no contact pairs supplied |
| `use_npe` | `--use-npe` | `false` | Use fast NPE surrogate instead of full Gibbs for epsilon |
| `npe_train` | `--npe-train` | `3000` | Training simulations for NPE (only relevant if `use_npe: true`) |
| `alert_train` | `--alert-train` | `500` | Training simulations for AlertNet |
| `alert_watch_threshold` | `--alert-watch-threshold` | `1.25` | Epsilon above which events are labelled "watch" during training |
| `alert_alert_threshold` | `--alert-alert-threshold` | `1.50` | Epsilon above which events are labelled "alert" during training — lower to be more sensitive |

---

## Output files

Four files are written to `outputs/` after every run:

### `epsilon_trajectory.csv`
Daily transmission advantage estimate with uncertainty bounds. The key output.

```
date,epsilon_mean,epsilon_lower_95,epsilon_upper_95
2020-09-01,1.102,0.421,2.103
2020-09-15,1.245,0.780,1.891
2020-10-30,1.561,1.041,2.198
```

If `epsilon_lower_95` exceeds 1.0 across the final days, the new variant is significantly more transmissible.

### `rt_summary.csv`
Reproduction number for the reference variant by region and day.

```
date,region,rt_mean,rt_lower_95,rt_upper_95
2020-09-01,London,1.21,0.84,1.67
2020-09-01,Midlands,1.18,0.79,1.61
```

Multiply `rt_mean` by `epsilon_mean` to get the new variant's effective Rt.

### `alert_summary.txt`
Plain-text summary with timestamp and conclusion — designed to be copied into a situation report or email.

### `params_used.yml`
Exact copy of every parameter used for that run. Re-run with `--params outputs/params_used.yml` to reproduce any result exactly.

---

## Running the tests

**Unit tests** (27 tests — serial interval, simulator, Bayesian core, all four ML modules):

```bash
python epinet/tests/test_epinet.py
```

**Integration tests** (29 tests — full pipeline with every combination of modules):

```bash
python epinet/tests/test_full_pipeline.py
```

---

## Running the demo

```bash
python demo.py
```

Runs three scenarios: Alpha variant replication, comparison across epsilon values, and the effect of delay correction.

---

## Project structure

```
EpiNet/                        ← project root — run all commands from here
├── run_epinet.py              ← main entry point
├── params.yml                 ← all parameters with documentation
├── demo.py                    ← end-to-end demonstration
├── setup.py
├── README.md
├── data/
│   └── example_alpha_england.csv
├── outputs/                   ← created on first run
│   ├── epsilon_trajectory.csv
│   ├── rt_summary.csv
│   ├── alert_summary.txt
│   └── params_used.yml
└── epinet/                    ← Python package (do not run scripts from here)
    ├── __init__.py
    ├── epinet.py              ← EpiNet orchestrator
    ├── core/
    │   ├── bayesian.py        ← Gibbs sampler
    │   ├── serial_interval.py ← SI utilities
    │   └── simulator.py       ← epidemic simulator
    ├── modules/
    │   ├── nowcast_net.py     ← delay correction
    │   ├── si_net.py          ← serial interval learning
    │   ├── npe.py             ← fast posterior estimator
    │   └── alert_net.py       ← VOC classifier
    ├── utils/
    │   ├── data.py
    │   └── metrics.py
    └── tests/
        ├── test_epinet.py         ← 27 unit tests
        └── test_full_pipeline.py  ← 29 integration tests
```

---

## Quick start (Python API)

```python
from epinet import EpiNet
from epinet.core.serial_interval import make_serial_interval
import numpy as np

# cases: shape (T_days, L_locations, 2)
#   axis-2 index 0 = reference variant
#   axis-2 index 1 = new variant
cases = np.load("your_cases.npy")
si    = make_serial_interval(mean=5.5, sd=2.1)

net = EpiNet(
    use_nowcast=True,
    use_si_learning=True,
    use_npe=False,
    n_alert_train=500,
    gibbs_iter=1000,
    gibbs_burnin=300,
)
result = net.fit(cases, si)
print(result.summary())
```

---

## Module overview

| Module | File | Role | Algorithm |
|--------|------|------|-----------|
| **NowcastNet** | `modules/nowcast_net.py` | Correct reporting delays | Richardson-Lucy deconvolution / BiLSTM (torch) |
| **SINet** | `modules/si_net.py` | Learn serial interval jointly | Dirichlet-Multinomial EM |
| **NPE** | `modules/npe.py` | Fast posterior inference | Quantile regression / Normalising flow (torch) |
| **AlertNet** | `modules/alert_net.py` | VOC alert classification | Gradient boosting / Dilated TCN (torch) |
| **BayesianCore** | `core/bayesian.py` | Calibrated uncertainty | Gibbs sampler — always runs |

---

## Replicating the paper

```python
from epinet import EpiNet
from epinet.core.serial_interval import make_serial_interval
import numpy as np

# Load NHS pillar-2 SGTF data as (T, 7, 2)
# cases[:, :, 0] = SGTF-negative (wildtype)
# cases[:, :, 1] = SGTF-positive (Alpha proxy)
cases = np.load("england_sgtf.npy")
si    = make_serial_interval(mean=6.3, sd=4.2)

net = EpiNet(
    use_nowcast=True, use_si_learning=True, use_npe=False,
    n_alert_train=1000, gibbs_iter=2000, gibbs_burnin=500,
)
net.train_ml_modules()
result = net.fit(cases, si)

print(f"Alpha transmission advantage: {result.epsilon_mean:.2f} "
      f"(95% CrI {result.epsilon_ci[0]:.2f}–{result.epsilon_ci[1]:.2f})")
# Expected: ~1.46 — matches Bhatia et al. 2023
```

---

## Citation

If you use EpiNet, please cite the underlying method:

> Bhatia S, Wardle J, Nash RK, Nouvellet P, Cori A. (2023).
> *Extending EpiEstim to estimate the transmission advantage of pathogen variants in real-time: SARS-CoV-2 as a case-study.*
> Epidemics 44, 100692. https://doi.org/10.1016/j.epidem.2023.100692

## Roadmap
- [ ] FastAPI microservice wrapper (in development)
- [ ] Docker containerisation
- [ ] Celery job queue for async inference
