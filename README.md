# Hypothesis Cold Fusion Model (v1.5)

[![CI](https://github.com/daniloludgero/Hypothesis-Cold-Fusion-Model/actions/workflows/ci.yml/badge.svg)](https://github.com/daniloludgero/Hypothesis-Cold-Fusion-Model/actions/workflows/ci.yml)

A **physically grounded, SI-unit, and statistically falsifiable** dynamical modeling framework for pulsed electrochemical palladium–deuterium (Pd–D) systems, paired with a reproducible LaTeX manuscript (`paper/main.tex` → `paper/main.pdf`), an **empirical calorimetry audit engine** (`src/pdd_model/empirical.py`), a **conservative 1D cylindrical radial diffusion solver** (`src/pdd_model/radial_diffusion.py`), and a **practical identifiability suite** (`src/pdd_model/identifiability.py`).

> **Epistemic scope:** This repository makes **no** claim of proof for cold fusion / LENR. It formulates the operational-window hypothesis in explicit SI equations so that any laboratory can calibrate the conventional baseline on control runs, compare $\mathcal{H}_0$ against $\mathcal{H}_1$ via formal statistical evidence (AIC, BIC, and marginal-likelihood Bayes factors), and decisively falsify the hypothesis if its predictions fail.

## Evolution from v0 to v1.5

- **Unified SI physics (`v1.0`, `src/pdd_model/`):** Replaced the broken v0 prototype (`legacy/`) with a coupled Redlich–Kister–Lacher thermodynamic model (exact Maxwell $\alpha/\beta$ coexistence), calibrated $R/R_0(c,T)$ observable mapping, explicit pulse-edge timing jitter ($\sigma_t$), passivation and dual-role defect ODEs, and a first-principles isoperibol calorimetric energy balance (including hydride sorption enthalpy $P_{\text{sorp}}$).
- **Real falsifiability (`v1.0`):** Stage A control-only calibration (blank Joule heater + $\mathrm{H_2O}$ control) followed by Stage B blind $\mathcal{H}_0$ vs. $\mathcal{H}_1$ discrimination using block-averaged residuals and exact prior-averaged Bayes factors ($2\ln B_{10}$).
- **Empirical validation engine (`v1.1`):** Standardized CSV/TSV/XLSX ingestion (`load_empirical_run`), Stage A thermal calibration (including optional radiative loss and electrolyte-level drift), autocorrelation-adjusted Stage B blind audits with recombination upper-bound checks, and curated archival literature audits (Miskelly et al. 1989 *Science*, Fleischmann–Pons–Hawkins 1989, Berlinguette et al. 2019 *Nature*).
- **1D radial diffusion PDE (`v1.2`):** Conservative cylindrical Finite-Volume solver (`simulate_radial_1d`) with unconditionally stable Backward-Euler banded solve, exact mass conservation (`~1e-15`), lumped-limit convergence as $D_X \to \infty$, and subsurface skin-window vs. bulk-threshold comparison (`fig8_radial_diffusion.pdf`).
- **Practical identifiability (`v1.3`):** Scale-invariant $\log_{10}$ Fisher Information Matrix (FIM), Cramér–Rao bounds, VIF/collinearity analysis across sensor subsets (`V`, `T`, `R/R0`), pulsed vs. steady-DC comparison, and nonlinear Profile Likelihoods (`fig9_practical_identifiability.pdf`).
- **Raw laboratory time-series validation (`v1.4`):** Stress-tested the frozen Stage A → Stage B auditor against three unmodified verbatim ~1 Hz hardware logs from the open-source BYU Temperature Control Laboratory (`data/empirical/raw/`, Park et al. 2020 *Processes*), fixed mixed-scale radiation fitting (`x_scale="jac"`), confirmed blind null controls pass under colored noise ($\rho_1 \in [0.51, 0.75]$), mapped the real-noise detection curve, and empirically caught ramp-only / heat-only calibration traps (`fig10_real_calorimetry_audit.pdf`).
- **Physical extensions (`v1.5`):** Added exact concentric-shell parallel-conductance $(R/R_0)_\parallel$ coupling (quantifying outer-shell current shunting and naive uniform-wire inversion bias up to `0.149 D/Pd` at $R_{\mathrm{Pd}}=1.0\;\mathrm{mm}$), Faraday/evaporative electrolyte-volume conductance drift (`dUA_dmL`, `evap_rate_mL_s`), and 5-parameter FIM + exact nonlinear Profile Likelihoods with free $\eta_{\mathrm{rec}}$ and $dUA/dmL$ (`fig11_physical_extensions.pdf`).
- **Resolved sensitivity paradox:** Saltelli–Sobol global variance decomposition separates mean-output sensitivity from trajectory dispersion ($\mathrm{SD}[\bar{Q}_{\text{ex}}]$) and crossing fragility ($P_{\text{cross}}$).
- **100% reproducible manuscript:** Every number, table, and vector figure in `paper/main.pdf` (11 figures, 7 tables, 25 automated tests) is deterministically reproduced by the repository scripts.

## Repository Layout

```text
Hypothesis-Cold-Fusion-Model/
├── .github/workflows/ci.yml       # Automated pytest -v CI on Python 3.12
├── src/pdd_model/                 # Core SI physics, thermodynamics, falsification, empirical, radial_diffusion, identifiability, sensitivity, optimization, plotting
├── scripts/
│   ├── run_pipeline.py            # Master reproducible pipeline (results, figures, LaTeX tables & metrics)
│   ├── run_empirical.py           # Empirical Stage A -> Stage B calorimetry audit CLI & archival literature benchmarks
│   ├── run_real_timeseries_audit.py # Raw BYU TCLab hardware Stage A -> Stage B audit (Table 6, Fig 10)
│   ├── run_radial.py              # 1D cylindrical radial diffusion study, lumped-limit convergence & radius sweep (Fig 8)
│   ├── run_identifiability.py     # 3-param practical identifiability: FIM ablation + Profile Likelihoods (Fig 9)
│   ├── run_physical_extensions.py # v1.5 radial parallel R/R0 shunting + 5-param identifiability (Table 7, Fig 11)
│   └── build_paper.py             # Compiles paper/main.tex -> paper/main.pdf with strict log audit
├── data/empirical/
│   ├── raw/                       # Verbatim BYU TCLab hardware logs + SHA-256 PROVENANCE.md
│   └── ...                        # Standardized CSV/JSON schema and laboratory templates
├── tests/                         # Automated pytest verification suite (25 tests)
├── results/                       # Generated CSV/JSON outputs (pipeline, empirical, radial, identifiability, extensions)
├── paper/                         # LaTeX manuscript (main.tex, references.bib, generated_metrics.tex, figures/, tables/)
├── legacy/                        # Archived v0 exploratory prototypes
├── run_all.py                     # Convenience root entry point invoking scripts/run_pipeline.py
├── pyproject.toml                 # Package configuration (v1.5.0) & pytest settings
├── requirements.txt               # Python dependency pins
└── LICENSE                        # MIT License (code)
```

## Quickstart

```bash
# 1. Install dependencies and package (editable)
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# 2. Run the automated verification suite (25 tests)
pytest -v

# 3. Reproduce core benchmarks, simulations, figures, LaTeX tables & metrics
python3 run_all.py

# 4. Run empirical, raw-hardware, radial, identifiability, and v1.5 extension suites
python3 scripts/run_empirical.py --archival --export-templates
python3 scripts/run_real_timeseries_audit.py
python3 scripts/run_radial.py
python3 scripts/run_identifiability.py
python3 scripts/run_physical_extensions.py

# 5. Compile the LaTeX manuscript and audit for zero errors / undefined refs
python3 scripts/build_paper.py
```

### Empirical Calorimetry Audit (Custom Laboratory CSV/XLSX Logs)

```bash
python3 scripts/run_empirical.py \
  --heater data/empirical/template_stage_a_heater.csv \
  --h2o data/empirical/template_stage_a_h2o_control.csv \
  --test data/empirical/template_stage_b_d2o_null.csv \
  --meta data/empirical/template_metadata.json
```

For a quicker smoke run of the core simulation pipeline with reduced Monte Carlo / Sobol sample sizes:
```bash
python3 scripts/run_pipeline.py --fast
```

## Licensing

- **Software & scripts** (`src/`, `scripts/`, `tests/`, `run_all.py`): **MIT License** (see [LICENSE](LICENSE)).
- **Manuscript prose & generated figures** (`paper/`): **CC-BY 4.0**.