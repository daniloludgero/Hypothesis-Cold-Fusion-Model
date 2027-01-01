# Hypothesis Cold Fusion Model (v1.3)

A **physically grounded, SI-unit, and statistically falsifiable** dynamical modeling framework for pulsed electrochemical palladium–deuterium (Pd–D) systems, paired with a reproducible LaTeX manuscript (`paper/main.tex` → `paper/main.pdf`), an **empirical calorimetry audit engine** (`src/pdd_model/empirical.py`), a **conservative 1D cylindrical radial diffusion solver** (`src/pdd_model/radial_diffusion.py`), and a **practical identifiability suite** (`src/pdd_model/identifiability.py`).

> **Epistemic scope:** This repository makes **no** claim of proof for cold fusion / LENR. It formulates the operational-window hypothesis in explicit SI equations so that any laboratory can calibrate the conventional baseline on control runs, compare $\mathcal{H}_0$ against $\mathcal{H}_1$ via formal statistical evidence (AIC, BIC, and marginal-likelihood Bayes factors), and decisively falsify the hypothesis if its predictions fail.

## What Changed from v0 to v1.3

- **Unified SI physics (`src/pdd_model/`):** Replaced the broken v0 prototype (`legacy/`) with a coupled Redlich–Kister–Lacher thermodynamic model (exact Maxwell $\alpha/\beta$ coexistence), calibrated $R/R_0(c,T)$ observable mapping, explicit pulse-edge timing jitter ($\sigma_t$), passivation and dual-role defect ODEs, and a first-principles isoperibol calorimetric energy balance (including hydride sorption enthalpy $P_{\text{sorp}}$).
- **Real falsifiability:** Stage A control-only calibration (blank Joule heater + $\mathrm{H_2O}$ control) followed by Stage B blind $\mathcal{H}_0$ vs. $\mathcal{H}_1$ discrimination using block-averaged residuals and exact prior-averaged Bayes factors ($2\ln B_{10}$).
- **Empirical validation engine (`v1.1`):** Standardized CSV/TSV/XLSX ingestion (`load_empirical_run`), Stage A thermal calibration (including optional radiative loss and electrolyte-level drift), autocorrelation-adjusted Stage B blind audits with recombination upper-bound checks, and curated archival literature audits (Miskelly et al. 1989 *Science*, Fleischmann–Pons–Hawkins 1989, Berlinguette et al. 2019 *Nature*).
- **1D radial diffusion PDE (`v1.2`):** Conservative cylindrical Finite-Volume solver (`simulate_radial_1d`) with unconditionally stable Backward-Euler banded solve, exact mass conservation (`~1e-15`), lumped-limit convergence as $D_X \to \infty$, and subsurface skin-window vs. bulk-threshold comparison (`fig8_radial_diffusion.pdf`).
- **Practical identifiability (`v1.3`):** Scale-invariant $\log_{10}$ Fisher Information Matrix (FIM), Cramér–Rao bounds, VIF/collinearity analysis across sensor subsets (`V`, `T`, `R/R0`), pulsed vs. steady-DC comparison, and nonlinear Profile Likelihoods (`fig9_practical_identifiability.pdf`).
- **Resolved sensitivity paradox:** Saltelli–Sobol global variance decomposition separates mean-output sensitivity from trajectory dispersion ($\mathrm{SD}[\bar{Q}_{\text{ex}}]$) and crossing fragility ($P_{\text{cross}}$).
- **100% reproducible manuscript:** Every number, table, and vector figure in `paper/main.pdf` is auto-generated directly from `python3 run_all.py`.

## Repository Layout

```text
Hypothesis-Cold-Fusion-Model/
├── src/pdd_model/           # Core SI physics, thermodynamics, falsification, empirical, radial_diffusion, identifiability, sensitivity, optimization, plotting
├── scripts/
│   ├── run_pipeline.py      # Master reproducible pipeline (results, figures, LaTeX tables & metrics)
│   ├── run_empirical.py     # Empirical Stage A -> Stage B calorimetry audit CLI & archival literature benchmarks
│   ├── run_radial.py        # 1D cylindrical radial diffusion study, lumped-limit convergence & radius sweep
│   ├── run_identifiability.py # Practical identifiability (FIM ablation + Profile Likelihoods)
│   └── build_paper.py       # Compiles paper/main.tex -> paper/main.pdf with strict log audit
├── data/empirical/          # Standardized CSV/JSON schema and laboratory templates
├── tests/                   # Automated pytest verification suite
├── results/                 # Generated CSV/JSON outputs from pipeline, empirical, radial, and identifiability runs
├── paper/                   # LaTeX manuscript (main.tex, references.bib, generated_metrics.tex, figures/, tables/)
├── legacy/                  # Archived v0 exploratory prototypes (including artistic JWST/NASA helpers)
├── run_all.py               # Convenience root entry point invoking scripts/run_pipeline.py
├── pyproject.toml           # Package configuration & pytest settings
├── requirements.txt         # Python dependency pins
└── LICENSE                  # MIT License (code)
```

## Quickstart

```bash
# 1. Install dependencies and package (editable)
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# 2. Run the automated verification suite
pytest -v

# 3. Reproduce all benchmarks, simulations, figures, LaTeX tables & metrics
python3 run_all.py

# 4. Compile the LaTeX manuscript and audit for zero errors / undefined refs
python3 scripts/build_paper.py
```

### Empirical Calorimetry Audit (Laboratory CSV/XLSX & Archival Benchmarks)

```bash
# Run curated archival literature audit + export laboratory CSV/JSON templates
python3 scripts/run_empirical.py --archival --export-templates

# Run a frozen Stage A -> Stage B blind audit on laboratory logs (see data/empirical/README.md)
python3 scripts/run_empirical.py \
  --heater data/empirical/template_stage_a_heater.csv \
  --h2o data/empirical/template_stage_a_h2o_control.csv \
  --test data/empirical/template_stage_b_d2o_null.csv \
  --meta data/empirical/template_metadata.json
```

For a quicker smoke run of the full simulation pipeline with reduced Monte Carlo / Sobol sample sizes, run:
```bash
python3 scripts/run_pipeline.py --fast
```

## Licensing

- **Software & scripts** (`src/`, `scripts/`, `tests/`, `run_all.py`): **MIT License** (see [LICENSE](LICENSE)).
- **Manuscript prose & generated figures** (`paper/`): **CC-BY 4.0**.