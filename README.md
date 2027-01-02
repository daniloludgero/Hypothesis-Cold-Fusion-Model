# Hypothesis Cold Fusion Model (v1.5)


> **Revision in progress:** Loading is now resolved across the cathode radius in every simulation (32 shells). The earlier lumped model is still available with `ModelParams(n_shells=1)`. It overstates the nominal source power about fourfold and is kept only for comparison. The uptake kinetics apply a one-electron-per-atom charge ceiling. The manuscript figures and numerical results have been recalculated for the radial, charge-constrained model. The revised sensitivity and identifiability estimates differ from the earlier values. The gas balance now limits recombination by instantaneous hydrogen and oxygen availability, assuming no gas storage or external supply. The calorimetric equation accounts for full water-splitting enthalpy and hydride sorption relative to gas. These assumptions require experimental validation. Additive concentration process noise is unavailable until its energy and charge accounting are modeled consistently.

[![CI](https://github.com/daniloludgero/Hypothesis-Cold-Fusion-Model/actions/workflows/ci.yml/badge.svg)](https://github.com/daniloludgero/Hypothesis-Cold-Fusion-Model/actions/workflows/ci.yml)

A **physically grounded, SI-unit, and statistically falsifiable** dynamical modeling framework for pulsed electrochemical palladium–deuterium (Pd–D) systems, paired with a reproducible LaTeX manuscript (`paper/main.tex` → `paper/main.pdf`), an **empirical calorimetry audit engine** (`src/pdd_model/empirical.py`), **radial diffusion in the cathode** (`src/pdd_model/transport.py`), and a **practical identifiability suite** (`src/pdd_model/identifiability.py`).

> **Epistemic scope:** This repository makes **no** claim of proof for cold fusion / LENR. It formulates the operational-window hypothesis in explicit SI equations so that any laboratory can calibrate the conventional baseline on control runs, compare $\mathcal{H}_0$ against $\mathcal{H}_1$ via formal statistical evidence (AIC, BIC, and marginal-likelihood Bayes factors), and decisively falsify the hypothesis if its predictions fail.

## Evolution from v0 to v1.5

- **Unified SI physics (`v1.0`, `src/pdd_model/`):** Replaced the broken v0 prototype (`legacy/`) with a coupled Redlich–Kister–Lacher thermodynamic model (exact Maxwell $\alpha/\beta$ coexistence), calibrated $R/R_0(c,T)$ observable mapping, explicit pulse-edge timing jitter ($\sigma_t$), passivation and dual-role defect ODEs, and a first-principles isoperibol calorimetric energy balance (including hydride sorption enthalpy $P_{\text{sorp}}$).
- **Real falsifiability (`v1.0`):** Stage A control-only calibration (blank Joule heater + $\mathrm{H_2O}$ control) followed by Stage B blind $\mathcal{H}_0$ vs. $\mathcal{H}_1$ discrimination using measured current and voltage, block-averaged residuals, marginalization over recombination and heat-loss uncertainty, a paired $\mathrm{H_2O}$ control, and prior-averaged Bayes factors ($2\ln B_{10}$). `scripts/run_stage_b_robustness.py` reports false-positive and detection rates when conventional errors escape Stage A; large changes between the control and the test run can still produce false detections.
- **Empirical validation engine (`v1.1`):** Standardized CSV/TSV/XLSX ingestion (`load_empirical_run`), Stage A thermal calibration (including optional radiative loss and electrolyte-level drift), autocorrelation-adjusted Stage B blind audits with recombination upper-bound checks, and curated archival literature audits (Miskelly et al. 1989 *Science*, Fleischmann–Pons–Hawkins 1989, Berlinguette et al. 2019 *Nature*).
- **Radial diffusion (`v1.2`, now the main model):** Finite-volume diffusion in a cylinder, advanced exactly within each time step and coupled to uptake, resistance and the source law. `radial_diffusion.py` adds profiles and diagnostics, and `run_radial.py` checks convergence, cathode radius, diffusivity and the adequacy of the lumped model (`fig8_radial_diffusion.pdf`).
- **Practical identifiability (`v1.3`):** Scale-invariant $\log_{10}$ Fisher Information Matrix (FIM), Cramér–Rao bounds, VIF/collinearity analysis across sensor subsets (`V`, `T`, `R/R0`), pulsed vs. steady-DC comparison, and nonlinear Profile Likelihoods (`fig9_practical_identifiability.pdf`).
- **Moving phase boundary:** `ModelParams(transport="front")` or `"front_thermo"` replaces Fickian diffusion by a flux potential that is flat inside the miscibility gap. `run_moving_front.py` reports the predictions and what happens when such a cell is analysed with the Fickian model. Fickian diffusion remains the reference case.
- **Heater records (`v1.4`):** Applies the auditor to three ~1 Hz logs from the BYU Temperature Control Laboratory (`data/empirical/raw/`, Park et al. 2020, *Computers & Chemical Engineering*) and compares how six thermal models transfer from calibration to held-out data (`src/pdd_model/heater_transfer.py`). In the long record every model leaves an apparent excess of 80 to 206 mW. The evidence calculation estimates the noise variance from the data, and with fewer than two effective samples a withheld 350 mW is not a decisive detection (`fig10_real_calorimetry_audit.pdf`).
- **Physical extensions (`v1.5`):** Added exact concentric-shell parallel-conductance $(R/R_0)_\parallel$ coupling (quantifying outer-shell current shunting and naive uniform-wire inversion bias up to `0.135 D/Pd` at $R_{\mathrm{Pd}}=1.0\;\mathrm{mm}$), Faraday/evaporative electrolyte-volume conductance drift (`dUA_dmL`, `evap_rate_mL_s`), and 5-parameter FIM + exact nonlinear Profile Likelihoods with free $\eta_{\mathrm{rec}}$ and $dUA/dmL$ (`fig11_physical_extensions.pdf`).
- **Resolved sensitivity paradox:** Saltelli–Sobol global variance decomposition separates mean-output sensitivity from trajectory dispersion ($\mathrm{SD}[\bar{Q}_{\text{ex}}]$) and crossing fragility ($P_{\text{cross}}$).
- **Manuscript and verification:** The repository includes the simulation outputs, 13 figures, 17 tables, and 46 automated tests. The full workflow below regenerates the reported results. Numerical output and PDF rendering may vary with dependencies and platform.

## Audit and physical assumptions

- [Independent-measurement audit](docs/auditoria_medicoes_independentes.md) describes the available heater records and the measurements still required for Pd–D validation.
- [Out-of-calibration validation](docs/validacao_fora_da_calibracao.md) tests equilibrium thermodynamics and bulk diffusivity against independent open-access data (in situ neutron diffraction, absorption/desorption hysteresis, critical pressure, and diffusion barriers), exposing both agreements and extrapolation biases.
- [Charge and energy balance](docs/balanco_carga_energia.md) explains the insertion ceiling, gas balance, and calorimetric assumptions.

## Repository Layout

```text
Hypothesis-Cold-Fusion-Model/
├── .github/workflows/ci.yml       # Automated pytest -v CI on Python 3.12
├── src/pdd_model/                 # Core SI physics, thermodynamics, transport, falsification, empirical, heater_transfer, out_of_sample, radial_diffusion, identifiability, sensitivity, optimization, plotting
├── scripts/
│   ├── run_pipeline.py            # Master reproducible pipeline (results, figures, LaTeX tables & metrics)
│   ├── run_variant.py             # Reruns the analyses with measured diffusivities and SRI resistance curve into variants/
│   ├── compare_variant.py         # Side-by-side comparison of reported results and the variant
│   ├── run_empirical.py           # Empirical Stage A -> Stage B calorimetry audit CLI & archival literature benchmarks
│   ├── run_out_of_sample_validation.py # Partial out-of-calibration validation vs. independent open-access Pd-D/Pd-H data (Fig 12)
│   ├── run_real_timeseries_audit.py # BYU TCLab heater audit and calibration-transfer comparison (Fig 10)
│   ├── run_radial.py              # Radial convergence, radius and diffusivity sweeps, adequacy of the lumped model (Fig 8)
│   ├── run_identifiability.py     # 3-param practical identifiability: FIM ablation + Profile Likelihoods (Fig 9)
│   ├── run_physical_extensions.py # v1.5 radial parallel R/R0 shunting + 5-param identifiability (Table 7, Fig 11)
│   ├── audit_charge.py            # Checks simulated uptake against supplied charge
│   ├── analysis_tables.py         # Regenerates radial and identifiability tables
│   └── build_paper.py             # Compiles paper/main.tex -> paper/main.pdf with strict log audit
├── data/
│   ├── empirical/raw/             # Verbatim BYU TCLab hardware logs + SHA-256 PROVENANCE.md
│   └── validation/                # Curated independent open-access Pd-D / Pd-H benchmarks (CC-BY 4.0)
├── tests/                         # Automated pytest verification suite (46 tests)
├── results/                       # Generated CSV/JSON outputs (pipeline, empirical, validation, radial, identifiability, extensions)
├── paper/                         # LaTeX manuscript (main.tex, references.bib, generated_metrics.tex, figures/, tables/)
├── docs/                          # Charge/energy balance, independent-measurement audit, and out-of-calibration report
├── legacy/                        # Archived v0 exploratory prototypes
├── run_all.py                     # Convenience root entry point invoking scripts/run_pipeline.py
├── pyproject.toml                 # Package configuration (v1.5.0) & pytest settings
├── requirements.txt               # Python dependency pins
└── LICENSE                        # MIT License (code)
```

## Quickstart

```bash
# 1. Install dependencies and package (editable)
python3 -m pip install --upgrade "setuptools>=77"
python3 -m pip install -r requirements.txt
python3 -m pip install --no-build-isolation --no-deps -e .

# 2. Run the automated verification suite
python3 -m pytest -v

# 3. Generate empirical templates, audit reports, and the empirical figure
python3 scripts/run_empirical.py --archival --export-templates
python3 scripts/run_empirical.py \
  --heater data/empirical/template_stage_a_heater.csv \
  --h2o data/empirical/template_stage_a_h2o_control.csv \
  --test data/empirical/template_stage_b_d2o_null.csv \
  --meta data/empirical/template_metadata.json
cp results/empirical/audit_template_d2o_null.pdf paper/figures/fig7_empirical_audit.pdf
cp results/empirical/audit_template_d2o_null.png paper/figures/fig7_empirical_audit.png

# 4. Generate the companion analyses before the main pipeline reads their results
python3 scripts/run_real_timeseries_audit.py
python3 scripts/run_radial.py
python3 scripts/run_moving_front.py
python3 scripts/run_identifiability.py
python3 scripts/run_physical_extensions.py
python3 scripts/run_stage_b_robustness.py
python3 run_all.py
python3 scripts/audit_charge.py

# 5. Compile the manuscript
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