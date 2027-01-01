# Empirical Calorimetry Data Schema (`data/empirical/`)

This directory holds ready-to-use CSV/JSON templates demonstrating how to plug real laboratory isoperibol calorimetry logs into the frozen **Stage A → Stage B** falsification protocol (`scripts/run_empirical.py`).

## Required & Optional Columns (CSV, TSV, or XLSX)

| Canonical Column | Accepted Aliases | Units | Required |
|---|---|---|---|
| `t_s` | `time_s`, `time`, `t`, `seconds`, `t_h`, `time_h`, `hours` | s (or h, auto-converted) | Yes |
| `T_cell_C` | `T_cell_K`, `t_cell`, `t_c`, `t_k`, `t2` | °C or K | Yes |
| `T_bath_C` | `T_bath_K`, `t_bath`, `t3` | °C or K | Optional (falls back to `T_bath_default_K`) |
| `I_A` | `I_mA`, `current_a`, `current`, `i` | A (or mA, auto-converted) | Optional (`0` for blank heater) |
| `V_V` | `voltage_v`, `voltage`, `v_cell`, `e_cell`, `v` | V | Optional (`0` for blank heater) |
| `P_heater_W` | `heater_w`, `p_heater`, `p_resistor_w` | W | Required for blank Joule heater calibration |
| `R_R0` | `rr0`, `r_over_r0`, `resistance_ratio` | dimensionless | Optional (enables sorption-enthalpy subtraction $P_{\mathrm{sorp}}$) |
| `V_electrolyte_mL` | `volume_ml`, `d2o_ml` | mL | Optional (enables linear `dUA/dmL` drift calibration) |

## Running an Audit on Your Own Data

```bash
python3 scripts/run_empirical.py \
  --heater data/empirical/template_stage_a_heater.csv \
  --h2o data/empirical/template_stage_a_h2o_control.csv \
  --test data/empirical/template_stage_b_d2o_null.csv \
  --meta data/empirical/template_metadata.json
```

To run the curated archival literature audit (Miskelly et al. 1989 *Science*, Fleischmann–Pons–Hawkins 1989 recombination bound, and Berlinguette et al. 2019 *Nature*):

```bash
python3 scripts/run_empirical.py --archival --export-templates
```
