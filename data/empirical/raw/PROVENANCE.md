# Raw Laboratory Time-Series Provenance

All files in this directory are **unmodified verbatim downloads** from the open-source BYU Temperature Control Laboratory (TCLab) repository (`https://github.com/APMonitor/arduino`, Park et al. 2020, *Computers & Chemical Engineering* 135:106736, DOI: `10.1016/j.compchemeng.2020.106736`). They contain real physical measurements from a benchtop Arduino/TIP31C Joule heater + TMP36 temperature sensor apparatus sampled at ~1 Hz, including real sensor quantization/noise, 2nd-order sensor epoxy thermal lag, natural convection, and Stefan–Boltzmann radiation.

| Local File | Upstream Path (`APMonitor/arduino`, branch `master`) | Rows | Sampling | Physical Channels & Unit Mapping |
| :--- | :--- | :---: | :---: | :--- |
| `tclab_siso_step_test.csv` | `2_Regression/1st_order_SISO/SciPy_solution/data_step_test.csv` | 571 | ~1.00 s | `t_s`, PWM `u ∈ [0, 255]` (`P = (u/255) * 1.0 W`), `T_cell_K` (K) |
| `tclab_mimo_energy_balance.txt` | `2_Regression/Energy_balance_MIMO/Python_minimize/data.txt` | 599 | ~1.00 s | `Time (sec)`, `Heater 1 (%)` (`P1 = 0.010 W/%`), `Heater 2 (%)` (`P2 = 0.0075 W/%`), `Temperature 1/2 (°C)` |
| `tclab_siso_long_850s.csv` | `2_Regression/1st_order_SISO/APM_Python_with_stats/data.csv` | 851 | 1.00 s | `time` (s), `voltage` (PWM `0–255`, `P = (u/255) * 1.0 W`), `temperature` (°F → K) |

## SHA-256 Checksums

- `tclab_siso_step_test.csv`: `f3370c07bde8546ce5e3205c0e61e32a0b4cb422ffd3d54a4c23f8a80857b731`
- `tclab_mimo_energy_balance.txt`: `10278caee2b095cca028e19acd9146157a75cdd8426e0490231de7a9def8ebdc`
- `tclab_siso_long_850s.csv`: `bedba40b488a66db3be7508ef35c4e0496b4d2d1280c6de9a93eff77a297b8ac`

## Epistemic Note

These datasets are **non-electrochemical physical Joule-heating benchmarks** used exclusively to validate the Layer-1 calorimetric auditor (Stage A → Stage B) under real laboratory noise, autocorrelation ($\rho_1 > 0.5$), thermal radiation, and calibration-protocol failure modes. They do **not** represent Pd–D electrolysis runs and make no claim regarding anomalous nuclear heat.
