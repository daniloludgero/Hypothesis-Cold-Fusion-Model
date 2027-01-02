# Calibração atual × calibração medida

Atual: parâmetros usados no artigo. Medida: difusividades de Völkl et al. (1971) e curva de
resistência SRI de McKubre & Tanzella (2006) a partir de 0,70 de carga. O artigo não foi alterado.

## Métricas do artigo que mudaram

| Métrica | Atual | Medida |
|---|---|---|
| RRMaxErr | 1.89 | 0.08 |
| BaseCmaxD | 0.860 | 0.869 |
| BaseTmaxD | 53.4 | 53.5 |
| BaseQmax | 0.247 | 0.271 |
| BaseQmean | 0.168 | 0.192 |
| BaseTcrit | 5314 | 4834 |
| BaseDfEnd | 0.213 | 0.214 |
| CalKabsErr | +0.37 | -1.08 |
| CalKdesErr | +0.66 | -0.60 |
| BFclean | -4.17 | -4.55 |
| BFweak | 9.97 | 16.10 |
| BFstrong | 112.47 | 161.01 |
| BFhtwo | -4.19 | -4.54 |
| BFartifact | -3.71 | -4.16 |
| QzeroRMSEweak | 0.025 | 0.024 |
| QzeroRMSE | 0.031 | 0.035 |
| SigmaTSpearman | -0.035 | -0.036 |
| SigmaTSTsd | 1.144 | 1.217 |
| UASTTmax | 0.384 | 0.385 |
| SigmaTSTsdLow | 0.92 | 0.96 |
| SigmaTSTsdHigh | 1.48 | 1.57 |
| CcritSTQmean | 0.755 | 0.754 |
| PassSTQmean | 0.055 | 0.059 |
| JonSTTmax | 0.597 | 0.596 |
| JitterMeanZero | 87.5 | 103.7 |
| JitterMeanThirty | 80.8 | 95.6 |
| JitterPeakZero | 190 | 216 |
| JitterPmax | 36.5 | 100.0 |
| JitterSigmaPmax | 20 | 0 |
| JitterAboveThirty | 52.0 | 88.0 |
| JonSTQmean | 0.104 | 0.101 |
| JitterSDthirty | 14.48 | 16.81 |
| JitterPzero | 0.0 | 100.0 |
| JitterPthirty | 30.0 | 81.0 |
| CoolTminUA | 68.6 | 68.7 |
| BndPcross | 35.7 | 87.0 |
| BndQmean | 0.085 | 0.101 |
| DetQmean | 0.235 | 0.251 |
| DetTpf | 72.7 | 72.8 |
| RobQmean | 0.232 | 0.250 |
| RobTpf | 78.7 | 72.6 |
| EmpDemoQ | -0.011 | -0.009 |
| EmpDemoBF | -9.28 | -9.21 |
| RadTauD | 23\,906 | 21\,021 |
| RadTauDh | 6.64 | 5.84 |
| RadGradMax | 0.835 | 0.829 |
| RadQshell | 0.168 | 0.192 |
| RadQbulk | 0.093 | 0.143 |
| LumpRatio | 4.2 | 3.7 |
| LumpKabsErr | -51 | -20 |
| LumpKdesErr | +239 | +261 |
| LumpRRrmse | 0.097 | 0.089 |
| LumpQhatWeak | 1.82 | 0.81 |
| LumpQhatStrong | 1.45 | 2.12 |
| RadQhalfD | 0.069 | 0.079 |
| RadQdoubleD | 0.303 | 0.317 |
| RadRefine | 0.7 | 0.6 |
| RadFastErr | 3.67e-07 | 3.29e-07 |
| IdCondPulsed | 5181.8 | 10393.1 |
| IdCondDC | 1410.9 | 3754.8 |
| IdRseAbs | 3.77 | 5.42 |
| IdRseDes | 4.26 | 5.98 |
| IdVifPass | 1.05 | 1.09 |
| IdCorrAbsDes | +1.00 | +0.99 |
| IdPlAbs | 7.22 | 10.38 |
| IdPlDes | 8.15 | 11.53 |

66 de 116 métricas mudaram.

## Tabelas

### table_benchmarks.tex: 4 de 20 linhas mudaram

```
atual : Pd--D & $(R/R_0)_{\max}$ & c=0.76, 298.15 K & 1.960 & 1.997 & +1.89 \\
medida: Pd--D & $(R/R_0)_{\max}$ & c=0.76, 298.15 K & 1.960 & 1.960 & +0.00 \\
atual : Pd--D & $(R/R_0)_{c=1}$ & c=1.00, 298.15 K & 1.245 & 1.240 & -0.40 \\
medida: Pd--D & $(R/R_0)_{c=1}$ & c=1.00, 298.15 K & 1.245 & 1.244 & -0.08 \\
atual : Pd--H & $(R/R_0)_{\max}$ & c=0.76, 298.15 K & 1.809 & 1.797 & -0.64 \\
medida: Pd--H & $(R/R_0)_{\max}$ & c=0.76, 298.15 K & 1.809 & 1.809 & +0.00 \\
atual : Pd--H & $(R/R_0)_{c=1}$ & c=1.00, 298.15 K & 1.067 & 1.050 & -1.59 \\
medida: Pd--H & $(R/R_0)_{c=1}$ & c=1.00, 298.15 K & 1.067 & 1.067 & +0.00 \\
```

### table_falsification.tex: 5 de 5 linhas mudaram

```
atual : $\mathcal{H}_0$ clean ($\mathrm{D_2O}$, $P_{\mathrm{sorp}}$ included) & 0.00 & 0.0\% & -4.17 & 0.014 & 0.023 \\
medida: $\mathcal{H}_0$ clean ($\mathrm{D_2O}$, $P_{\mathrm{sorp}}$ included) & 0.00 & 0.0\% & -4.55 & 0.013 & 0.020 \\
atual : $\mathcal{H}_0$ naive ($\mathrm{D_2O}$, $P_{\mathrm{sorp}}$ omitted) & 0.00 & 0.0\% & -3.71 & 0.079 & 0.091 \\
medida: $\mathcal{H}_0$ naive ($\mathrm{D_2O}$, $P_{\mathrm{sorp}}$ omitted) & 0.00 & 0.0\% & -4.16 & 0.074 & 0.083 \\
atual : $\mathcal{H}_1$ weak ($\mathrm{D_2O}$, $Q_0=0.45$ W) & 0.45 & 100.0\% & 9.97 & 0.442 & 0.025 \\
medida: $\mathcal{H}_1$ weak ($\mathrm{D_2O}$, $Q_0=0.45$ W) & 0.45 & 100.0\% & 16.10 & 0.445 & 0.024 \\
atual : $\mathcal{H}_1$ strong ($\mathrm{D_2O}$, $Q_0=1.20$ W) & 1.20 & 100.0\% & 112.47 & 1.205 & 0.031 \\
medida: $\mathcal{H}_1$ strong ($\mathrm{D_2O}$, $Q_0=1.20$ W) & 1.20 & 100.0\% & 161.01 & 1.213 & 0.035 \\
atual : $\mathrm{H_2O}$ isotope control & 1.20 & 0.0\% & -4.19 & 0.022 & 1.179 \\
medida: $\mathrm{H_2O}$ isotope control & 1.20 & 0.0\% & -4.54 & 0.018 & 1.183 \\
```

### table_front_detection.tex: 4 de 4 linhas mudaram

```
atual : Boundary & Boundary & $-2$\% & 0.004 & 0.04 (0\%) & 0.44 (0\%) & 1.18 (100\%) \\
medida: Boundary & Boundary & $+1$\% & 0.004 & 0.03 (0\%) & 0.44 (0\%) & 1.19 (100\%) \\
atual : Boundary & Fickian & $+379$\% & 0.166 & 0.01 (0\%) & 0.13 (0\%) & 0.38 (100\%) \\
medida: Boundary & Fickian & $+396$\% & 0.170 & 0.01 (0\%) & 0.18 (0\%) & 0.48 (100\%) \\
atual : Boundary + factor & Boundary + factor & $+1$\% & 0.004 & 0.01 (0\%) & 0.45 (100\%) & 1.19 (100\%) \\
medida: Boundary + factor & Boundary + factor & $-0$\% & 0.004 & 0.01 (0\%) & 0.45 (100\%) & 1.19 (100\%) \\
atual : Boundary + factor & Fickian & $+396$\% & 0.046 & 0.01 (0\%) & 0.87 (100\%) & 2.07 (100\%) \\
medida: Boundary + factor & Fickian & $+396$\% & 0.044 & 0.00 (0\%) & 0.78 (100\%) & 2.01 (100\%) \\
```

### table_front_predictions.tex: 3 de 3 linhas mudaram

```
atual : Fickian & 0.069 & 0.168 & 0.303 & 5314 & 0.860 & 0.168--0.169 \\
medida: Fickian & 0.079 & 0.192 & 0.317 & 4834 & 0.869 & 0.191--0.192 \\
atual : Moving boundary & 0.064 & 0.108 & 0.245 & none & 0.785 & 0.108--0.108 \\
medida: Moving boundary & 0.069 & 0.120 & 0.271 & none & 0.810 & 0.119--0.120 \\
atual : Moving boundary, thermodynamic factor & 0.136 & 0.292 & 0.373 & 3968 & 0.891 & 0.292--0.293 \\
medida: Moving boundary, thermodynamic factor & 0.154 & 0.315 & 0.383 & 3498 & 0.892 & 0.314--0.316 \\
```

### table_identifiability.tex: 6 de 6 linhas mudaram

```
atual : $T$ only (pulsed) & 709944.3 & 261.44 & 173.31 & 1.48 & 5.74 / 29.70 / 17.94 \\
medida: $T$ only (pulsed) & 715772.5 & 262.45 & 173.81 & 1.48 & 5.79 / 29.93 / 18.03 \\
atual : $V$ only (pulsed) & 5481641.5 & 168.90 & 101.27 & 0.32 & 6.19 / 28.69 / 15.07 \\
medida: $V$ only (pulsed) & 5509240.8 & 169.34 & 101.44 & 0.32 & 6.22 / 28.85 / 15.13 \\
atual : $R/R_0$ only (pulsed) & 1813.5 & 4.93 & 4.51 & 10.54 & 194.99 / 127.66 / 37.97 \\
medida: $R/R_0$ only (pulsed) & 479.3 & 5.78 & 6.60 & 9.38 & 90.96 / 97.14 / 12.62 \\
atual : $T + R/R_0$ (pulsed) & 516.1 & 3.90 & 4.39 & 0.35 & 122.08 / 121.31 / 1.07 \\
medida: $T + R/R_0$ (pulsed) & 618.8 & 5.75 & 6.33 & 0.36 & 89.91 / 89.39 / 1.07 \\
atual : $V+T+R/R_0$ (steady DC) & 1410.9 & 3.99 & 4.79 & 0.17 & 209.95 / 209.95 / 1.00 \\
medida: $V+T+R/R_0$ (steady DC) & 3754.8 & 6.66 & 7.71 & 0.17 & 374.11 / 374.11 / 1.00 \\
atual : $V+T+R/R_0$ (pulsed) & 5181.8 & 3.77 & 4.26 & 0.08 & 113.99 / 114.22 / 1.05 \\
medida: $V+T+R/R_0$ (pulsed) & 10393.1 & 5.42 & 5.98 & 0.08 & 79.85 / 80.07 / 1.09 \\
```

### table_lumped_adequacy.tex: 2 de 2 linhas mudaram

```
atual : Lumped & $-51.0$ & $+239.0$ & 0.097 & 0.02 (0\%) & 1.82 (0\%) & 1.45 (100\%) \\
medida: Lumped & $-20.1$ & $+260.7$ & 0.089 & 0.01 (0\%) & 0.81 (4\%) & 2.12 (100\%) \\
atual : Radial & $+0.4$ & $+0.7$ & 0.004 & 0.02 (0\%) & 0.45 (100\%) & 1.20 (100\%) \\
medida: Radial & $-1.1$ & $-0.6$ & 0.004 & 0.02 (0\%) & 0.45 (100\%) & 1.20 (100\%) \\
```

### table_optimization.tex: 3 de 3 linhas mudaram

```
atual : Sub-threshold boundary & 3500 & 0.44 & 240 & 0.25 & 0.088 & 0.085 & 50.7 & 35.7\% \\
medida: Sub-threshold boundary & 3500 & 0.44 & 240 & 0.25 & 0.104 & 0.101 & 50.8 & 87.0\% \\
atual : Deterministic optimum & 4800 & 0.70 & 145 & 0.23 & 0.244 & 0.235 & 72.7 & 100.0\% \\
medida: Deterministic optimum & 4800 & 0.70 & 145 & 0.23 & 0.260 & 0.251 & 72.8 & 100.0\% \\
atual : Robust optimum & 4800 & 0.72 & 170 & 0.18 & 0.239 & 0.232 & 78.7 & 100.0\% \\
medida: Robust optimum & 4727 & 0.65 & 170 & 0.21 & 0.257 & 0.250 & 72.6 & 100.0\% \\
```

### table_out_of_sample.tex: 1 de 9 linhas mudaram

```
atual : Diff.\ barrier $E_D$ (V\"olkl 1971)$^{\ddagger}$ & H / D & 298.15~K & $0.225$ / $0.207$~eV & $0.2301$ / $0.2135$~eV & $+2.3\%$ / $+3.1\%$ & Within 5\% \\
medida: Diff.\ barrier $E_D$ (V\"olkl 1971)$^{\ddagger}$ & H / D & 298.15~K & $0.225$ / $0.207$~eV & $0.2249$ / $0.2075$~eV & $-0.0\%$ / $+0.2\%$ & Within 5\% \\
```

### table_parameters.tex: 1 de 24 linhas mudaram

```
atual : $D_{\mathrm{D}}(298\,\mathrm{K}),\,D_{\mathrm{H}}(298\,\mathrm{K})$ & $4.18\times 10^{-11},\,3.74\times 10^{-11}$ & $\mathrm{m^2\,s^{-1}}$ & Bulk diffusivities$^{\dagger}$ \\
medida: $D_{\mathrm{D}}(298\,\mathrm{K}),\,D_{\mathrm{H}}(298\,\mathrm{K})$ & $4.76\times 10^{-11},\,3.80\times 10^{-11}$ & $\mathrm{m^2\,s^{-1}}$ & Bulk diffusivities$^{\dagger}$ \\
```

### table_physical_extensions.tex: 9 de 11 linhas mudaram

```
atual : 0.25 & 1494 & 0.598 & 2.0091 & 1.9843 & 0.0348 & 0.0902 & 0.0125 \\
medida: 0.25 & 1314 & 0.575 & 1.9688 & 1.9604 & 0.0316 & 0.0687 & 0.0095 \\
atual : 0.50 & 5977 & 0.747 & 2.0416 & 1.9887 & 0.0861 & 0.1167 & 0.0275 \\
medida: 0.50 & 5255 & 0.729 & 2.0015 & 1.9790 & 0.0677 & 0.1052 & 0.0253 \\
atual : 1.00 & 23906 & 0.835 & 2.1405 & 2.0489 & 0.1182 & 0.1352 & 0.0536 \\
medida: 1.00 & 21021 & 0.829 & 2.0975 & 2.0525 & 0.0988 & 0.1286 & 0.0510 \\
atual : 1.50 & 53789 & 0.798 & 2.2274 & 2.1428 & 0.1108 & 0.1300 & 0.0611 \\
medida: 1.50 & 47298 & 0.782 & 2.1809 & 2.1401 & 0.0917 & 0.1155 & 0.0562 \\
atual : 2.00 & 95626 & 0.686 & 2.2598 & 2.2284 & 0.0483 & 0.1666 & 0.0273 \\
medida: 2.00 & 84085 & 0.671 & 2.2465 & 2.2244 & 0.0467 & 0.1700 & 0.0300 \\
atual : 3-param Pulsed V+T+R/R0 (fixed nuisances) & 5045.6 & 3.75 & 4.23 & 0.08 & --- & --- & --- \\
medida: 3-param Pulsed V+T+R/R0 (fixed nuisances) & 1.01e+04 & 5.38 & 5.93 & 0.08 & --- & --- & --- \\
atual : 5-param Pulsed V+T+R/R0 (eta\_rec, dUA/dmL free) & 6915.1 & 3.86 & 4.35 & 0.11 & 0.0018 & 0.01 & 13.7, 12.0 \\
medida: 5-param Pulsed V+T+R/R0 (eta\_rec, dUA/dmL free) & 1.46e+04 & 5.69 & 6.26 & 0.11 & 0.0018 & 0.01 & 13.8, 12.0 \\
atual : 5-param Steady-DC V+T+R/R0 (eta\_rec, dUA/dmL free) & 8935.2 & 3.96 & 4.74 & 0.24 & 0.0010 & 0.01 & 11.7, 9.6 \\
medida: 5-param Steady-DC V+T+R/R0 (eta\_rec, dUA/dmL free) & 2.39e+04 & 6.60 & 7.63 & 0.24 & 0.0010 & 0.01 & 11.6, 9.6 \\
atual : 5-param Pulsed T-only (eta\_rec, dUA/dmL free) & 2.92e+06 & 297.82 & 188.91 & 5.52 & 0.0212 & 0.05 & 467.3, 37.2 \\
medida: 5-param Pulsed T-only (eta\_rec, dUA/dmL free) & 2.93e+06 & 297.93 & 189.24 & 5.47 & 0.0210 & 0.05 & 459.2, 36.8 \\
```

### table_preregistered.tex: sem mudança
### table_radial_radius.tex: 4 de 4 linhas mudaram

```
atual : 0.25 & 1494 & 0.911 & 0.905 & 0.363 & 0.351 & 0.438 & 29.2 \\
medida: 0.25 & 1314 & 0.910 & 0.905 & 0.368 & 0.356 & 0.438 & 29.1 \\
atual : 0.50 & 5977 & 0.910 & 0.900 & 0.332 & 0.380 & 0.562 & 35.4 \\
medida: 0.50 & 5255 & 0.910 & 0.900 & 0.336 & 0.385 & 0.562 & 35.5 \\
atual : 1.00 & 23906 & 0.902 & 0.824 & 0.168 & 0.093 & 0.712 & 53.4 \\
medida: 1.00 & 21021 & 0.902 & 0.842 & 0.192 & 0.143 & 0.712 & 53.5 \\
atual : 2.00 & 95626 & 0.797 & 0.514 & $<0.001$ & $<0.001$ & 0.004 & 91.1 \\
medida: 2.00 & 84085 & 0.797 & 0.543 & $<0.001$ & $<0.001$ & 0.004 & 91.0 \\
```

### table_sobol.tex: 8 de 8 linhas mudaram

```
atual : $k_{\mathrm{abs},0}$ & +0.178 & 0.034 & 0.001 & 0.186 \\
medida: $k_{\mathrm{abs},0}$ & +0.179 & 0.035 & 0.001 & 0.200 \\
atual : $k_{\mathrm{des},0}$ & -0.212 & 0.048 & 0.001 & 0.249 \\
medida: $k_{\mathrm{des},0}$ & -0.205 & 0.047 & 0.001 & 0.257 \\
atual : $k_{\mathrm{pass,ox}}$ & -0.214 & 0.055 & 0.001 & 0.222 \\
medida: $k_{\mathrm{pass,ox}}$ & -0.228 & 0.059 & 0.001 & 0.228 \\
atual : $k_{\mathrm{def,phase}}$ & +0.037 & 0.001 & 0.001 & 0.253 \\
medida: $k_{\mathrm{def,phase}}$ & +0.040 & 0.001 & 0.001 & 0.280 \\
atual : $UA$ & -0.048 & 0.005 & 0.384 & 0.213 \\
medida: $UA$ & -0.041 & 0.004 & 0.385 & 0.229 \\
atual : $j_{\mathrm{on}}$ & +0.307 & 0.104 & 0.597 & 0.311 \\
medida: $j_{\mathrm{on}}$ & +0.306 & 0.101 & 0.596 & 0.322 \\
atual : $c_{\mathrm{crit}}$ & -0.866 & 0.755 & 0.001 & 0.390 \\
medida: $c_{\mathrm{crit}}$ & -0.863 & 0.754 & 0.001 & 0.397 \\
atual : $\sigma_t$ & -0.035 & 0.001 & 0.012 & 1.144 \\
medida: $\sigma_t$ & -0.036 & 0.001 & 0.012 & 1.217 \\
```

### table_stage_b_robustness.tex: sem mudança
