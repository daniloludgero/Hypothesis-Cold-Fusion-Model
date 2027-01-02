"""Render the radial and identifiability tables from their saved data."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def write_radial_table(df: pd.DataFrame) -> None:
    lines = [r'\begin{table}[htbp]', r'\centering', r'\caption{Effect of cathode radius on loading, modeled power, and peak temperature over 2~h ($n_r=24$).}', r'\label{tab:radial_radius}', r'\small', r'\begin{tabular}{rrrrrrr}', r'\toprule', r'$R$ (mm) & $\tau_D$ (s) & $c_{\mathrm{surf},\max}$ & $c_{\mathrm{core},\max}$ & $\bar Q_{\mathrm{shell}}$ (W) & $\bar Q_{\mathrm{bulk}}$ (W) & $T_{\max}$ ($^\circ$C) \\', r'\midrule']
    for _, r in df.iterrows():
        shell = r"$<0.001$" if 0 < r.Q_shell_mean_post_W < 0.0005 else f"{r.Q_shell_mean_post_W:.3f}"
        bulk = r"$<0.001$" if 0 < r.Q_bulk_mean_post_W < 0.0005 else f"{r.Q_bulk_mean_post_W:.3f}"
        lines.append(f"{r.R_pd_mm:.2f} & {r.tau_D_298K_s:.0f} & {r.c_surf_max:.3f} & {r.c_core_max:.3f} & {shell} & {bulk} & {r.T_max_C:.1f} " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (ROOT / 'paper/tables/table_radial_radius.tex').write_text('\n'.join(lines) + '\n')


def write_identifiability_table(df: pd.DataFrame) -> None:
    labels = [r'$T$ only (pulsed)', r'$V$ only (pulsed)', r'$R/R_0$ only (pulsed)', r'$T + R/R_0$ (pulsed)', r'$V+T+R/R_0$ (steady DC)', r'$V+T+R/R_0$ (pulsed)']
    lines = [r'\begin{table}[htbp]', r'\centering', r'\caption{Fisher information and relative standard error (RSE) by sensor design for the three kinetic parameters.}', r'\label{tab:identifiability}', r'\small', r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{lrrrrr}', r'\toprule', r'Design & $\kappa(\mathrm{FIM})$ & RSE absorption (\%) & RSE desorption (\%) & RSE passivation (\%) & VIF (abs / des / pass) \\', r'\midrule']
    for label, (_, r) in zip(labels, df.iterrows(), strict=True):
        lines.append(f"{label} & {r.cond_FIM:.1f} & {r.rse_k_abs_0_pct:.2f} & {r.rse_k_des_0_pct:.2f} & {r.rse_k_pass_ox_pct:.2f} & {r.vif_k_abs_0:.2f} / {r.vif_k_des_0:.2f} / {r.vif_k_pass_ox:.2f} " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    (ROOT / 'paper/tables/table_identifiability.tex').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    write_radial_table(pd.read_csv(ROOT / 'results/radial/radial_radius_sweep.csv'))
    write_identifiability_table(pd.read_csv(ROOT / 'results/identifiability/identifiability_fim_ablation.csv'))
