"""Render the radial and identifiability tables from their saved data."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def write_radial_table(df: pd.DataFrame) -> None:
    def watts(x: float) -> str:
        return r"$<0.001$" if 0 < x < 0.0005 else f"{x:.3f}"

    lines = [r'\begin{table}[htbp]', r'\centering', r"\caption{Cathode radius, loading and mean source power over the second hour. ``Shells'' evaluates the source in each shell of the radial model; ``mean loading'' evaluates it once, at the volume mean of the same run. The last power column is the lumped model.}", r'\label{tab:radial_radius}', r'\small', r'\begin{tabular}{rrrrrrrr}', r'\toprule', r'& & \multicolumn{2}{c}{Peak loading} & \multicolumn{3}{c}{Source power (W)} & \\', r'\cmidrule(lr){3-4}\cmidrule(lr){5-7}', r'$R$ (mm) & $\tau_D$ (s) & surface & core & shells & mean loading & lumped & $T_{\max}$ ($^\circ$C) \\', r'\midrule']
    for _, r in df.iterrows():
        lines.append(f"{r.R_pd_mm:.2f} & {r.tau_D_298K_s:.0f} & {r.c_surf_max:.3f} & {r.c_core_max:.3f} & {watts(r.Q_shell_mean_post_W)} & {watts(r.Q_bulk_mean_post_W)} & {watts(r.Q_lumped_mean_post_W)} & {r.T_max_C:.1f} " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (ROOT / 'paper/tables/table_radial_radius.tex').write_text('\n'.join(lines) + '\n')


def write_adequacy_table(cal: pd.DataFrame, det: pd.DataFrame) -> None:
    n_rep = int(det.n_replicates.iloc[0])
    amps = sorted(det.q0_true_W.unique())
    lines = [r'\begin{table}[htbp]', r'\centering', rf'\caption{{A simulated radial cell analysed with a lumped and with a radial model, each calibrated on the same light-water control. The resistance noise is 0.004. The last columns give the mean fitted amplitude $\hat Q_0$ (W) and the detection rate of the paired rule over {n_rep} runs.}}', r'\label{tab:lumped_adequacy}', r'\small', r'\begin{tabular}{lrrr' + 'r' * len(amps) + '}', r'\toprule', rf'& \multicolumn{{2}}{{c}}{{Rate-constant error (\%)}} & $R/R_0$ & \multicolumn{{{len(amps)}}}{{c}}{{$\hat Q_0$ (detection rate) at true $Q_0$ (W)}} \\', rf'\cmidrule(lr){{2-3}}\cmidrule(lr){{5-{4 + len(amps)}}}', r'Fitted model & absorption & desorption & RMSE & ' + ' & '.join(f'{a:.2f}' for a in amps) + r' \\', r'\midrule']
    for _, r in cal.iterrows():
        sub = det[det.inference == r.inference].set_index('q0_true_W')
        cells = ' & '.join(f"{sub.loc[a, 'q0_hat_mean_W']:.2f} ({100 * sub.loc[a, 'detection_rate']:.0f}\\%)" for a in amps)
        lines.append(f"{r.inference} & ${r.k_abs_0_rel_err_pct:+.1f}$ & ${r.k_des_0_rel_err_pct:+.1f}$ & {r.h2o_rr_rmse:.3f} & {cells} " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (ROOT / 'paper/tables/table_lumped_adequacy.tex').write_text('\n'.join(lines) + '\n')


def write_identifiability_table(df: pd.DataFrame) -> None:
    labels = [r'$T$ only (pulsed)', r'$V$ only (pulsed)', r'$R/R_0$ only (pulsed)', r'$T + R/R_0$ (pulsed)', r'$V+T+R/R_0$ (steady DC)', r'$V+T+R/R_0$ (pulsed)']
    lines = [r'\begin{table}[htbp]', r'\centering', r'\caption{Fisher information and relative standard error (RSE) by sensor design for the three kinetic parameters.}', r'\label{tab:identifiability}', r'\small', r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{lrrrrr}', r'\toprule', r'Design & $\kappa(\mathrm{FIM})$ & RSE absorption (\%) & RSE desorption (\%) & RSE passivation (\%) & VIF (abs / des / pass) \\', r'\midrule']
    for label, (_, r) in zip(labels, df.iterrows(), strict=True):
        lines.append(f"{label} & {r.cond_FIM:.1f} & {r.rse_k_abs_0_pct:.2f} & {r.rse_k_des_0_pct:.2f} & {r.rse_k_pass_ox_pct:.2f} & {r.vif_k_abs_0:.2f} / {r.vif_k_des_0:.2f} / {r.vif_k_pass_ox:.2f} " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    (ROOT / 'paper/tables/table_identifiability.tex').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    write_radial_table(pd.read_csv(ROOT / 'results/radial/radial_radius_sweep.csv'))
    write_adequacy_table(pd.read_csv(ROOT / 'results/radial/lumped_adequacy_calibration.csv'), pd.read_csv(ROOT / 'results/radial/lumped_adequacy_detection.csv'))
    write_identifiability_table(pd.read_csv(ROOT / 'results/identifiability/identifiability_fim_ablation.csv'))
