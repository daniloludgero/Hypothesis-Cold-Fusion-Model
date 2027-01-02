"""Rerun every calibration-dependent analysis with PDD_CALIBRATION=measured, without touching the paper.

The repository is copied to a temporary directory, the analyses run there, and only the files they
rewrite are copied to variants/measured/. The heater audit is skipped: it uses neither diffusivity
nor resistance.

Usage:
    python3 scripts/run_variant.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "variants" / "measured"
EMPIRICAL = "data/empirical/template_"


def _steps(work: Path, env: dict[str, str], logs: Path, name: str, commands: list[list[str]]) -> None:
    with open(logs / f"{name}.log", "w", encoding="utf-8") as log:
        for command in commands:
            subprocess.run([sys.executable, *command], cwd=work, env=env, stdout=log, stderr=log, check=True)
    print(f"done: {name}", flush=True)


def main() -> None:
    env = dict(os.environ, PDD_CALIBRATION="measured", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", "variants", "__pycache__", "*.egg-info"))
        env["PYTHONPATH"] = str(work / "src")
        logs = OUT / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        time.sleep(1.0)
        start = time.time()
        groups = {
            "radial": [["scripts/run_radial.py"]],
            "moving_front": [["scripts/run_moving_front.py"]],
            "robustness": [["scripts/run_stage_b_robustness.py"]],
            "others": [
                ["scripts/run_identifiability.py"],
                ["scripts/run_physical_extensions.py"],
                ["scripts/run_out_of_sample_validation.py"],
                ["scripts/run_empirical.py", "--archival", "--export-templates"],
                ["scripts/run_empirical.py", "--heater", f"{EMPIRICAL}stage_a_heater.csv",
                 "--h2o", f"{EMPIRICAL}stage_a_h2o_control.csv", "--test", f"{EMPIRICAL}stage_b_d2o_null.csv",
                 "--meta", f"{EMPIRICAL}metadata.json"],
            ],
        }
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            list(pool.map(lambda item: _steps(work, env, logs, *item), groups.items()))
        for suffix in ("pdf", "png"):
            shutil.copy(work / f"results/empirical/audit_template_d2o_null.{suffix}",
                        work / f"paper/figures/fig7_empirical_audit.{suffix}")
        _steps(work, env, logs, "pipeline", [["run_all.py"]])
        _steps(work, env, logs, "audit_charge", [["scripts/audit_charge.py"]])

        for path in list((work / "results").rglob("*")) + list((work / "paper").rglob("*")):
            if path.is_file() and path.stat().st_mtime >= start:
                target = OUT / path.relative_to(work)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(path, target)
    print(f"outputs in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
