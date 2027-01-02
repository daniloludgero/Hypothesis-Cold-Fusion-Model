"""Compare nominal Pd uptake with the charge available for one-electron insertion."""

from pathlib import Path

import numpy as np

from pdd_model.constants import DEFAULT_A_PD, DEFAULT_N_PD, FARADAY


def main() -> None:
    path = Path(__file__).resolve().parents[1] / "results/base_case_timeseries.csv"
    data = np.genfromtxt(path, delimiter=",", names=True)
    t = data["t_s"]
    # Match the endpoint averaging in the Heun update.
    supplied = DEFAULT_A_PD * np.cumsum(0.5 * (data["j_A_m2"][:-1] + data["j_A_m2"][1:]) * np.diff(t))
    loading = data["c_D_H0"]
    required = FARADAY * DEFAULT_N_PD * (loading[1:] - loading[0])
    for i in (0, np.argmax(required - supplied), len(supplied) - 1):
        print(f"t={t[i+1]:g} s, supplied={supplied[i]:.4f} C, "
              f"net uptake={required[i]:.4f} C, ratio={required[i]/supplied[i]:.4f}, "
              f"charge ceiling={loading[0]+supplied[i]/(FARADAY*DEFAULT_N_PD):.5f}, "
              f"modeled loading={loading[i+1]:.5f}")


if __name__ == "__main__":
    main()
