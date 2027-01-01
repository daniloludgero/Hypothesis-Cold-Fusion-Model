# Legacy v0 Exploratory Prototypes

This directory preserves the original exploratory scripts from the repository's v0 stage, separated from the reproducible SI-grounded scientific pipeline (`src/pdd_model/`).

- `synthetic_model_v0.py`: Initial phenomenological Euler prototype (retained for historical reference; contained unintegrated `Temp`/`x` states and mismatched `k_r` key).
- `model_tests_v0.py`: Placeholder random-number smoke script.
- `run_all_v0.py`: Initial runner invoking the prototype and optional external visualizations.
- `plotting_library_v0.py`: Original plotting utilities including artistic JWST-style particle renders and optional NASA Exoplanet Archive scatter plots.

None of these files are imported by the v1 scientific pipeline (`src/pdd_model/`, `scripts/run_pipeline.py`, `run_all.py`, or `tests/`).
