# Meerhoff Mie Neural Surrogate

A fast PyTorch neural surrogate for the **Meerhoff Mie Program (v3.0)**, predicting Generalized Spherical Function (GSF) scattering matrix expansion coefficients ($(\alpha_1^l, \alpha_2^l, \alpha_3^l, \alpha_4^l, \beta_1^l, \beta_2^l$)) and single-scattering optical properties for log-normal sphere ensembles.

## Parameter Space
Trained across dimensionless Mie parameters covering visible-to-NIR phytoplankton/hydrosol regimes ($\lambda \in [0.355, 1.065]\,\mu\text{m}$, $r_{\text{eff}} \in [0.15, 5.0]\,\mu\text{m}$, $v_{\text{eff}} \in [0.005, 0.60]$):
* **Effective size parameter:** $(x_{\text{eff}} \in [0.85, 90.0]$)
* **Effective variance:** $(v_{\text{eff}} \in [0.005, 0.60]$)
* **Real refractive index:** $(\text{Re}(m) \in [1.05, 1.24]$)
* **Imaginary refractive index:** $(\text{Im}(m) \in [0.0, 0.30]$)

## Quickstart

### 1. Install Dependencies & Compile Fortran Kernel
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e . meson ninja pytest
bash scripts/build_fortran.sh



```

### 2. Generate Data & Train Surrogate
```bash
python scripts/generate_data.py
python scripts/train.py
pytest
```

### 3. Inference Example
```python
from mie_surrogate import MeerhoffSurrogate

surrogate = MeerhoffSurrogate("checkpoints/meerhoff_surrogate.pt")
out = surrogate.predict(
    wavelength=0.532,
    reff=1.5,
    veff=0.2,
    nr=1.12,
    ni=0.005,
)
print("Single-scattering albedo:", out["a"])
print("Asymmetry parameter g:", out["g"])
print("GSF shape:", out["gsf"].shape)  # (N, 6, 551)
```

## Benchmark (256 Independent Sobol Ensembles, CPU)

| Metric | Mean Error | 95th Percentile |
| :--- | :--- | :--- |
| **Runtime (Speedup)** | **0.125 ms/sample (1,516×)** | — |
| **Extinction Efficiency ($Q_{\text{ext}}$)** | 0.174% | 0.616% |
| **Single-Scattering Albedo ($a$)** | 0.00123 | 0.00422 |
| **Asymmetry Parameter ($g$)** | 0.00123 | 0.00455 |
| **Degree of Linear Polarization ($-F_{12}/F_{11}$)** | 0.1065 | 0.5787 |
