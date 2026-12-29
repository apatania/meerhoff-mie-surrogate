from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from mie_surrogate._fortran import _meerhoff_mie
from mie_surrogate.dataset import sample_parameter_space
from mie_surrogate.inference import MeerhoffSurrogate
from mie_surrogate.physics import L_MAX
from scripts.benchmark import gsf_to_phase_matrix

def main():
    Path("assets").mkdir(exist_ok=True)
    surrogate = MeerhoffSurrogate("checkpoints/meerhoff_surrogate.pt", device="cpu")
    angles = np.linspace(0.0, 180.0, 361)

    # Three representative phytoplankton cases at lambda = 0.532 um
    cases = [
        {"label": r"Small ($r_{\mathrm{eff}}=0.3\,\mu\mathrm{m}$)", "reff": 0.3, "veff": 0.15, "nr": 1.08, "ni": 0.001, "color": "#1f77b4"},
        {"label": r"Medium ($r_{\mathrm{eff}}=1.5\,\mu\mathrm{m}$)", "reff": 1.5, "veff": 0.20, "nr": 1.12, "ni": 0.005, "color": "#2ca02c"},
        {"label": r"Large ($r_{\mathrm{eff}}=4.0\,\mu\mathrm{m}$)", "reff": 4.0, "veff": 0.25, "nr": 1.15, "ni": 0.010, "color": "#d62728"},
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=200)
    ax_f11, ax_dolp, ax_parity = axes

    for c in cases:
        _, gsf_exact, _ = _meerhoff_mie.run_mie_lognormal(
            0.532, c["nr"], c["ni"], c["reff"], c["veff"], 24, 32, 1e-11, 1e-9, L_MAX
        )
        f11_true, f12_true = gsf_to_phase_matrix(gsf_exact[None, :, :], angles)

        pred = surrogate.predict(0.532, c["reff"], c["veff"], c["nr"], c["ni"])
        f11_pred, f12_pred = gsf_to_phase_matrix(pred["gsf"], angles)

        dolp_true = -f12_true[0] / np.maximum(f11_true[0], 1e-6)
        dolp_pred = -f12_pred[0] / np.maximum(f11_pred[0], 1e-6)

        ax_f11.semilogy(angles, f11_true[0], color=c["color"], lw=2.0, label=f"{c['label']} (Exact)")
        ax_f11.semilogy(angles, np.maximum(f11_pred[0], 1e-5), color=c["color"], lw=1.6, ls="--", label="Surrogate")

        ax_dolp.plot(angles, dolp_true, color=c["color"], lw=2.0, label=c["label"])
        ax_dolp.plot(angles, np.clip(dolp_pred, -1.0, 1.0), color=c["color"], lw=1.6, ls="--")

    ax_f11.set_title(r"Phase Function $F_{11}(\theta)$")
    ax_f11.set_xlabel("Scattering Angle (deg)")
    ax_f11.set_ylabel(r"$F_{11}(\theta)$")
    ax_f11.set_xlim(0, 180)
    ax_f11.grid(True, alpha=0.3)
    ax_f11.legend(fontsize=7.5, frameon=True)

    ax_dolp.set_title(r"Degree of Linear Polarization ($-F_{12}/F_{11}$)")
    ax_dolp.set_xlabel("Scattering Angle (deg)")
    ax_dolp.set_ylabel("DoLP")
    ax_dolp.set_xlim(0, 180)
    ax_dolp.set_ylim(-1.05, 1.05)
    ax_dolp.grid(True, alpha=0.3)

    # Panel C: 256-sample parity plot for Qext
    params = sample_parameter_space(256, seed=999)
    lam = np.full(256, 0.532)
    reff = params["xeff"] * lam / (2.0 * np.pi)
    qext_true = np.array([
        _meerhoff_mie.run_mie_lognormal(lam[i], params["nr"][i], params["ni"][i], reff[i], params["veff"][i], 24, 32, 1e-11, 1e-9, L_MAX)[0][3]
        for i in range(256)
    ])
    qext_pred = surrogate.predict(lam, reff, params["veff"], params["nr"], params["ni"])["Qext"]
    rel_err = np.mean(np.abs(qext_pred - qext_true) / qext_true) * 100.0

    ax_parity.scatter(qext_true, qext_pred, s=14, alpha=0.65, color="#1f77b4", edgecolors="none")
    lims = [0, max(qext_true.max(), qext_pred.max()) * 1.05]
    ax_parity.plot(lims, lims, "k--", lw=1.2, label="1:1 Parity")
    ax_parity.set_title(f"$Q_{{ext}}$ Parity (Mean Rel. Err: {rel_err:.2f}%)")
    ax_parity.set_xlabel(r"Exact Meerhoff Mie $Q_{\mathrm{ext}}$")
    ax_parity.set_ylabel(r"Surrogate $Q_{\mathrm{ext}}$")
    ax_parity.set_xlim(lims)
    ax_parity.set_ylim(lims)
    ax_parity.grid(True, alpha=0.3)
    ax_parity.legend(fontsize=8.5)

    fig.suptitle("Meerhoff Mie Neural Surrogate vs. Exact Fortran (Solid = Fortran, Dashed = Surrogate)", fontsize=11, y=1.02)
    fig.tight_layout()
    out_file = Path("assets/surrogate_comparison.png")
    fig.savefig(out_file, bbox_inches="tight")
    print(f"Saved comparison figure to {out_file}")

if __name__ == "__main__":
    main()
