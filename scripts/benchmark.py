import time
import numpy as np

from mie_surrogate._fortran import _meerhoff_mie
from mie_surrogate.dataset import sample_parameter_space
from mie_surrogate.inference import MeerhoffSurrogate
from mie_surrogate.physics import L_MAX


def gsf_to_phase_matrix(gsf: np.ndarray, angles_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct F11(theta) and F12(theta) from GSF coefficients (N, 6, L+1)
    using the exact recurrences in Meerhoff subroutine `expand`.
    """
    u = np.cos(np.deg2rad(angles_deg))  # (M,)
    n_samples, _, n_l = gsf.shape
    n_ang = len(u)

    f11 = np.zeros((n_samples, n_ang), dtype=np.float64)
    f12 = np.zeros((n_samples, n_ang), dtype=np.float64)

    p00_prev = np.zeros(n_ang, dtype=np.float64)
    p00_curr = np.ones(n_ang, dtype=np.float64)
    p02_prev = np.zeros(n_ang, dtype=np.float64)
    p02_curr = np.zeros(n_ang, dtype=np.float64)
    qroot6 = -0.25 * np.sqrt(6.0)
    sql4_prev = 0.0

    for l in range(n_l):
        if l == 1:
            p00_next = u * p00_curr
            p00_prev, p00_curr = p00_curr, p00_next
        elif l >= 2:
            p00_next = ((2.0 * l - 1.0) * u * p00_curr - (l - 1.0) * p00_prev) / l
            p00_prev, p00_curr = p00_curr, p00_next

        if l == 2:
            p02_curr = qroot6 * (1.0 - u * u)
            sql4_prev = 0.0
        elif l > 2:
            sql4_curr = np.sqrt(float(l * l - 4))
            p02_next = ((2.0 * l - 1.0) * u * p02_curr - sql4_prev * p02_prev) / sql4_curr
            p02_prev, p02_curr = p02_curr, p02_next
            sql4_prev = sql4_curr

        f11 += np.outer(gsf[:, 0, l], p00_curr)
        if l >= 2:
            f12 += np.outer(gsf[:, 4, l], p02_curr)

    return f11, f12


def main():
    n_test = 256
    params = sample_parameter_space(n_test, seed=999)
    wavelength = np.full(n_test, 0.532)
    reff = params["xeff"] * wavelength / (2.0 * np.pi)
    veff, nr, ni = params["veff"], params["nr"], params["ni"]

    # 1. Time exact Fortran Meerhoff Mie
    exact_qext = np.zeros(n_test)
    exact_a = np.zeros(n_test)
    exact_g = np.zeros(n_test)
    exact_gsf = np.zeros((n_test, 6, L_MAX + 1))

    t0 = time.perf_counter()
    for i in range(n_test):
        miec, gsf, _ = _meerhoff_mie.run_mie_lognormal(
            wavelength[i], nr[i], ni[i], reff[i], veff[i], 24, 32, 1e-11, 1e-9, L_MAX
        )
        exact_qext[i] = miec[3]
        exact_a[i] = miec[4]
        exact_g[i] = gsf[0, 1] / 3.0
        exact_gsf[i] = gsf
    t_fortran = time.perf_counter() - t0

    # 2. Time Neural Surrogate (batched CPU inference)
    surrogate = MeerhoffSurrogate("checkpoints/meerhoff_surrogate.pt", device="cpu")
    _ = surrogate.predict(wavelength[:4], reff[:4], veff[:4], nr[:4], ni[:4])  # warmup

    t0 = time.perf_counter()
    pred = surrogate.predict(wavelength, reff, veff, nr, ni)
    t_surrogate = time.perf_counter() - t0

    # 3. Evaluate Angular Scattering Matrix F11 & Linear Polarization (-F12/F11)
    angles = np.linspace(0.0, 180.0, 181)
    f11_true, f12_true = gsf_to_phase_matrix(exact_gsf, angles)
    f11_pred, f12_pred = gsf_to_phase_matrix(pred["gsf"], angles)
    f11_true_pos = np.maximum(f11_true, 1e-4)
    f11_pred_pos = np.maximum(f11_pred, 1e-4)
    dolp_true = np.clip(-f12_true / f11_true_pos, -1.0, 1.0)
    dolp_pred = np.clip(-f12_pred / f11_pred_pos, -1.0, 1.0)


    qext_rel = np.abs(pred["Qext"] - exact_qext) / exact_qext * 100.0
    a_abs = np.abs(pred["a"] - exact_a)
    g_abs = np.abs(pred["g"] - exact_g)
    f11_log_err = np.abs(np.log10(f11_pred_pos) - np.log10(f11_true_pos))
    dolp_mae = np.abs(dolp_pred - dolp_true)
    print(f"F11 log10 error (dex)    : {f11_log_err.mean():.4f} / {np.percentile(f11_log_err, 95):.4f}")


    print(f"\n=== Benchmark over {n_test} Independent Sobol Test Ensembles ===")
    print(f"Fortran Meerhoff runtime : {t_fortran:.3f} s ({t_fortran / n_test * 1000:.2f} ms/sample)")
    print(f"Neural Surrogate runtime : {t_surrogate * 1000:.3f} ms ({t_surrogate / n_test * 1000:.4f} ms/sample)")
    print(f"Speedup factor           : {t_fortran / t_surrogate:,.0f}x\n")

    print("=== Accuracy Summary (Mean / 95th Percentile) ===")
    print(f"Qext relative error (%)  : {qext_rel.mean():.3f}% / {np.percentile(qext_rel, 95):.3f}%")
    print(f"Albedo absolute error    : {a_abs.mean():.5f} / {np.percentile(a_abs, 95):.5f}")
    print(f"Asymmetry g abs error    : {g_abs.mean():.5f} / {np.percentile(g_abs, 95):.5f}")
    print(f"F11(theta) log10 error (dex) : {f11_log_err.mean():.4f} / {np.percentile(f11_log_err, 95):.4f}")
    print(f"DoLP (-F12/F11) abs err  : {dolp_mae.mean():.4f} / {np.percentile(dolp_mae, 95):.4f}\n")

    # 4. Demo ASCII mie_sc export
    l_written = surrogate.save_mie_sc("mie_sc_surrogate_demo", 0.532, 1.5, 0.2, 1.12, 0.005)
    print(f"Exported sample ASCII file 'mie_sc_surrogate_demo' (truncated at l = {l_written}).")


if __name__ == "__main__":
    main()
