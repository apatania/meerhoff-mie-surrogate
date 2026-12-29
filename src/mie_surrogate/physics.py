import numpy as np
from scipy.special import roots_legendre

BOUNDS = {
    "xeff": (0.85, 90.0),
    "veff": (0.005, 0.60),
    "nr": (1.05, 1.24),
    "ni": (0.0, 0.30),
}

L_MAX = 550
N_GAUSS_ANG = 512  # Sufficient for exact Gauss-Legendre integration up to l = 510

def encode_inputs(xeff: np.ndarray, veff: np.ndarray, nr: np.ndarray, ni: np.ndarray) -> np.ndarray:
    x_log = np.log10(xeff)
    x_min, x_max = np.log10(BOUNDS["xeff"])
    x_norm = 2.0 * (x_log - x_min) / (x_max - x_min) - 1.0

    v_sqrt = np.sqrt(veff)
    v_min, v_max = np.sqrt(BOUNDS["veff"])
    v_norm = 2.0 * (v_sqrt - v_min) / (v_max - v_min) - 1.0

    nr_min, nr_max = BOUNDS["nr"]
    nr_norm = 2.0 * (nr - nr_min) / (nr_max - nr_min) - 1.0

    ni_log = np.log10(ni + 1e-8)
    ni_min, ni_max = np.log10(1e-8), np.log10(BOUNDS["ni"][1] + 1e-8)
    ni_norm = 2.0 * (ni_log - ni_min) / (ni_max - ni_min) - 1.0

    return np.stack([x_norm, v_norm, nr_norm, ni_norm], axis=-1).astype(np.float32)

def extract_free_gsf(gsf: np.ndarray) -> np.ndarray:
    n_samples = gsf.shape[0]
    l0 = gsf[:, 3:4, 0]
    l1 = gsf[:, [0, 3], 1]
    rest = gsf[:, :, 2:].reshape(n_samples, -1)
    return np.concatenate([l0, l1, rest], axis=1)

def reconstruct_gsf(flat: np.ndarray, l_max: int = L_MAX) -> np.ndarray:
    n_samples = flat.shape[0]
    gsf = np.zeros((n_samples, 6, l_max + 1), dtype=np.float64)
    gsf[:, 0, 0] = 1.0
    gsf[:, 3, 0] = flat[:, 0]
    gsf[:, 0, 1] = flat[:, 1]
    gsf[:, 3, 1] = flat[:, 2]
    gsf[:, :, 2:] = flat[:, 3:].reshape(n_samples, 6, l_max - 1)
    return gsf

def lognormal_geometry(reff: np.ndarray, veff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rg = reff / ((1.0 + veff) ** 2.5)
    sigma2 = np.log(1.0 + veff)
    geom_cross_sec = np.pi * (rg ** 2) * np.exp(2.0 * sigma2)
    volume = (4.0 / 3.0) * np.pi * (rg ** 3) * np.exp(4.5 * sigma2)
    return geom_cross_sec, volume

def build_gsf_quadrature(n_ang: int = N_GAUSS_ANG, l_max: int = L_MAX) -> dict[str, np.ndarray]:
    """
    Precompute generalized spherical functions P00, P02, P22, P2m2 on `n_ang`
    Gauss-Legendre nodes u = cos(theta) for forward synthesis and exact GSF projection.
    """
    u, w = roots_legendre(n_ang)
    p00 = np.zeros((l_max + 1, n_ang), dtype=np.float64)
    p02 = np.zeros((l_max + 1, n_ang), dtype=np.float64)
    p22 = np.zeros((l_max + 1, n_ang), dtype=np.float64)
    p2m2 = np.zeros((l_max + 1, n_ang), dtype=np.float64)

    p00[0] = 1.0
    p00[1] = u
    for l in range(2, l_max + 1):
        p00[l] = ((2.0 * l - 1.0) * u * p00[l - 1] - (l - 1.0) * p00[l - 2]) / l

    qroot6 = -0.25 * np.sqrt(6.0)
    p02[2] = qroot6 * (1.0 - u * u)
    p22[2] = 0.25 * (1.0 + u) ** 2
    p2m2[2] = 0.25 * (1.0 - u) ** 2

    sql4_prev = 0.0
    for l in range(3, l_max + 1):
        sql4_curr = np.sqrt(float(l * l - 4))
        twol1 = 2.0 * l - 1.0
        denom = (l - 1.0) * (l * l - 4.0)
        fac1 = twol1 * (l - 1.0) * l / denom
        fac2 = 4.0 * twol1 / denom
        fac3 = l * ((l - 1.0) ** 2 - 4.0) / denom

        p02[l] = (twol1 * u * p02[l - 1] - sql4_prev * p02[l - 2]) / sql4_curr
        p22[l] = (fac1 * u - fac2) * p22[l - 1] - fac3 * p22[l - 2]
        p2m2[l] = (fac1 * u + fac2) * p2m2[l - 1] - fac3 * p2m2[l - 2]
        sql4_prev = sql4_curr

    fl = (np.arange(l_max + 1) + 0.5)[:, None]
    return {
        "u": u,
        "w": w,
        "p00": p00,
        "p02": p02,
        "q00": fl * p00 * w[None, :],
        "q02": fl * p02 * w[None, :],
        "q22": 0.5 * fl * p22 * w[None, :],
        "q2m2": 0.5 * fl * p2m2 * w[None, :],
    }

def gsf_to_f_elements(gsf: np.ndarray, quad: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize F11, F12, F33, F34 at the Gauss-Legendre nodes from GSF (N, 6, L+1)."""
    f11 = gsf[:, 0, :] @ quad["p00"]
    f12 = gsf[:, 4, 2:] @ quad["p02"][2:]
    f33 = gsf[:, 3, :] @ quad["p00"]
    f34 = gsf[:, 5, 2:] @ quad["p02"][2:]
    return f11, f12, f33, f34

def f_elements_to_gsf(
    f11: np.ndarray, f12: np.ndarray, f33: np.ndarray, f34: np.ndarray, quad: dict[str, np.ndarray]
) -> np.ndarray:
    """Project F11, F12, F33, F34 on Gauss-Legendre nodes back into GSF (N, 6, L_MAX+1)."""
    # Normalize F11 so exact integral 0.5 * int F11(u) du == 1.0 (alpha1(0) = 1)
    norm = 0.5 * (f11 @ quad["w"])[:, None]
    f11 = f11 / np.maximum(norm, 1e-12)
    f12 = f12 / np.maximum(norm, 1e-12)
    f33 = f33 / np.maximum(norm, 1e-12)
    f34 = f34 / np.maximum(norm, 1e-12)

    n_samples = f11.shape[0]
    gsf = np.zeros((n_samples, 6, L_MAX + 1), dtype=np.float64)

    gsf[:, 0, :] = f11 @ quad["q00"].T
    gsf[:, 3, :] = f33 @ quad["q00"].T
    gsf[:, 4, 2:] = f12 @ quad["q02"][2:].T
    gsf[:, 5, 2:] = f34 @ quad["q02"][2:].T

    alfap = (f11 + f33) @ quad["q22"][2:].T
    alfam = (f11 - f33) @ quad["q2m2"][2:].T
    gsf[:, 1, 2:] = alfap + alfam  # alpha2
    gsf[:, 2, 2:] = alfap - alfam  # alpha3

    # Enforce exact Mie analytical identities at l=0, 1
    gsf[:, 0, 0] = 1.0
    gsf[:, [1, 2, 4, 5], 0] = 0.0
    gsf[:, [1, 2, 4, 5], 1] = 0.0
    return gsf

