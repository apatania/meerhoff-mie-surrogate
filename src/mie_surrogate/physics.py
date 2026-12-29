import numpy as np

# Parameter bounds aligned with SIR-Ph (Chemyakin et al., 2024)
# x_eff = 2 * pi * r_eff / lambda -> [2*pi*0.15/1.065, 2*pi*5.0/0.355] = [0.885, 88.5]
BOUNDS = {
    "xeff": (0.85, 90.0),
    "veff": (0.005, 0.60),
    "nr": (1.05, 1.24),
    "ni": (0.0, 0.30),
}

L_MAX = 550  # Safe ceiling covering 100% of GSF energy up to x_eff = 90, veff = 0.6


def encode_inputs(xeff: np.ndarray, veff: np.ndarray, nr: np.ndarray, ni: np.ndarray) -> np.ndarray:
    """Transform physical dimensionless parameters into normalized [-1, 1] NN inputs."""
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
    """
    Flatten GSF array (N, 6, L_MAX+1) while stripping analytically fixed entries:
      - l=0: alpha1=1, alpha2=alpha3=beta1=beta2=0 (only alpha4 varies)
      - l=1: alpha2=alpha3=beta1=beta2=0 (only alpha1, alpha4 vary)
    """
    n_samples = gsf.shape[0]
    l0 = gsf[:, 3:4, 0]                        # (N, 1) -> alpha4(0)
    l1 = gsf[:, [0, 3], 1]                     # (N, 2) -> alpha1(1), alpha4(1)
    rest = gsf[:, :, 2:].reshape(n_samples, -1) # (N, 6 * (L_MAX - 1))
    return np.concatenate([l0, l1, rest], axis=1)


def reconstruct_gsf(flat: np.ndarray, l_max: int = L_MAX) -> np.ndarray:
    """Reconstruct full (N, 6, l_max+1) GSF array with exact physical zeros/ones."""
    n_samples = flat.shape[0]
    gsf = np.zeros((n_samples, 6, l_max + 1), dtype=np.float64)
    gsf[:, 0, 0] = 1.0                         # Exact normalization alpha1(0) = 1
    gsf[:, 3, 0] = flat[:, 0]                  # alpha4(0)
    gsf[:, 0, 1] = flat[:, 1]                  # alpha1(1) = 3 * <cos theta>
    gsf[:, 3, 1] = flat[:, 2]                  # alpha4(1)
    gsf[:, :, 2:] = flat[:, 3:].reshape(n_samples, 6, l_max - 1)
    return gsf


def lognormal_geometry(reff: np.ndarray, veff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Analytical geometrical cross-section G and mean volume V for idis=5 log-normal."""
    rg = reff / ((1.0 + veff) ** 2.5)
    sigma2 = np.log(1.0 + veff)
    geom_cross_sec = np.pi * (rg ** 2) * np.exp(2.0 * sigma2)
    volume = (4.0 / 3.0) * np.pi * (rg ** 3) * np.exp(4.5 * sigma2)
    return geom_cross_sec, volume
