from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import qmc
from tqdm import tqdm

from mie_surrogate._fortran import _meerhoff_mie
from mie_surrogate.physics import BOUNDS, L_MAX, extract_free_gsf


def sample_parameter_space(n_samples: int, seed: int = 42) -> dict[str, np.ndarray]:
    """Generate quasi-Monte Carlo Sobol samples across the 4D dimensionless space."""
    sampler = qmc.Sobol(d=4, scramble=True, seed=seed)
    u = sampler.random(n_samples)

    x_min, x_max = np.log10(BOUNDS["xeff"])
    xeff = 10.0 ** (x_min + u[:, 0] * (x_max - x_min))

    v_min, v_max = np.sqrt(BOUNDS["veff"])
    veff = (v_min + u[:, 1] * (v_max - v_min)) ** 2

    nr_min, nr_max = BOUNDS["nr"]
    nr = nr_min + u[:, 2] * (nr_max - nr_min)

    # 10% exact non-absorbing (ni = 0), 90% log-uniform over [1e-7, 0.3]
    ni = np.zeros(n_samples, dtype=np.float64)
    abs_mask = u[:, 3] > 0.10
    u_scaled = (u[abs_mask, 3] - 0.10) / 0.90
    ni[abs_mask] = 10.0 ** (-7.0 + u_scaled * (np.log10(BOUNDS["ni"][1]) + 7.0))


    return {"xeff": xeff, "veff": veff, "nr": nr, "ni": ni}


def _eval_single(args: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    xeff, veff, nr, ni = args
    lam = 1.0  # Scale invariance: fix lambda = 1.0 um
    reff = xeff * lam / (2.0 * np.pi)

    miec, gsf, _ = _meerhoff_mie.run_mie_lognormal(
        lam,
        nr,
        ni,
        reff,
        veff,
        24,      # nsubr (was 60)
        32,      # ngaur (was 64)
        1e-11,   # delta (was 1e-13)
        1e-9,    # cutoff (was 1e-13)
        L_MAX,
    )

    # miec(3)=Qsca (idx 2), miec(4)=Qext (idx 3)
    scalars = np.array([miec[3], miec[2]], dtype=np.float64)
    return scalars, gsf



def build_dataset(n_samples: int, out_path: str, workers: int = 8, seed: int = 42) -> None:
    params = sample_parameter_space(n_samples, seed=seed)
    tasks = list(zip(params["xeff"], params["veff"], params["nr"], params["ni"]))

    scalars_list = np.zeros((n_samples, 2), dtype=np.float64)
    gsf_list = np.zeros((n_samples, 6, L_MAX + 1), dtype=np.float64)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (sc, gsf) in enumerate(tqdm(ex.map(_eval_single, tasks, chunksize=32), total=n_samples)):
            scalars_list[i] = sc
            gsf_list[i] = gsf

    gsf_flat = extract_free_gsf(gsf_list).astype(np.float32)
    np.savez_compressed(
        out_path,
        xeff=params["xeff"].astype(np.float32),
        veff=params["veff"].astype(np.float32),
        nr=params["nr"].astype(np.float32),
        ni=params["ni"].astype(np.float32),
        scalars=scalars_list.astype(np.float32),
        gsf_flat=gsf_flat,
    )
