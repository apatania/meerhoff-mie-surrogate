from pathlib import Path
import numpy as np
import torch

from mie_surrogate.model import MieSurrogateNet
from mie_surrogate.physics import encode_inputs, lognormal_geometry, reconstruct_gsf

def export_mie_sc(
    out_path: str | Path,
    wavelength: float,
    reff: float,
    veff: float,
    nr: float,
    ni: float,
    pred: dict[str, np.ndarray],
    idx: int = 0,
    tol: float = 1e-10,
) -> int:
    """Write a Meerhoff Mie v3.0 compatible 'mie_sc' ASCII file for sample `idx`."""
    gsf = pred["gsf"][idx]  # (6, L_MAX + 1)

    # Dynamically trim trailing rows where all 6 GSF coefficients fall below tolerance
    active_l = np.where(np.max(np.abs(gsf), axis=0) > tol)[0]
    l_max = int(active_l[-1]) if len(active_l) > 0 else 1

    lines = [
        " EXPANSION COEFFICIENTS SCATTERING MATRIX",
        " PRODUCED BY THE MEERHOFF MIE NEURAL SURROGATE (V3.0 FORMAT) ",
        f" lambda= {wavelength:11.7f} Re(m) = {nr:11.7f} Im(m) = {ni:11.7f} ",
        " Size distribution : log normal                              ",
        f" reff   = {reff:11.7f} veff  = {veff:11.7f}                    ",
        " rmin   =   0.0000000 rmax  =   0.0000000 (neural surrogate) ",
        " r integration with   0 interval(s) of   0 Gauss points      ",
        f" single scattering albedo  a  ={pred['a'][idx]:22.14E}",
        f" asymmetry parameter <cos th> ={pred['g'][idx]:22.14E}",
        f" extinction efficiency  Qext  ={pred['Qext'][idx]:22.14E}",
        f" scattering efficiency  Qsca  ={pred['Qsca'][idx]:22.14E}",
        f" geometrical cross section G  ={pred['G'][idx]:22.14E}",
        f" average volume            V  ={pred['V'][idx]:22.14E}",
        "   l       alpha1             alpha2             alpha3             alpha4             beta1              beta2       ",
    ]

    for l in range(l_max + 1):
        c = gsf[:, l]
        lines.append(
            f"{l:4d}{c[0]:19.14f}{c[1]:19.14f}{c[2]:19.14f}{c[3]:19.14f}{c[4]:19.14f}{c[5]:19.14f}"
        )
    lines.append(
        f"{-1:4d}{0.0:19.14f}{0.0:19.14f}{0.0:19.14f}{0.0:19.14f}{0.0:19.14f}{0.0:19.14f}"
    )

    Path(out_path).write_text("\n".join(lines) + "\n", encoding="ascii")
    return l_max

class MeerhoffSurrogate:
    def __init__(self, checkpoint_path: str | Path, device: str = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.pca_mean = ckpt["pca_mean"]              # (D,)
        self.pca_components = ckpt["pca_components"]  # (n_pca, D)
        self.pca_std = ckpt["pca_std"]                # (n_pca,)

        self.model = MieSurrogateNet(
            n_pca=len(self.pca_std),
            hidden_dim=ckpt.get("hidden_dim", 384),
        ).to(self.device)

        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    @torch.no_grad()
    def predict(
        self,
        wavelength: np.ndarray,
        reff: np.ndarray,
        veff: np.ndarray,
        nr: np.ndarray,
        ni: np.ndarray,
    ) -> dict[str, np.ndarray]:
        wavelength, reff, veff, nr, ni = map(
            lambda a: np.atleast_1d(np.asarray(a, dtype=np.float64)),
            (wavelength, reff, veff, nr, ni),
        )
        xeff = 2.0 * np.pi * reff / wavelength
        x_in = torch.from_numpy(encode_inputs(xeff, veff, nr, ni)).to(self.device)

        scalars, pca_norm = self.model(x_in)
        scalars = scalars.cpu().numpy()
        pca_weights = pca_norm.cpu().numpy() * self.pca_std

        gsf_flat = pca_weights @ self.pca_components + self.pca_mean
        gsf = reconstruct_gsf(gsf_flat)

        # Zero out unphysical high-l PCA noise beyond the Wiscombe Mie series bound
        l_idx = np.arange(gsf.shape[2])[None, :]
        l_phys_max = np.ceil(2.4 * xeff * (1.0 + 3.0 * np.sqrt(veff)) + 25.0)[:, None]
        gsf = np.where(l_idx[:, None, :] <= l_phys_max[:, :, None], gsf, 0.0)

        

        q_ext = scalars[:, 0]
        q_sca = np.minimum(scalars[:, 1], q_ext)
        albedo = q_sca / np.maximum(q_ext, 1e-12)
        g = gsf[:, 0, 1] / 3.0
        geom_cross_sec, volume = lognormal_geometry(reff, veff)

        return {
            "a": albedo,
            "g": g,
            "Qext": q_ext,
            "Qsca": q_sca,
            "Cext": q_ext * geom_cross_sec,
            "Csca": q_sca * geom_cross_sec,
            "G": geom_cross_sec,
            "V": volume,
            "gsf": gsf,
        }
    def save_mie_sc(
            self,
            out_path: str | Path,
            wavelength: float,
            reff: float,
            veff: float,
            nr: float,
            ni: float,
            tol: float = 1e-10,
        ) -> int:
            """Predict optical properties for a single ensemble and write a 'mie_sc' file."""
            pred = self.predict(wavelength, reff, veff, nr, ni)
            return export_mie_sc(out_path, wavelength, reff, veff, nr, ni, pred, idx=0, tol=tol)