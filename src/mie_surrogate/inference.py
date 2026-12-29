from pathlib import Path
import numpy as np
import torch

from mie_surrogate.model import MieSurrogateNet
from mie_surrogate.physics import (
    N_GAUSS_ANG,
    build_gsf_quadrature,
    encode_inputs,
    f_elements_to_gsf,
    lognormal_geometry,
)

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
    gsf = pred["gsf"][idx]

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
        n_ang = ckpt.get("n_ang", N_GAUSS_ANG)
        self.quad = build_gsf_quadrature(n_ang)

        self.model = MieSurrogateNet(
            n_ang=n_ang,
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

        scalars, ang = self.model(x_in)
        scalars = scalars.cpu().numpy()
        ang = ang.cpu().numpy().astype(np.float64)

        f11 = 10.0 ** ang[:, 0, :]
        dolp = np.clip(ang[:, 1, :], -1.0, 1.0)
        f12 = -dolp * f11
        f33 = np.clip(ang[:, 2, :], -1.0, 1.0) * f11
        f34 = np.clip(ang[:, 3, :], -1.0, 1.0) * f11

        gsf = f_elements_to_gsf(f11, f12, f33, f34, self.quad)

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
        pred = self.predict(wavelength, reff, veff, nr, ni)
        return export_mie_sc(out_path, wavelength, reff, veff, nr, ni, pred, idx=0, tol=tol)
