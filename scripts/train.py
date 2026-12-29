from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
import torch
from torch.utils.data import DataLoader, TensorDataset

from mie_surrogate.model import MieSurrogateNet
from mie_surrogate.physics import L_MAX, encode_inputs

def build_legendre_bases(l_max: int = L_MAX, n_angles: int = 91) -> tuple[np.ndarray, np.ndarray]:
    """Precompute P00(l, theta) and P02(l, theta) on [0, 180] deg for angular physics loss."""
    angles = np.linspace(0.0, 180.0, n_angles)
    u = np.cos(np.deg2rad(angles))

    p00 = np.zeros((l_max + 1, n_angles), dtype=np.float64)
    p02 = np.zeros((l_max + 1, n_angles), dtype=np.float64)

    p00[0] = 1.0
    if l_max >= 1:
        p00[1] = u
    for l in range(2, l_max + 1):
        p00[l] = ((2.0 * l - 1.0) * u * p00[l - 1] - (l - 1.0) * p00[l - 2]) / l

    qroot6 = -0.25 * np.sqrt(6.0)
    if l_max >= 2:
        p02[2] = qroot6 * (1.0 - u * u)
    sql4_prev = 0.0
    for l in range(3, l_max + 1):
        sql4_curr = np.sqrt(float(l * l - 4))
        p02[l] = ((2.0 * l - 1.0) * u * p02[l - 1] - sql4_prev * p02[l - 2]) / sql4_curr
        sql4_prev = sql4_curr

    return p00, p02

def make_angular_projectors(
    pca_mean: np.ndarray,
    pca_components: np.ndarray,
    z_std: np.ndarray,
    l_max: int = L_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Map normalized PCA weights z_norm -> F11(theta) and F12(theta) via a single affine layer:
      F11 = z_norm @ W11 + b11
      F12 = z_norm @ W12 + b12
    """
    p00, p02 = build_legendre_bases(l_max=l_max)
    n_pca, d_flat = pca_components.shape
    n_ang = p00.shape[1]

    # Basis vectors mapping each free GSF entry to F11(theta) and F12(theta)
    basis_f11 = np.zeros((d_flat, n_ang), dtype=np.float64)
    basis_f12 = np.zeros((d_flat, n_ang), dtype=np.float64)

    # idx 0: alpha4(0) -> not in F11/F12
    # idx 1: alpha1(1) -> P00[1]
    basis_f11[1] = p00[1]
    # idx 2: alpha4(1) -> not in F11/F12
    # idx 3..end: (6, l_max - 1) for l = 2..l_max
    for l in range(2, l_max + 1):
        base = 3 + (l - 2)
        stride = l_max - 1
        basis_f11[base + 0 * stride] = p00[l]  # alpha1(l)
        basis_f12[base + 4 * stride] = p02[l]  # beta1(l)

    scale = z_std.reshape(n_pca, 1)
    w11 = ((pca_components * scale) @ basis_f11).astype(np.float32)
    b11 = (p00[0] + pca_mean @ basis_f11).astype(np.float32)  # includes exact alpha1(0)=1

    w12 = ((pca_components * scale) @ basis_f12).astype(np.float32)
    b12 = (pca_mean @ basis_f12).astype(np.float32)
    return w11, b11, w12, b12

def load_split(path: str):
    d = np.load(path)
    x = encode_inputs(d["xeff"], d["veff"], d["nr"], d["ni"])
    return x, d["scalars"], d["gsf_flat"]

def main():
    device = torch.device("cpu")
    x_train, y_sc_train, y_gsf_train = load_split("data/train.npz")
    x_val, y_sc_val, y_gsf_val = load_split("data/val.npz")

    n_pca = 96
    hidden_dim = 384
    pca = PCA(n_components=n_pca)
    z_train = pca.fit_transform(y_gsf_train)
    z_val = pca.transform(y_gsf_val)
    print(f"PCA ({n_pca} modes) explained variance ratio: {pca.explained_variance_ratio_.sum():.6f}")

    z_std = z_train.std(axis=0, keepdims=True) + 1e-8
    z_train_norm = (z_train / z_std).astype(np.float32)
    z_val_norm = (z_val / z_std).astype(np.float32)

    w11, b11, w12, b12 = make_angular_projectors(pca.mean_, pca.components_, z_std)
    w11_t, b11_t = torch.tensor(w11, device=device), torch.tensor(b11, device=device)
    w12_t, b12_t = torch.tensor(w12, device=device), torch.tensor(b12, device=device)

    # Precompute ground-truth F11 and F12 from full uncompressed GSF for exact angular targets
    _, p02 = build_legendre_bases(L_MAX)
    p00, _ = build_legendre_bases(L_MAX)

    def exact_f11_f12(gsf_flat: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        n = gsf_flat.shape[0]
        f11 = np.outer(np.ones(n), p00[0]) + np.outer(gsf_flat[:, 1], p00[1])
        f12 = np.zeros_like(f11)
        rest = gsf_flat[:, 3:].reshape(n, 6, L_MAX - 1)
        f11 += rest[:, 0, :] @ p00[2:]
        f12 += rest[:, 4, :] @ p02[2:]
        return torch.tensor(f11, dtype=torch.float32), torch.tensor(f12, dtype=torch.float32)

    f11_train, f12_train = exact_f11_f12(y_gsf_train)
    f11_val, f12_val = exact_f11_f12(y_gsf_val)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(x_train),
            torch.tensor(y_sc_train),
            torch.tensor(z_train_norm),
            f11_train,
            f12_train,
        ),
        batch_size=512,
        shuffle=True,
    )

    model = MieSurrogateNet(n_pca=n_pca, hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

    best_val = float("inf")
    Path("checkpoints").mkdir(exist_ok=True)

    for epoch in range(1, 201):
        model.train()
        for bx, bsc, bz, bf11, bf12 in train_loader:
            pred_sc, pred_z = model(bx)

            loss_sc = torch.mean(torch.abs(pred_sc - bsc) / (bsc + 1e-3))
            loss_pca = torch.nn.functional.mse_loss(pred_z, bz)

            # Physics-informed angular loss on log10(F11) and DoLP (-F12/F11)
            pf11 = pred_z @ w11_t + b11_t
            pf12 = pred_z @ w12_t + b12_t

            log_f11_err = torch.mean(
                torch.abs(torch.log10(torch.clamp(pf11, min=1e-5)) - torch.log10(torch.clamp(bf11, min=1e-5)))
            )
            # Penalize negative F11 excursions directly
            neg_penalty = torch.mean(torch.relu(-pf11))
            dolp_err = torch.mean(
                torch.abs((-pf12 / torch.clamp(bf11, min=1e-4)) - (-bf12 / torch.clamp(bf11, min=1e-4)))
            )

            loss = loss_sc + 0.15 * loss_pca + 0.35 * log_f11_err + 0.25 * dolp_err + 2.0 * neg_penalty

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_sc, v_z = model(torch.tensor(x_val, device=device))
            val_sc_err = torch.mean(
                torch.abs(v_sc - torch.tensor(y_sc_val)) / (torch.tensor(y_sc_val) + 1e-3)
            ).item()

            vf11 = v_z @ w11_t + b11_t
            vf12 = v_z @ w12_t + b12_t
            val_log_f11 = torch.mean(
                torch.abs(torch.log10(torch.clamp(vf11, min=1e-5)) - torch.log10(torch.clamp(f11_val, min=1e-5)))
            ).item()
            val_dolp = torch.mean(
                torch.abs((-vf12 / torch.clamp(f11_val, min=1e-4)) - (-f12_val / torch.clamp(f11_val, min=1e-4)))
            ).item()
            val_loss = val_sc_err + 0.35 * val_log_f11 + 0.25 * val_dolp

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "hidden_dim": hidden_dim,
                    "pca_mean": pca.mean_,
                    "pca_components": pca.components_,
                    "pca_std": z_std.squeeze(0),
                },
                "checkpoints/meerhoff_surrogate.pt",
            )

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d} | Scalar RelErr: {val_sc_err:.5f} | "
                f"F11 LogErr (dex): {val_log_f11:.4f} | DoLP MAE: {val_dolp:.4f}"
            )

if __name__ == "__main__":
    main()
