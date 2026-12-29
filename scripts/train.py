from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from mie_surrogate.model import MieSurrogateNet
from mie_surrogate.physics import (
    N_GAUSS_ANG,
    build_gsf_quadrature,
    encode_inputs,
    gsf_to_f_elements,
    reconstruct_gsf,
)

def load_angular_split(path: str, quad: dict[str, np.ndarray]):
    d = np.load(path)
    x = encode_inputs(d["xeff"], d["veff"], d["nr"], d["ni"])
    gsf = reconstruct_gsf(d["gsf_flat"])
    f11, f12, f33, f34 = gsf_to_f_elements(gsf, quad)

    f11_safe = np.maximum(f11, 1e-6)
    y_ang = np.stack(
        [
            np.log10(f11_safe),
            np.clip(-f12 / f11_safe, -1.0, 1.0),
            np.clip(f33 / f11_safe, -1.0, 1.0),
            np.clip(f34 / f11_safe, -1.0, 1.0),
        ],
        axis=1,
    ).astype(np.float32)
    return x, d["scalars"], y_ang

def main():
    device = torch.device("cpu")
    quad = build_gsf_quadrature(N_GAUSS_ANG)

    print("Converting training/validation GSF sets to Gauss-Legendre angular targets...")
    x_train, y_sc_train, y_ang_train = load_angular_split("data/train.npz", quad)
    x_val, y_sc_val, y_ang_val = load_angular_split("data/val.npz", quad)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(x_train), torch.tensor(y_sc_train), torch.tensor(y_ang_train)),
        batch_size=512,
        shuffle=True,
    )

    hidden_dim = 384
    model = MieSurrogateNet(n_ang=N_GAUSS_ANG, hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

    best_val = float("inf")
    Path("checkpoints").mkdir(exist_ok=True)

    for epoch in range(1, 201):
        model.train()
        for bx, bsc, bang in train_loader:
            pred_sc, pred_ang = model(bx)
            loss_sc = torch.mean(torch.abs(pred_sc - bsc) / (bsc + 1e-3))
            loss_log_f11 = torch.mean(torch.abs(pred_ang[:, 0] - bang[:, 0]))
            loss_pol = torch.mean(torch.abs(pred_ang[:, 1:] - bang[:, 1:]))
            loss = loss_sc + 0.5 * loss_log_f11 + 1.0 * loss_pol

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_sc, v_ang = model(torch.tensor(x_val, device=device))
            val_sc_err = torch.mean(
                torch.abs(v_sc - torch.tensor(y_sc_val)) / (torch.tensor(y_sc_val) + 1e-3)
            ).item()
            val_f11_dex = torch.mean(torch.abs(v_ang[:, 0] - torch.tensor(y_ang_val[:, 0]))).item()
            val_pol_mae = torch.mean(torch.abs(v_ang[:, 1:] - torch.tensor(y_ang_val[:, 1:]))).item()
            val_loss = val_sc_err + 0.5 * val_f11_dex + 1.0 * val_pol_mae

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "hidden_dim": hidden_dim,
                    "n_ang": N_GAUSS_ANG,
                },
                "checkpoints/meerhoff_surrogate.pt",
            )

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d} | Scalar RelErr: {val_sc_err:.5f} | "
                f"F11 LogErr (dex): {val_f11_dex:.4f} | Pol Ratios MAE: {val_pol_mae:.4f}"
            )

if __name__ == "__main__":
    main()

