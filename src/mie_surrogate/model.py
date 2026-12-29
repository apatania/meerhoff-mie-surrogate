import torch
import torch.nn as nn

from mie_surrogate.physics import N_GAUSS_ANG

class ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))

class MieSurrogateNet(nn.Module):
    """Dual-head MLP predicting [Qext, Qsca] and angular phase-matrix elements on Gauss nodes."""

    def __init__(self, n_ang: int = N_GAUSS_ANG, hidden_dim: int = 384, n_blocks: int = 4):
        super().__init__()
        self.n_ang = n_ang
        self.stem = nn.Sequential(nn.Linear(4, hidden_dim), nn.SiLU())
        self.blocks = nn.Sequential(*[ResBlock(hidden_dim) for _ in range(n_blocks)])
        self.scalar_head = nn.Linear(hidden_dim, 2)
        self.angular_head = nn.Linear(hidden_dim, 4 * n_ang)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks(self.stem(x))
        scalars = torch.nn.functional.softplus(self.scalar_head(h))
        ang = self.angular_head(h).view(-1, 4, self.n_ang)
        return scalars, ang
