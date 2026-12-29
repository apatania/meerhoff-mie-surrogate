import torch
import torch.nn as nn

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
    """Dual-head MLP predicting [Qext, Qsca] and PCA weights for GSF expansion."""

    def __init__(self, n_pca: int = 96, hidden_dim: int = 384, n_blocks: int = 4):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(4, hidden_dim), nn.SiLU())
        self.blocks = nn.Sequential(*[ResBlock(hidden_dim) for _ in range(n_blocks)])
        self.scalar_head = nn.Linear(hidden_dim, 2)
        self.gsf_head = nn.Linear(hidden_dim, n_pca)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks(self.stem(x))
        scalars = torch.nn.functional.softplus(self.scalar_head(h))
        pca_weights = self.gsf_head(h)
        return scalars, pca_weights
