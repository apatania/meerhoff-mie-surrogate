import os
from pathlib import Path
from mie_surrogate.dataset import build_dataset

if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    n_workers = max(1, (os.cpu_count() or 4) - 1)
    print(f"Generating training set (65,536 Sobol points) using {n_workers} workers...")
    build_dataset(n_samples=16384, out_path="data/train.npz", workers=n_workers, seed=42)
    print(f"Generating validation set (8,192 Sobol points) using {n_workers} workers...")
    build_dataset(n_samples=2048, out_path="data/val.npz", workers=n_workers, seed=123)
