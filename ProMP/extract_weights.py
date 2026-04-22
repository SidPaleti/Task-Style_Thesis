#!/usr/bin/env python3
"""
Extract ProMP weight vectors from trajectory CSVs using a trained model,
while preserving folder structure.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


# ------------------------------------------------------------
# Shared utilities
# ------------------------------------------------------------

def normalize_time(time: np.ndarray) -> np.ndarray:
    t0, t1 = float(time[0]), float(time[-1])
    if t1 <= t0:
        return np.linspace(0.0, 1.0, num=time.shape[0])
    return (time - t0) / (t1 - t0)


def make_rbf_basis(t: np.ndarray, n_basis: int, width: float) -> np.ndarray:
    centers = np.linspace(0.0, 1.0, num=n_basis)
    diff = t[:, None] - centers[None, :]
    basis = np.exp(-0.5 * (diff / width) ** 2)
    basis /= basis.sum(axis=1, keepdims=True)
    return basis


def make_design_matrix(time: np.ndarray, n_basis: int, width: float, dims: int) -> np.ndarray:
    t_norm = normalize_time(time)
    phi = make_rbf_basis(t_norm, n_basis, width)
    if dims == 1:
        return phi
    return np.kron(np.eye(dims), phi)


def read_trajectory_csv(path: Path):
    data = np.genfromtxt(path, delimiter=",", skip_header=1).astype(float)
    data = data[np.isfinite(data).all(axis=1)]
    if data.ndim == 1 or data.shape[1] < 3:
        raise ValueError(f"Bad CSV format: {path}")
    time = data[:, 0]
    y = data[:, 1:3]
    return time, y


def load_model(path: Path):
    data = np.load(path)
    return {
        "mu_w": data["mu_w"],
        "sigma_w": data["sigma_w"],
        "sigma_y": float(data["sigma_y"][0]),
        "n_basis": int(data["n_basis"][0]),
        "width": float(data["width"][0]),
        "dims": int(data["dims"][0]),
        "y_mean": data["y_mean"],
        "y_std": data["y_std"],
    }


# ------------------------------------------------------------
# Weight extraction
# ------------------------------------------------------------

def extract_weights(model, time, y):
    Phi = make_design_matrix(time, model["n_basis"], model["width"], model["dims"])

    y_norm = (y - model["y_mean"]) / model["y_std"]
    y_vec = y_norm.T.reshape(-1)

    sigma_y = model["sigma_y"]
    sigma_w = model["sigma_w"]
    mu_w = model["mu_w"]

    A = sigma_w @ Phi.T
    S = Phi @ sigma_w @ Phi.T + sigma_y * np.eye(Phi.shape[0])
    w_map = mu_w + A @ np.linalg.solve(S, y_vec - Phi @ mu_w)

    return w_map


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Extract ProMP weights from trajectories.")
    parser.add_argument("--model", required=True, help="Path to trained ProMP .npz")
    parser.add_argument("--model_root", default="models", help="Root folder containing all models")
    parser.add_argument("--trajectory_root", default="output", help="Root folder with trajectories")
    parser.add_argument("--weights_root", default="weights", help="Root folder to save weights")

    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    model_root = Path(args.model_root).resolve()
    traj_root = Path(args.trajectory_root).resolve()
    weights_root = Path(args.weights_root).resolve()

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    model = load_model(model_path)

    # Example:
    # model_path = models/user1digit/Task 0/promp_em.npz
    # rel_group  = user1digit/Task 0
    try:
        rel_group = model_path.parent.relative_to(model_root)
    except ValueError:
        raise RuntimeError(
            f"Model path {model_path} is not inside model_root {model_root}"
        )

    traj_dir = traj_root / rel_group
    if not traj_dir.exists():
        raise RuntimeError(f"Could not find trajectory directory: {traj_dir}")

    weights = []
    paths = []

    for csv_path in sorted(traj_dir.glob("*-trajectory.csv")):
        try:
            time, y = read_trajectory_csv(csv_path)

            if (
                time.ndim != 1 or
                y.ndim != 2 or
                time.size < 2 or
                y.shape[0] < 2
            ):
                print(f"Skipping malformed file: {csv_path}")
                continue

            w = extract_weights(model, time, y)
            weights.append(w)
            paths.append(str(csv_path))

        except Exception as e:
            print(f"Skipping {csv_path} due to error: {e}")
            continue

    if not weights:
        raise RuntimeError(f"No valid trajectories found in {traj_dir}")

    weights = np.stack(weights)

    out_dir = weights_root / rel_group
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "weights.npz"

    np.savez(
        out_path,
        weights=weights,
        paths=np.array(paths),
        group=str(rel_group),
    )

    print(f"Saved {weights.shape[0]} weight vectors to {out_path}")


if __name__ == "__main__":
    main()