#!/usr/bin/env python3
"""
Visualize a trained ProMP model: mean trajectory and samples vs demos.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Tuple

import numpy as np

_root_dir = Path(__file__).resolve().parent
_mpl_cache = _root_dir / ".mplcache"
_cache_home = _root_dir / ".cache"
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_home))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt

np.seterr(all="ignore")


def make_rbf_basis(t: np.ndarray, n_basis: int, width: float) -> np.ndarray:
    centers = np.linspace(0.0, 1.0, num=n_basis)
    diff = t[:, None] - centers[None, :]
    basis = np.exp(-0.5 * (diff / width) ** 2)
    basis /= basis.sum(axis=1, keepdims=True)
    return basis


def make_design_matrix(t: np.ndarray, n_basis: int, width: float, dims: int) -> np.ndarray:
    phi = make_rbf_basis(t, n_basis, width)
    if dims == 1:
        return phi
    return np.kron(np.eye(dims), phi)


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


def read_demo(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", skip_header=1).astype(float)
    data = data[np.isfinite(data).all(axis=1)]
    time = data[:, 0]
    y = data[:, 1:3]
    return time, y


def sample_trajectories(model, t: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    Phi = make_design_matrix(t, model["n_basis"], model["width"], model["dims"])
    cov = make_psd(model["sigma_w"])
    w = rng.multivariate_normal(model["mu_w"], cov, size=n_samples)
    y = w @ Phi.T
    y = y.reshape(n_samples, model["dims"], t.size).transpose(0, 2, 1)
    y = y * model["y_std"] + model["y_mean"]
    return y


def mean_trajectory(model, t: np.ndarray) -> np.ndarray:
    Phi = make_design_matrix(t, model["n_basis"], model["width"], model["dims"])
    y = Phi @ model["mu_w"]
    y = y.reshape(model["dims"], t.size).T
    y = y * model["y_std"] + model["y_mean"]
    return y


def make_psd(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    cov = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, eps)
    return vecs @ np.diag(vals) @ vecs.T


def normalize_time(time: np.ndarray) -> np.ndarray:
    t0 = float(time[0])
    t1 = float(time[-1])
    if t1 <= t0:
        return np.linspace(0.0, 1.0, num=time.shape[0])
    return (time - t0) / (t1 - t0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize ProMP model.")
    parser.add_argument("--model", required=True, type=str, help="Path to .npz model.")
    parser.add_argument("--demo", required=True, type=str, help="One demo CSV to overlay.")
    parser.add_argument("--n_samples", type=int, default=5, help="Number of samples.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output PNG path. If omitted, mirrors model path into vis_root.",
    )
    parser.add_argument(
        "--model_root",
        type=str,
        default="ProMP/models",
        help="Root folder for models, used to mirror folder structure.",
    )
    parser.add_argument(
        "--vis_root",
        type=str,
        default="ProMP/vis",
        help="Root folder for visualization outputs.",
    )
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    demo_path = Path(args.demo).resolve()
    model_root = Path(args.model_root).resolve()
    vis_root = Path(args.vis_root).resolve()

    model = load_model(model_path)
    time, y_demo = read_demo(demo_path)
    t_norm = normalize_time(time)

    y_mean = mean_trajectory(model, t_norm)
    rng = np.random.default_rng(0)
    samples = sample_trajectories(model, t_norm, args.n_samples, rng)

    if args.out is not None:
        out_path = Path(args.out).resolve()
    else:
        try:
            rel_model_folder = model_path.parent.relative_to(model_root)
            out_path = vis_root / rel_model_folder / "promp_visualization.png"
        except ValueError:
            out_path = vis_root / model_path.stem / "promp_visualization.png"

    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(y_demo[:, 0], y_demo[:, 1], color="black", linewidth=2, label="demo")
    ax.plot(y_mean[:, 0], y_mean[:, 1], color="tab:blue", linewidth=2, label="mean")

    for i in range(samples.shape[0]):
        ax.plot(
            samples[i, :, 0],
            samples[i, :, 1],
            color="tab:orange",
            alpha=0.5,
            linewidth=1,
            label="sample" if i == 0 else None,
        )
    ax.invert_yaxis()
    ax.set_aspect("equal", "box")
    ax.set_title("ProMP mean and samples")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(str(out_path))

if __name__ == "__main__":
    main()
