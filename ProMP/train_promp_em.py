#!/usr/bin/env python3
"""
Train Probabilistic Movement Primitives (ProMPs) with EM on trajectory CSVs.

Each trajectory CSV is one demonstration. By default, demos are grouped by the
parent folder name (task id) and a separate model is trained per task.
"""
from __future__ import annotations

import argparse 
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class Demo:
    time: np.ndarray
    y: np.ndarray
    task: str
    group_relpath: Path
    path: Path


def read_trajectory_csv(path): 
    try:
        data = np.genfromtxt(path, delimiter=",", skip_header=1)
        if data.ndim == 1 or data.shape[1] < 3:
            print(f"Skipping malformed CSV: {path}")
            return None, None

        data = data.astype(float)
        finite_mask = np.isfinite(data).all(axis=1)
        data = data[finite_mask]

        if data.shape[0] < 2:
            print(f"⚠️ Skipping short CSV: {path}")
            return None, None

        time = data[:, 0]
        y = data[:, 1:3]
        return time, y

    except Exception as e:
        print(f"⚠️ Failed to read {path}: {e}")
        return None, None


def load_demos(output_dir: Path) -> List[Demo]:
    demos: List[Demo] = []
    for csv_path in output_dir.rglob("*-trajectory.csv"):
        time, y = read_trajectory_csv(csv_path)
        if time is None:
            continue
        if time.size < 2:
            continue

        group_relpath = csv_path.parent.relative_to(output_dir)
        task = csv_path.parent.relative_to(output_dir).as_posix()

        demos.append(
            Demo(
                time=time,
                y=y,
                task=task,
                group_relpath=group_relpath,
                path=csv_path,
            )
        )

    demos.sort(key=lambda d: d.path.as_posix())
    return demos

def normalize_time(time: np.ndarray) -> np.ndarray:
    t0 = float(time[0])
    t1 = float(time[-1])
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
    phi = make_rbf_basis(t_norm, n_basis, width)  # (T, K)
    if dims == 1:
        return phi
    eye = np.eye(dims)
    return np.kron(eye, phi)  # (T*D, K*D)


def stack_observations(y: np.ndarray) -> np.ndarray:
    return y.T.reshape(-1)


def init_promp_params(
    weight_dim: int, demos: List[Demo], y_mean: np.ndarray, y_std: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    mu_w = np.zeros(weight_dim)
    sigma_w = np.eye(weight_dim)
    # Initialize noise variance from normalized data variance.
    all_y = np.concatenate(
    [stack_observations((d.y - y_mean) / y_std) for d in demos],
    axis=0
)
    sigma_y = float(np.var(all_y)) if all_y.size else 1.0
    sigma_y = max(sigma_y, 1e-3)
    return mu_w, sigma_w, sigma_y


def em_train_promp(
    demos: List[Demo],
    n_basis: int,
    width: float,
    max_iters: int,
    tol: float,
) -> Dict[str, np.ndarray]:
    if not demos:
        raise ValueError("No demonstrations provided.")

    dims = demos[0].y.shape[1]
    weight_dim = n_basis * dims
    all_y = np.concatenate([d.y for d in demos], axis=0)
    y_mean = np.mean(all_y, axis=0)
    y_std = np.std(all_y, axis=0)
    y_std = np.where(y_std < 1e-6, 1.0, y_std)

    mu_w, sigma_w, sigma_y = init_promp_params(weight_dim, demos, y_mean, y_std)

    reg = 1e-3
    sigma_y = max(float(sigma_y), 1e-3)

    for _ in range(max_iters):
        mu_w_prev = mu_w.copy()
        post_means = []
        post_covs = []
        sum_res = 0.0
        sum_trace = 0.0
        total_obs = 0

        for demo in demos:
            Phi = make_design_matrix(demo.time, n_basis, width, dims)
            y_norm = (demo.y - y_mean) / y_std
            y = stack_observations(y_norm)
            total_obs += y.size

            sigma_w = 0.5 * (sigma_w + sigma_w.T)
            sigma_w_reg = sigma_w + reg * np.eye(weight_dim)
            sigma_w_inv = np.linalg.inv(sigma_w_reg)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                a = sigma_w_inv + (Phi.T @ Phi) / sigma_y + reg * np.eye(weight_dim)
            a = 0.5 * (a + a.T)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                rhs = sigma_w_inv @ mu_w + (Phi.T @ y) / sigma_y
            try:
                L = np.linalg.cholesky(a)
                m_w = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
                s_w = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(weight_dim)))
            except np.linalg.LinAlgError:
                s_w = np.linalg.inv(a + reg * np.eye(weight_dim))
                m_w = s_w @ rhs

            post_means.append(m_w)
            post_covs.append(s_w)

            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                resid = y - Phi @ m_w
                sum_res += resid @ resid
                sum_trace += np.trace(Phi @ s_w @ Phi.T)

        mu_w = np.mean(post_means, axis=0)

        sigma_w = np.zeros((weight_dim, weight_dim))
        for m_w, s_w in zip(post_means, post_covs):
            diff = (m_w - mu_w).reshape(-1, 1)
            sigma_w += s_w + diff @ diff.T
        sigma_w /= max(len(demos), 1)

        sigma_y = float((sum_res + sum_trace) / max(total_obs, 1))
        if not np.isfinite(sigma_y):
            sigma_y = 1.0
        sigma_y = max(sigma_y, 1e-3)

        if np.linalg.norm(mu_w - mu_w_prev) < tol:
            break

    return {
        "mu_w": mu_w,
        "sigma_w": sigma_w,
        "sigma_y": np.array([sigma_y]),
        "n_basis": np.array([n_basis]),
        "width": np.array([width]),
        "dims": np.array([dims]),
        "y_mean": y_mean,
        "y_std": y_std,
    }


def train_by_group(
    demos: List[Demo],
    n_basis: int,
    width: float,
    max_iters: int,
    tol: float,
    output_dir: Path,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    by_group: Dict[Path, List[Demo]] = {}
    for demo in demos:
        by_group.setdefault(demo.group_relpath, []).append(demo)

    saved: Dict[str, Path] = {}
    for group_relpath, group_demos in by_group.items():
        model = em_train_promp(group_demos, n_basis, width, max_iters, tol)

        model_folder = output_dir / group_relpath
        model_folder.mkdir(parents=True, exist_ok=True)
        model_path = model_folder / "promp_em.npz"
        np.savez(model_path, **model)

        saved[str(group_relpath)] = model_path

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ProMPs with EM.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Root folder that contains trajectory.csv files.",
    )
    parser.add_argument("--n_basis", type=int, default=20, help="Number of RBF bases.")
    parser.add_argument("--width", type=float, default=0.05, help="RBF width.")
    parser.add_argument("--max_iters", type=int, default=50, help="EM iterations.")
    parser.add_argument("--tol", type=float, default=1e-4, help="Convergence tolerance.")
    parser.add_argument(
        "--model_dir",
        type=str,
        default="ProMP/models",
        help="Folder to save trained models.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_dir).expanduser().resolve()
    model_dir = Path(args.model_dir).expanduser().resolve()

    demos = load_demos(output_root)
    if not demos:
        raise SystemExit(f"No trajectory CSVs found under {output_root}")

    saved = train_by_group(
        demos=demos,
        n_basis=args.n_basis,
        width=args.width,
        max_iters=args.max_iters,
        tol=args.tol,
        output_dir=model_dir,
    )

    print(json.dumps({k: str(v) for k, v in saved.items()}, indent=2))


if __name__ == "__main__":
    main()
