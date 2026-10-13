#!/usr/bin/env python3
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge


# ------------------------------------------------------------
# ProMP decode helpers
# ------------------------------------------------------------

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
    phi = make_rbf_basis(t_norm, n_basis, width)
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


def decode_weights_to_trajectory(model, w: np.ndarray, n_steps: int = 100) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n_steps)
    Phi = make_design_matrix(t, model["n_basis"], model["width"], model["dims"])

    # Block ordering: [all_x, all_y]
    y_norm = Phi @ w
    y_norm = y_norm.reshape(model["dims"], n_steps).T

    y = y_norm * model["y_std"] + model["y_mean"]
    return y


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def make_psd(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    cov = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, eps)
    return vecs @ np.diag(vals) @ vecs.T


def gaussian_fuse(mu_task, Sigma_task, mu_style, Sigma_style, eps: float = 1e-6):
    Sigma_task = make_psd(Sigma_task, eps)
    Sigma_style = make_psd(Sigma_style, eps)

    inv_task = np.linalg.inv(Sigma_task)
    inv_style = np.linalg.inv(Sigma_style)

    Sigma_u = np.linalg.inv(inv_task + inv_style)
    mu_u = Sigma_u @ (inv_task @ mu_task + inv_style @ mu_style)
    Sigma_u = make_psd(Sigma_u, eps)
    return mu_u, Sigma_u


def build_path_to_weight(weights_root: Path):
    path_to_weight = {}

    for f in weights_root.rglob("weights.npz"):
        data = np.load(f, allow_pickle=True)
        weights = data["weights"]
        paths = data["paths"]

        if len(paths) != weights.shape[0]:
            raise ValueError(f"Mismatch in {f}: {len(paths)} paths vs {weights.shape[0]} weights")

        for p, w in zip(paths, weights):
            path_to_weight[str(p)] = w

    if not path_to_weight:
        raise RuntimeError(f"No weight samples found under {weights_root.resolve()}")

    return path_to_weight


def get_pc_columns(df: pd.DataFrame):
    pcs = [c for c in df.columns if c.startswith("PC")]
    if not pcs:
        raise RuntimeError("No PC columns found in KPCA CSV.")
    return pcs


def infer_target_task_family(task_model_path: Path, fallback: str) -> str:
    lower_parts = [p.lower() for p in task_model_path.parts]

    for p in lower_parts:
        if "digit" in p:
            return "digit"
        if "letters" in p or "letter" in p:
            return "letter"

    # fallback from class name like "Task 3" vs "Task A"
    class_id = task_model_path.parent.name
    m = re.match(r"Task\s+(.+)", class_id, re.IGNORECASE)
    if m:
        tok = m.group(1).strip()
        if tok.isdigit():
            return "digit"
        return "letter"

    return fallback


def choose_latent_baseline(
    df: pd.DataFrame,
    pc_cols: list[str],
    target_task_family: str,
    target_class_id: str,
) -> tuple[np.ndarray, str]:
    # Best: same task family + same class
    mask_class = (df["task_id"] == target_task_family) & (df["class_id"] == target_class_id)
    if mask_class.any():
        Z_ref = df.loc[mask_class, pc_cols].to_numpy().mean(axis=0, keepdims=True)
        return Z_ref, f"class baseline: {target_task_family}/{target_class_id}"

    # Fallback: same task family
    mask_family = (df["task_id"] == target_task_family)
    if mask_family.any():
        Z_ref = df.loc[mask_family, pc_cols].to_numpy().mean(axis=0, keepdims=True)
        return Z_ref, f"task-family baseline: {target_task_family}"

    # Last fallback: global
    Z_ref = df[pc_cols].to_numpy().mean(axis=0, keepdims=True)
    return Z_ref, "global baseline"


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Reconstruct personalized trajectories from KPCA + ProMP.")
    parser.add_argument("--kpca_csv", type=Path, default=Path("kpca_anova_input.csv"))
    parser.add_argument("--weights_root", type=Path, default=Path("weights"))
    parser.add_argument("--task_model", type=Path, required=True,
                        help="Task ProMP model to personalize.")
    parser.add_argument("--user", type=str, required=True,
                        help="User ID, e.g. user1")
    parser.add_argument("--style_source_task", type=str, choices=["digit", "letter"], default="letter",
                        help="Task family to estimate style from.")
    parser.add_argument("--style_pcs", nargs="+", required=True,
                        help="PCs labeled user-dominated by ANOVA, e.g. PC6")
    parser.add_argument("--ridge_alpha", type=float, default=1.0)
    parser.add_argument("--style_gain", type=float, default=1.0,
                        help="Scale on the style offset in weight space (1.0 = as estimated).")
    parser.add_argument("--n_steps", type=int, default=100)
    parser.add_argument("--n_traj_samples", type=int, default=5)
    parser.add_argument("--fusion_mode", choices=["shift", "gaussian", "interp"], default="shift",
                        help="shift: mu_task + style offset (default). gaussian: product of task and "
                             "style Gaussians (style covariance is near-degenerate, so this tends to "
                             "wash out the offset). interp: blend task and style means.")
    parser.add_argument("--interp_alpha", type=float, default=0.2,
                        help="Used only if fusion_mode=interp")
    parser.add_argument("--out_dir", type=Path, default=Path("reconstruction_out"))
    args = parser.parse_args()

    # Resolve paths
    kpca_csv = args.kpca_csv.resolve()
    weights_root = args.weights_root.resolve()
    task_model_path = args.task_model.resolve()
    out_dir = args.out_dir.resolve()

    # Load KPCA table
    df = pd.read_csv(kpca_csv)
    pc_cols = get_pc_columns(df)

    for c in ["user_id", "task_id", "class_id", "path"]:
        if c not in df.columns:
            raise ValueError(f"Missing required column {c!r} in {kpca_csv}")

    for c in args.style_pcs:
        if c not in df.columns:
            raise ValueError(f"Requested style PC {c!r} not in CSV")

    # Build X aligned to KPCA CSV row order
    path_to_weight = build_path_to_weight(weights_root)
    X = []
    missing_paths = []

    for p in df["path"]:
        p = str(p)
        if p not in path_to_weight:
            missing_paths.append(p)
        else:
            X.append(path_to_weight[p])

    if missing_paths:
        raise RuntimeError(
            f"{len(missing_paths)} paths from KPCA CSV were not found in weights lookup.\n"
            f"First missing example:\n{missing_paths[0]}"
        )

    X = np.vstack(X)
    Z = df[pc_cols].to_numpy()

    # Approximate inverse: KPCA latent -> ProMP weights
    inv_model = Ridge(alpha=args.ridge_alpha)
    inv_model.fit(Z, X)

    # User rows from chosen style source task
    user_mask = (df["user_id"] == args.user) & (df["task_id"] == args.style_source_task)
    user_df = df.loc[user_mask].copy()

    if user_df.empty:
        raise RuntimeError(
            f"No rows found for user={args.user!r}, style_source_task={args.style_source_task!r}"
        )

    style_idx = [pc_cols.index(pc) for pc in args.style_pcs]

    # Load target task model and infer baseline family/class
    task_model = load_model(task_model_path)
    target_class_id = task_model_path.parent.name
    target_task_family = infer_target_task_family(task_model_path, fallback=args.style_source_task)

    # Better latent baseline: keep non-style dimensions realistic
    Z_ref, baseline_desc = choose_latent_baseline(
        df=df,
        pc_cols=pc_cols,
        target_task_family=target_task_family,
        target_class_id=target_class_id,
    )

    # Style = the user's deviation from the population mean on the style PCs only.
    # Applied to the class baseline latent, then mapped to a weight-space *shift*
    # relative to the baseline, so the task shape (mu_task) is preserved and only the
    # style offset is added. (Decoding absolute weights from a lossy inverse model
    # would replace the task shape with a blurred global average.)
    Z_user = user_df[pc_cols].to_numpy()
    Z_pop_mean = df[pc_cols].to_numpy().mean(axis=0)

    Z_style_injected = np.repeat(Z_ref, Z_user.shape[0], axis=0)
    Z_style_injected[:, style_idx] += Z_user[:, style_idx] - Z_pop_mean[style_idx]

    # Decode latent style samples into weight-space offsets
    W_ref = inv_model.predict(Z_ref)
    W_style_offsets = inv_model.predict(Z_style_injected) - W_ref

    W_style_samples = task_model["mu_w"][None, :] + args.style_gain * W_style_offsets

    # Style Gaussian in weight space
    mu_style = np.mean(W_style_samples, axis=0)
    if W_style_samples.shape[0] > 1:
        Sigma_style = np.cov(W_style_samples, rowvar=False)
    else:
        Sigma_style = np.eye(W_style_samples.shape[1]) * 1e-3
    Sigma_style = make_psd(Sigma_style, eps=1e-6)

    # Task model stats
    mu_task = task_model["mu_w"]
    Sigma_task = task_model["sigma_w"]

    # Fusion
    if args.fusion_mode == "shift":
        mu_personalized = mu_style
        Sigma_personalized = Sigma_task.copy()
    elif args.fusion_mode == "gaussian":
        mu_personalized, Sigma_personalized = gaussian_fuse(
            mu_task, Sigma_task, mu_style, Sigma_style
        )
    else:
        lam = float(args.interp_alpha)
        mu_personalized = (1.0 - lam) * mu_task + lam * mu_style
        Sigma_personalized = Sigma_task.copy()

    # Decode trajectories
    y_generic = decode_weights_to_trajectory(task_model, mu_task, n_steps=args.n_steps)
    y_style = decode_weights_to_trajectory(task_model, mu_style, n_steps=args.n_steps)
    y_personalized = decode_weights_to_trajectory(task_model, mu_personalized, n_steps=args.n_steps)

    # Samples
    rng = np.random.default_rng(0)
    W_personalized_samples = rng.multivariate_normal(
        mean=mu_personalized,
        cov=make_psd(Sigma_personalized),
        size=args.n_traj_samples
    )
    Y_personalized_samples = np.stack(
        [decode_weights_to_trajectory(task_model, w, n_steps=args.n_steps) for w in W_personalized_samples],
        axis=0
    )

    # Save
    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        out_dir / "personalization_result.npz",
        mu_style=mu_style,
        Sigma_style=Sigma_style,
        mu_task=mu_task,
        Sigma_task=Sigma_task,
        mu_personalized=mu_personalized,
        Sigma_personalized=Sigma_personalized,
        y_generic=y_generic,
        y_style=y_style,
        y_personalized=y_personalized,
        W_style_samples=W_style_samples,
        W_personalized_samples=W_personalized_samples,
        user=np.array([args.user]),
        style_source_task=np.array([args.style_source_task]),
        target_task_family=np.array([target_task_family]),
        target_class_id=np.array([target_class_id]),
        baseline_desc=np.array([baseline_desc]),
        style_pcs=np.array(args.style_pcs, dtype=object),
        task_model=np.array([str(task_model_path)]),
        fusion_mode=np.array([args.fusion_mode]),
        interp_alpha=np.array([args.interp_alpha]),
    )

    np.savetxt(out_dir / "generic_mean_trajectory.csv", y_generic, delimiter=",", header="x,y", comments="")
   ## np.savetxt(out_dir / "style_only_mean_trajectory.csv", y_style, delimiter=",", header="x,y", comments="")
    np.savetxt(out_dir / "personalized_mean_trajectory.csv", y_personalized, delimiter=",", header="x,y", comments="")

    # Plot
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(y_generic[:, 0], y_generic[:, 1], label="Generic", linewidth=2)
    #ax.plot(y_style[:, 0], y_style[:, 1], label="style-only mean", linewidth=2, linestyle="--")
    ax.plot(y_personalized[:, 0], y_personalized[:, 1], label="KPCA", linewidth=2)


    ax.set_aspect("equal", "box")
    ax.invert_yaxis()
    ax.set_title(
        f" pc={args.style_pcs} | "
        f"{target_class_id}\n"
    )
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "KPCA_vs_Generic.png", dpi=150)
    plt.close(fig)

    print(f"Saved results to {out_dir}")
    print(f"Baseline used: {baseline_desc}")
    print(f"Target task family: {target_task_family}")
    print(f"Target class: {target_class_id}")


if __name__ == "__main__":
    main()