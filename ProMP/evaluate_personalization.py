#!/usr/bin/env python3
"""
Leakage-free evaluation of KPCA style personalization.

For every fold (target user u, target class c) the script:

  1. Removes ALL of user u's demonstrations of class c from everything that is
     fitted: KPCA, ridge decoder, ANOVA-based style-PC selection, style estimate.
  2. Builds the GENERIC trajectory for class c from the OTHER users' ProMPs
     (decoded to pixels and averaged). The thesis scripts passed the target
     user's own per-class ProMP as the "generic" model, which already contains
     the user's own mean for that class.
  3. Estimates user u's style from demos that are NOT class c:
        --style_source same_family  : u's other classes of the same family
        --style_source other_family : u's demos of the other family
  4. Personalized = generic + decoded style offset (recron "shift" mode).
  5. Scores generic, personalized and a placebo (other users' style offsets)
     against u's held-out class-c demos with Junru's metrics (L2 = sqrt of sum
     of squares, IoU at 5 px) plus per-point RMSE.

Output: one row per (user, class) in ProMP/eval_out/personalization_<mode>.csv.
Run from anywhere; all paths are resolved relative to this file.
"""
from __future__ import annotations

import argparse
import ntpath
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.decomposition import KernelPCA
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEIGHTS_ROOT = HERE / "Weights"
MODELS_ROOT = HERE / "models"
TRAJ_ROOT = ROOT / "output"


# ----------------------------------------------------------------------------
# ProMP helpers (same conventions as train_promp_em.py / recron.py)
# ----------------------------------------------------------------------------

def normalize_time(time: np.ndarray) -> np.ndarray:
    t0, t1 = float(time[0]), float(time[-1])
    if t1 <= t0:
        return np.linspace(0.0, 1.0, num=time.shape[0])
    return (time - t0) / (t1 - t0)


def rbf_basis(t: np.ndarray, n_basis: int, width: float) -> np.ndarray:
    centers = np.linspace(0.0, 1.0, num=n_basis)
    b = np.exp(-0.5 * ((t[:, None] - centers[None, :]) / width) ** 2)
    return b / b.sum(axis=1, keepdims=True)


def load_model(path: Path) -> dict:
    d = np.load(path)
    return {k: d[k] for k in ("mu_w", "y_mean", "y_std")} | {
        "n_basis": int(d["n_basis"][0]), "width": float(d["width"][0]), "dims": int(d["dims"][0])}


def decode_weights(model: dict, w: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Weights (block order [x..., y...], normalized frame) -> pixel trajectory (T, 2)."""
    phi = rbf_basis(t, model["n_basis"], model["width"])
    wm = w.reshape(model["dims"], model["n_basis"])
    return (phi @ wm.T) * model["y_std"] + model["y_mean"]


def decode_offset(n_basis: int, width: float, offset: np.ndarray, y_std: np.ndarray, t: np.ndarray) -> np.ndarray:
    """A weight-space offset -> pixel-space displacement (no y_mean: it is a difference)."""
    phi = rbf_basis(t, n_basis, width)
    return (phi @ offset.reshape(2, n_basis).T) * y_std


# ----------------------------------------------------------------------------
# Metrics (definitions copied from Junru's evaluate_all_users_alphabet_libraries.py)
# ----------------------------------------------------------------------------

def l2_norm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.sum((a - b) ** 2)))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def iou(a: np.ndarray, b: np.ndarray, thr: float = 5.0) -> float:
    d = cdist(a, b)
    return float(((d.min(axis=1) <= thr).sum() + (d.min(axis=0) <= thr).sum()) / 2.0 / len(a))


# ----------------------------------------------------------------------------
# Data loading (no absolute paths: everything is rebuilt from folder structure)
# ----------------------------------------------------------------------------

def parse_group(rel: Path):
    """ProMP/Weights/<DigitByUser|LetterbyUser>/<user1digit|User1letters>/<Task X>"""
    user_folder, cls = rel.parts[-2].lower(), rel.parts[-1]
    if "digit" in user_folder:
        fam, user = "digit", user_folder.replace("digit", "")
    else:
        fam, user = "letter", user_folder.replace("letters", "").replace("letter", "")
    return user, fam, cls.split()[-1].upper()


def load_dataset():
    X, meta, models = [], [], {}
    for f in sorted(WEIGHTS_ROOT.rglob("weights.npz")):
        rel = f.parent.relative_to(WEIGHTS_ROOT)
        user, fam, label = parse_group(rel)
        d = np.load(f, allow_pickle=True)
        models[(user, fam, label)] = load_model(MODELS_ROOT / rel / "promp_em.npz")
        for w, p in zip(d["weights"], d["paths"]):
            X.append(w)
            meta.append((user, fam, label, TRAJ_ROOT / rel / ntpath.basename(str(p))))
    meta_df = pd.DataFrame(meta, columns=["user", "family", "label", "csv"])
    return np.vstack(X), meta_df, models


_traj_cache: dict = {}


def read_traj(path: Path):
    if path not in _traj_cache:
        d = np.genfromtxt(path, delimiter=",", skip_header=1)
        d = d[np.isfinite(d).all(axis=1)]
        _traj_cache[path] = (d[:, 0], d[:, 1:3])
    return _traj_cache[path]


# ----------------------------------------------------------------------------
# In-fold KPCA + style-PC selection
# ----------------------------------------------------------------------------

def fit_kpca(X: np.ndarray, n_comp: int):
    sq = pairwise_distances(X, squared=True)
    gamma = 1.0 / np.median(sq[np.triu_indices_from(sq, k=1)])  # median heuristic, as kernalAnalysis.py
    kpca = KernelPCA(n_components=n_comp, kernel="rbf", gamma=gamma, eigen_solver="arpack", random_state=0)
    return kpca, kpca.fit_transform(X), gamma


def select_style_pcs(Z: np.ndarray, users: np.ndarray, fams: np.ndarray, alpha_user: float, alpha_task: float):
    """User x family ANOVA (as two_factor_anova_pca.py) -> PCs that are user-dominated."""
    keep = []
    for j in range(Z.shape[1]):
        df = pd.DataFrame({"y": Z[:, j], "u": users, "f": fams})
        t = anova_lm(ols("y ~ C(u) * C(f)", data=df).fit(), typ=3)
        if t.loc["C(u)", "PR(>F)"] < alpha_user and t.loc["C(f)", "PR(>F)"] >= alpha_task:
            keep.append(j)
    return keep


# ----------------------------------------------------------------------------
# Recreation output (CSV + overlay PNG on the user's real, held-out demos)
# ----------------------------------------------------------------------------

def save_recreation(rec_dir, user, fam, label, g_models, nb, wd, y_std_g, off_own, off_other, real_paths, note):
    t = np.linspace(0.0, 1.0, 100)
    gen = np.mean([decode_weights(m, m["mu_w"], t) for m in g_models], axis=0)
    pers = gen + decode_offset(nb, wd, off_own, y_std_g, t)
    oth = gen + np.mean([decode_offset(nb, wd, o, y_std_g, t) for o in off_other], axis=0)
    out = rec_dir / user / fam
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(np.hstack([gen, pers, oth]),
                 columns=["generic_x", "generic_y", "personalized_x", "personalized_y", "other_x", "other_y"]
                 ).to_csv(out / f"{label}.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 6))
    for i, p in enumerate(real_paths):
        _, y = read_traj(p)
        ax.plot(y[:, 0], y[:, 1], color="0.7", lw=1,
                label=f"Real demos, held out (n={len(real_paths)})" if i == 0 else None)
    ax.plot(*gen.T, color="tab:blue", lw=2, label="Generic (other users)")
    ax.plot(*pers.T, color="tab:orange", lw=2.5, label="Personalized (KPCA style)")
    ax.set_aspect("equal", "box")
    ax.invert_yaxis()
    ax.set_title(f"{user} | {fam} {label}\n{note}", fontsize=9)
    ax.legend(loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"{label}.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
# One fold
# ----------------------------------------------------------------------------

def run_fold(user, fam, label, X, meta, models, args):
    is_target = ((meta.user == user) & (meta.family == fam) & (meta.label == label)).to_numpy()
    n_target = int(is_target.sum())
    if n_target < args.min_demos:
        return None

    # generic = mean of OTHER users' ProMPs for this class
    others = [v for v in sorted(meta.user.unique()) if v != user
              and (v, fam, label) in models
              and ((meta.user == v) & (meta.family == fam) & (meta.label == label)).sum() >= args.min_model_demos]
    if len(others) < args.min_generic_users:
        return None

    tr = ~is_target
    X_tr, m_tr = X[tr], meta[tr].reset_index(drop=True)
    kpca, Z_tr, gamma = fit_kpca(X_tr, args.n_comp)
    ridge = Ridge(alpha=args.ridge_alpha).fit(Z_tr, X_tr)

    if args.style_pcs == ["auto"]:
        idx = select_style_pcs(Z_tr, m_tr.user.to_numpy(), m_tr.family.to_numpy(),
                               args.alpha_user / args.n_comp, args.alpha_task)
    else:
        idx = [int(p.replace("PC", "")) - 1 for p in args.style_pcs]

    def offset_for(v):
        if args.style_source == "same_family":
            src = (m_tr.user == v) & (m_tr.family == fam)          # target class already removed
        else:
            src = (m_tr.user == v) & (m_tr.family != fam)
        src = src.to_numpy()
        if src.sum() < args.min_style_demos or not idx:
            return None, int(src.sum())
        z = Z_tr[src][:, idx].mean(axis=0) - Z_tr[:, idx].mean(axis=0)
        return ridge.coef_[:, idx] @ z, int(src.sum())

    off_own, n_src = offset_for(user)
    off_other = [o for o in (offset_for(v)[0] for v in sorted(meta.user.unique()) if v != user) if o is not None]
    if off_own is None:
        off_own = np.zeros(X.shape[1])                              # no style PCs -> personalized == generic
    if not off_other:
        off_other = [np.zeros(X.shape[1])]

    g_models = [models[(v, fam, label)] for v in others]
    y_std_g = np.mean([m["y_std"] for m in g_models], axis=0)
    nb, wd = g_models[0]["n_basis"], g_models[0]["width"]

    # held-out decoder quality (weights of the target demos, never seen by KPCA/ridge)
    W_t = X[is_target]
    dec_mse = float(np.mean((ridge.predict(kpca.transform(W_t)) - W_t) ** 2))
    base_mse = float(np.mean((W_t - X_tr.mean(axis=0)) ** 2))

    acc = {k: [] for k in ("Generic", "Personalized", "Other")}
    for p in meta.csv[is_target]:
        time, y = read_traj(p)
        t = normalize_time(time) if args.align == "time" else np.linspace(0, 1, len(y))
        gen = np.mean([decode_weights(m, m["mu_w"], t) for m in g_models], axis=0)
        pers = gen + decode_offset(nb, wd, off_own, y_std_g, t)
        oth = [gen + decode_offset(nb, wd, o, y_std_g, t) for o in off_other]
        for name, preds in (("Generic", [gen]), ("Personalized", [pers]), ("Other", oth)):
            acc[name].append([np.mean([f(y, q) for q in preds]) for f in (l2_norm, rmse, iou)])

    if args.save_recreations:
        l2g, l2p = np.mean(acc["Generic"], axis=0)[0], np.mean(acc["Personalized"], axis=0)[0]
        save_recreation(args.rec_dir, user, fam, label, g_models, nb, wd, y_std_g, off_own, off_other,
                        list(meta.csv[is_target]),
                        f"held-out class | L2 generic {l2g:.1f} -> personalized {l2p:.1f} "
                        f"({100 * (l2p / l2g - 1):+.1f}%) | style PCs {'+'.join(f'PC{j + 1}' for j in idx) or '-'}")

    row = {"User": user, "Family": fam, "Task": label, "N_Demos": n_target, "N_GenericUsers": len(others),
           "N_StyleDemos": n_src, "StylePCs": "+".join(f"PC{j + 1}" for j in idx), "Gamma": gamma,
           "OffsetNorm": float(np.linalg.norm(off_own)), "DecoderMSE": dec_mse, "MeanBaselineMSE": base_mse}
    for name, arr in acc.items():
        a = np.mean(arr, axis=0)
        row.update({f"L2_{name}": a[0], f"RMSE_{name}": a[1], f"IoU_{name}": a[2]})
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style_source", choices=["same_family", "other_family"], default="same_family")
    ap.add_argument("--style_pcs", nargs="+", default=["auto"],
                    help="'auto' re-runs the user x family ANOVA inside every fold; or e.g. PC5 PC6")
    ap.add_argument("--alpha_user", type=float, default=0.05, help="Bonferroni-divided by n_comp")
    ap.add_argument("--alpha_task", type=float, default=0.05)
    ap.add_argument("--n_comp", type=int, default=15)
    ap.add_argument("--ridge_alpha", type=float, default=1.0)
    ap.add_argument("--align", choices=["time", "index"], default="time",
                    help="time: decode at the demo's own normalized timestamps (how weights were fit); "
                         "index: uniform phase over point index (Junru's convention)")
    ap.add_argument("--min_demos", type=int, default=3, help="min held-out demos for a (user, class) row")
    ap.add_argument("--min_model_demos", type=int, default=3, help="min demos for another user's class model to count")
    ap.add_argument("--min_generic_users", type=int, default=2)
    ap.add_argument("--min_style_demos", type=int, default=5)
    ap.add_argument("--users", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--save_recreations", action="store_true",
                    help="write a CSV + overlay PNG of generic vs personalized vs the real held-out demos per fold")
    ap.add_argument("--rec_dir", type=Path, default=None,
                    help="default: ProMP/eval_out/recreations_<style_source>")
    args = ap.parse_args()
    if args.rec_dir is None:
        args.rec_dir = HERE / "eval_out" / f"recreations_{args.style_source}"

    X, meta, models = load_dataset()
    print(f"{len(X)} demos | users {sorted(meta.user.unique())} | style_source={args.style_source} "
          f"| style_pcs={args.style_pcs} | align={args.align}")

    folds = meta.groupby(["user", "family", "label"]).size().reset_index()[["user", "family", "label"]]
    if args.users:
        folds = folds[folds.user.isin(args.users)]
    rows = []
    for i, (u, f, c) in enumerate(folds.itertuples(index=False)):
        r = run_fold(u, f, c, X, meta, models, args)
        if r is not None:
            rows.append(r)
            print(f"[{i + 1}/{len(folds)}] {u} {f} {c}: n={r['N_Demos']} pcs={r['StylePCs'] or '-'} "
                  f"L2 gen={r['L2_Generic']:.1f} pers={r['L2_Personalized']:.1f} other={r['L2_Other']:.1f}", flush=True)
    out = args.out or (HERE / "eval_out" / f"personalization_{args.style_source}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
