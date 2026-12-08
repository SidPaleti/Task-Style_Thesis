#!/usr/bin/env python3
"""
Shuffle null check for the personalization result.

For every (user, class) fold the pipeline is identical to evaluate_personalization.py
(held-out class, other-user generic, in-fold KPCA and style-PC selection). The only
change is the style offset: instead of the target user's real style rows, we draw the
same NUMBER of rows at random from the same pool (same family for style_source=
same_family, the other family for other_family) and use their mean style score. This
is exactly "shuffle the user labels, keep the group sizes". Repeated --n_perm times.

If personalization finds user-specific style, the observed % change should sit in the
tail of this null distribution. If it sits in the middle, a random offset does as well.

Also checks the scoring path: with the real offset it must reproduce L2_Generic and
L2_Personalized in personalization_<mode>.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_personalization as ev  # noqa: E402


def fold_null(user, fam, label, X, meta, models, a, rng):
    is_target = ((meta.user == user) & (meta.family == fam) & (meta.label == label)).to_numpy()
    if is_target.sum() < a.min_demos:
        return None
    others = [v for v in sorted(meta.user.unique()) if v != user and (v, fam, label) in models
              and ((meta.user == v) & (meta.family == fam) & (meta.label == label)).sum() >= a.min_model_demos]
    if len(others) < a.min_generic_users:
        return None

    tr = ~is_target
    X_tr, m_tr = X[tr], meta[tr].reset_index(drop=True)
    _, Z_tr, _ = ev.fit_kpca(X_tr, a.n_comp)
    coef = Ridge(alpha=a.ridge_alpha).fit(Z_tr, X_tr).coef_
    idx = ev.select_style_pcs(Z_tr, m_tr.user.to_numpy(), m_tr.family.to_numpy(), a.alpha_user / a.n_comp, a.alpha_task)

    src_mask = ((m_tr.user == user) & ((m_tr.family == fam) if a.style_source == "same_family" else (m_tr.family != fam))).to_numpy()
    pool = np.where((m_tr.family == fam).to_numpy() if a.style_source == "same_family" else (m_tr.family != fam).to_numpy())[0]
    n_src = int(src_mask.sum())
    if n_src < a.min_style_demos or not idx:
        off_obs = np.zeros(X.shape[1])
        off_null = np.zeros((a.n_perm, X.shape[1]))
    else:
        A = Z_tr[:, idx] - Z_tr[:, idx].mean(axis=0)
        off_obs = coef[:, idx] @ A[src_mask].mean(axis=0)
        sel = np.argsort(rng.random((a.n_perm, len(pool))), axis=1)[:, :n_src]
        zbar = A[pool][sel].mean(axis=1)                      # (B, k)
        off_null = zbar @ coef[:, idx].T                      # (B, 40)

    g_models = [models[(v, fam, label)] for v in others]
    y_std_g = np.mean([m["y_std"] for m in g_models], axis=0)
    nb, wd = g_models[0]["n_basis"], g_models[0]["width"]
    l2_gen, l2_obs, l2_null = [], [], []
    for p in meta.csv[is_target]:
        time, y = ev.read_traj(p)
        t = ev.normalize_time(time)
        gen = np.mean([ev.decode_weights(m, m["mu_w"], t) for m in g_models], axis=0)
        phi = ev.rbf_basis(t, nb, wd)

        def delta(o):  # o: (..., 2*nb) -> (..., T, 2)
            w = o.reshape(*o.shape[:-1], 2, nb)
            return np.einsum("tn,...dn->...td", phi, w) * y_std_g

        l2_gen.append(np.sqrt(np.sum((y - gen) ** 2)))
        l2_obs.append(np.sqrt(np.sum((y - (gen + delta(off_obs))) ** 2)))
        l2_null.append(np.sqrt(np.sum((y[None] - (gen[None] + delta(off_null))) ** 2, axis=(1, 2))))
    g, o, nl = np.mean(l2_gen), np.mean(l2_obs), np.mean(l2_null, axis=0)
    return {"User": user, "Family": fam, "Task": label, "L2_Generic": g, "L2_Personalized": o,
            "lr_obs": np.log(o / g), "lr_null": np.log(nl / g)}


def stat(rows, fam):
    sub = [r for r in rows if fam == "all" or r["Family"] == fam]
    users = sorted({r["User"] for r in sub})
    obs = np.mean([np.mean([r["lr_obs"] for r in sub if r["User"] == u]) for u in users])
    null = np.mean([np.mean([r["lr_null"] for r in sub if r["User"] == u], axis=0) for u in users], axis=0)
    return obs, null, len(sub)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style_source", choices=["same_family", "other_family"], default="same_family")
    ap.add_argument("--n_perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_comp", type=int, default=15)
    ap.add_argument("--ridge_alpha", type=float, default=1.0)
    ap.add_argument("--alpha_user", type=float, default=0.05)
    ap.add_argument("--alpha_task", type=float, default=0.05)
    ap.add_argument("--min_demos", type=int, default=3)
    ap.add_argument("--min_model_demos", type=int, default=3)
    ap.add_argument("--min_generic_users", type=int, default=2)
    ap.add_argument("--min_style_demos", type=int, default=5)
    a = ap.parse_args()

    X, meta, models = ev.load_dataset()
    rng = np.random.default_rng(a.seed)
    folds = meta.groupby(["user", "family", "label"]).size().reset_index()[["user", "family", "label"]]
    rows = []
    for i, (u, f, c) in enumerate(folds.itertuples(index=False)):
        r = fold_null(u, f, c, X, meta, models, a, rng)
        if r:
            rows.append(r)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(folds)} folds", flush=True)

    # --- consistency check against the main evaluation ---
    ref = pd.read_csv(HERE / "eval_out" / f"personalization_{a.style_source}.csv", dtype={"User": str, "Task": str})
    mine = pd.DataFrame(rows)[["User", "Family", "Task", "L2_Generic", "L2_Personalized"]].merge(
        ref[["User", "Family", "Task", "L2_Generic", "L2_Personalized"]], on=["User", "Family", "Task"], suffixes=("", "_csv"))
    dg = (mine.L2_Generic - mine.L2_Generic_csv).abs().max()
    dp = (mine.L2_Personalized - mine.L2_Personalized_csv).abs().max()
    lines = [f"Null check | style_source={a.style_source} | permutations={a.n_perm} | rows={len(rows)}",
             f"Consistency with personalization_{a.style_source}.csv ({len(mine)} matched rows): "
             f"max |dL2 generic| = {dg:.2e}, max |dL2 personalized| = {dp:.2e}  "
             f"({'OK' if max(dg, dp) < 1e-6 else 'MISMATCH - do not trust'})", ""]

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, fam in zip(axs, ["all", "digit", "letter"]):
        obs, null, n = stat(rows, fam)
        pc = lambda x: 100 * (np.exp(x) - 1)
        p_one = (1 + np.sum(null <= obs)) / (a.n_perm + 1)
        p_two = (1 + np.sum(np.abs(null - null.mean()) >= abs(obs - null.mean()))) / (a.n_perm + 1)
        z = (obs - null.mean()) / null.std(ddof=1)
        lines.append(f"[{fam}] rows={n}: observed {pc(obs):+.3f}% | null mean {pc(null.mean()):+.3f}% "
                     f"(sd {100 * null.std(ddof=1):.3f}, 95% {pc(np.percentile(null, 2.5)):+.3f}% to "
                     f"{pc(np.percentile(null, 97.5)):+.3f}%) | observed is {z:+.2f} null-SD from null mean | "
                     f"permutation p one-sided (better than null) = {p_one:.4f}, two-sided = {p_two:.4f}")
        ax.hist(pc(null), bins=40, color="0.75")
        ax.axvline(pc(obs), color="tab:orange", lw=2.5, label=f"observed {pc(obs):+.2f}%")
        ax.set_title(f"{fam} (p one-sided {p_one:.3f})")
        ax.set_xlabel("mean user-level change in L2 (%)")
        ax.legend(fontsize=8)
    fig.suptitle(f"Shuffle null: random style offsets, style_source={a.style_source}", fontsize=10)
    fig.tight_layout()
    out = HERE / "eval_out"
    fig.savefig(out / f"null_check_{a.style_source}.png", dpi=130)
    (out / f"null_check_{a.style_source}.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
