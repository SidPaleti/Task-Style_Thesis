#!/usr/bin/env python3
"""
Recreate every user1 digit/letter with recron.py (KPCA style PCs) and overlay the
result on the user's original recorded trajectories.

Output: reconstruction_user1_all/{digit,letter}/<class>.png  (+ data/<family>/<class>/ from recron)
"""
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

USER = "user1"
STYLE_PCS = ["PC5", "PC6"]
OUT = Path("reconstruction_user1_all")
FAMILIES = {
    "digit": (Path("models/DigitByUser/user1digit"), Path("../output/DigitByUser/user1digit")),
    "letter": (Path("models/LetterbyUser/User1letters"), Path("../output/LetterbyUser/User1letters")),
}


def load_real(traj_dir: Path):
    out = []
    for f in sorted(traj_dir.glob("*-trajectory.csv")):
        d = np.genfromtxt(f, delimiter=",", skip_header=1)
        d = d[np.isfinite(d).all(axis=1)]
        if d.ndim == 2 and d.shape[0] > 1:
            out.append(d[:, 1:3])
    return out


def main():
    for family, (model_root, traj_root) in FAMILIES.items():
        (OUT / family).mkdir(parents=True, exist_ok=True)
        for model_path in sorted(model_root.glob("*/promp_em.npz")):
            cls = model_path.parent.name
            data_dir = OUT / "data" / family / cls
            subprocess.run(
                [sys.executable, "recron.py",
                 "--kpca_csv", "kpca_anova_input.csv", "--weights_root", "Weights",
                 "--task_model", str(model_path), "--user", USER,
                 "--style_source_task", family, "--style_pcs", *STYLE_PCS,
                 "--out_dir", str(data_dir)],
                check=True, stdout=subprocess.DEVNULL,
            )
            r = np.load(data_dir / "personalization_result.npz", allow_pickle=True)
            real = load_real(traj_root / cls)

            fig, ax = plt.subplots(figsize=(6, 6))
            for i, y in enumerate(real):
                ax.plot(y[:, 0], y[:, 1], color="0.65", lw=1,
                        label=f"Original ({USER}, n={len(real)})" if i == 0 else None)
            ax.plot(*r["y_generic"].T, color="tab:blue", lw=2, label="Generic")
            ax.plot(*r["y_personalized"].T, color="tab:orange", lw=2.5,
                    label=f"KPCA ({'+'.join(STYLE_PCS)})")
            ax.set_aspect("equal", "box")
            ax.invert_yaxis()
            ax.set_title(f"{USER} | {cls}")
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()
            fig.savefig(OUT / family / f"{cls}.png", dpi=130)
            plt.close(fig)
            print(f"{family}/{cls}: {len(real)} originals")


if __name__ == "__main__":
    main()
