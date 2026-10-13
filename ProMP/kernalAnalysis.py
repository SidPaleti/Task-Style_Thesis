import numpy as np
from pathlib import Path
import pandas as pd
from sklearn.decomposition import KernelPCA
from sklearn.metrics import pairwise_distances

WEIGHTS_ROOT = Path("ProMP/Weights")

files = sorted(WEIGHTS_ROOT.rglob("weights.npz"))

if not files:
    raise RuntimeError(f"No weights.npz files found under {WEIGHTS_ROOT.resolve()}")

weights_list = []
meta_rows = []

def parse_user_and_task(folder_name: str):
    s = folder_name.lower()
    if "digit" in s:
        task_id = "digit"
        user_id = s.replace("digit", "")
    elif "letters" in s:
        task_id = "letter"
        user_id = s.replace("letters", "")
    elif "letter" in s:
        task_id = "letter"
        user_id = s.replace("letter", "")
    else:
        raise ValueError(f"Could not parse user/task from folder name: {folder_name}")
    return user_id, task_id

for f in files:
    data = np.load(f, allow_pickle=True)
    weights = data["weights"]
    paths = data["paths"]
    
    rel_parent = f.parent.relative_to(WEIGHTS_ROOT)
    parts = rel_parent.parts
    
    if len(parts) < 2:
        raise ValueError(f"Expected at least user/class structure in {f}")
    
    user_task_folder = parts[-2]
    class_id = parts[-1]
    user_id, task_id = parse_user_and_task(user_task_folder)
    
    if len(paths) != weights.shape[0]:
        raise ValueError(
            f"Mismatch inside {f}: {len(paths)} paths vs {weights.shape[0]} weight rows"
        )
    
    weights_list.append(weights)
    
    for p in paths:
        meta_rows.append({
            "user_id": user_id,
            "task_id": task_id,
            "class_id": class_id,
            "path": str(p),
            "weights_file": str(f)
        })

X = np.vstack(weights_list)
meta_df = pd.DataFrame(meta_rows)

print("Dataset shape:", X.shape)
print("Metadata shape:", meta_df.shape)

if len(meta_df) != X.shape[0]:
    raise ValueError(f"Metadata rows {len(meta_df)} do not match X rows {X.shape[0]}")

# RBF width via the median heuristic: gamma = 1 / median(squared pairwise distance).
# A fixed gamma=0.1 is far too large for these 40-D weight vectors (median squared
# distance ~150), which drives the kernel matrix toward the identity and makes the
# components noise-like and impossible to invert.
sq_dists = pairwise_distances(X, squared=True)
gamma = 1.0 / np.median(sq_dists[np.triu_indices_from(sq_dists, k=1)])
print(f"RBF gamma (median heuristic): {gamma:.5f}")

# CRITICAL: Enable fit_inverse_transform for pre-image reconstruction
kpca = KernelPCA(
    n_components=15,
    kernel="rbf",
    gamma=gamma,
    fit_inverse_transform=True,  # CRITICAL: This enables inverse_transform()
    n_jobs=-1  # Use all CPU cores for speed
)

Z = kpca.fit_transform(X)

print("Latent representation shape:", Z.shape)

pc_cols = [f"PC{i+1}" for i in range(Z.shape[1])]
z_df = pd.DataFrame(Z, columns=pc_cols)

out_df = pd.concat([meta_df.reset_index(drop=True), z_df], axis=1)

out_df.to_csv("ProMP/kpca_anova_input.csv", index=False)
np.save("ProMP/kpca_latent.npy", Z)

# Save the KPCA model using joblib (better for sklearn objects)
import joblib
joblib.dump(kpca, "ProMP/kpca_model.pkl")

print("Saved ProMP/kpca_anova_input.csv")
print("Saved ProMP/kpca_latent.npy")
print("Saved ProMP/kpca_model.pkl")
print(out_df.head())

# Test the inverse transform
print("\nTesting inverse transform...")
X_reconstructed = kpca.inverse_transform(Z[:5])
reconstruction_error = np.mean((X[:5] - X_reconstructed) ** 2)
print(f"Mean reconstruction error on first 5 samples: {reconstruction_error:.6f}")