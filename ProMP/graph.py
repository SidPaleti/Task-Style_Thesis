import numpy as np
import glob
from sklearn.decomposition import KernelPCA
import matplotlib.pyplot as plt

# Scatter Plot

Z = np.load("ProMP/kpca_latent.npy")

plt.scatter(Z[:, 0], Z[:, 9], s= 4)
plt.xlabel("Kernel PC1")
plt.ylabel("Kernel PC10")
plt.title("Kernel PCA Projection of ProMP Weights")
plt.grid(True, alpha=0.3)
plt.show()