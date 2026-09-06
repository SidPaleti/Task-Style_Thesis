import numpy as np
import glob
from sklearn.decomposition import KernelPCA
import matplotlib.pyplot as plt

# Scatter Plot

Z = np.load("ProMP/kpca_latent.npy")

plt.scatter(Z[:, 6], Z[:, 3], s= 4)
plt.xlabel("Kernel PC7")
plt.ylabel("Kernel PC4")
plt.title("Kernel PCA Projection of ProMP Weights")
plt.grid(True, alpha=0.3)
plt.show()