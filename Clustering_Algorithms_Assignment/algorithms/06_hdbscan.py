"""
HDBSCAN: HIERARCHICAL DENSITY-BASED CLUSTERING
Finds clusters across varying density levels.

Install: pip install numpy matplotlib scikit-learn
Run:     python 06_hdbscan.py
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.datasets import make_moons

def main():
    X, _ = make_moons(n_samples=400, noise=0.07, random_state=42)

    # HDBSCAN builds a density hierarchy and selects stable clusters.
    model = HDBSCAN(min_cluster_size=15, min_samples=5, copy=True)
    labels = model.fit_predict(X)

    print("HDBSCAN")
    print("Number of clusters:", len(set(labels) - {-1}))
    print("Noise points:", int(np.sum(labels == -1)))
    print("Cluster membership probabilities (first 10):",
          np.round(model.probabilities_[:10], 2))

    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=30)
    plt.title("HDBSCAN (noise points have label -1)")
    plt.xlabel("Feature 1"); plt.ylabel("Feature 2")
    plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main()
