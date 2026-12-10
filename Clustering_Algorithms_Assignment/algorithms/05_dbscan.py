"""
DBSCAN: DENSITY-BASED SPATIAL CLUSTERING
Can discover irregularly shaped clusters and identify noise points.

Install: pip install numpy matplotlib scikit-learn
Run:     python 05_dbscan.py
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_score

def main():
    X, _ = make_moons(n_samples=350, noise=0.06, random_state=42)

    # eps is the neighborhood radius; min_samples is the density threshold.
    labels = DBSCAN(eps=0.18, min_samples=5).fit_predict(X)
    cluster_ids = set(labels) - {-1}
    noise_count = int(np.sum(labels == -1))

    print("DBSCAN")
    print("Number of clusters:", len(cluster_ids))
    print("Noise points:", noise_count)
    if len(cluster_ids) >= 2 and len(cluster_ids) < len(X):
        print("Silhouette score (excluding noise):",
              round(silhouette_score(X[labels != -1], labels[labels != -1]), 3))

    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=30)
    plt.title("DBSCAN (noise points have label -1)")
    plt.xlabel("Feature 1"); plt.ylabel("Feature 2")
    plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main()
