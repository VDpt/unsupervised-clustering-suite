"""
SPECTRAL CLUSTERING
Graph-based clustering using relationships between nearby observations.

Install: pip install numpy matplotlib scikit-learn
Run:     python 08_spectral.py
"""
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralClustering
from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_score

def main():
    X, _ = make_moons(n_samples=350, noise=0.06, random_state=42)

    # Build a nearest-neighbor similarity graph, then cluster its spectral
    # representation. This can separate non-convex shapes such as two moons.
    model = SpectralClustering(n_clusters=2, affinity="rbf", gamma=15,
                               assign_labels="kmeans", random_state=42)
    labels = model.fit_predict(X)

    print("Spectral Clustering")
    print("Number of clusters:", len(set(labels)))
    print("Silhouette score:", round(silhouette_score(X, labels), 3))

    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=30)
    plt.title("Spectral Clustering")
    plt.xlabel("Feature 1"); plt.ylabel("Feature 2")
    plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main()
