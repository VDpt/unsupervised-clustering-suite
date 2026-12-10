"""
K-MEANS CLUSTERING
Centroid-based clustering.

Install: pip install numpy matplotlib scikit-learn
Run:     python 01_kmeans.py
"""
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

def main():
    # Create sample data with three compact groups.
    X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.75, random_state=42)

    # K-Means repeatedly assigns points and updates each cluster's mean.
    model = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
    labels = model.fit_predict(X)

    print("K-Means")
    print("Number of clusters:", len(set(labels)))
    print("Cluster centers:\n", model.cluster_centers_)
    print("Inertia (within-cluster squared distance):", round(model.inertia_, 3))
    print("Silhouette score:", round(silhouette_score(X, labels), 3))

    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=30)
    plt.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
                c="red", marker="X", s=180, label="Centroids")
    plt.title("K-Means Clustering")
    plt.xlabel("Feature 1"); plt.ylabel("Feature 2")
    plt.legend(); plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main()
