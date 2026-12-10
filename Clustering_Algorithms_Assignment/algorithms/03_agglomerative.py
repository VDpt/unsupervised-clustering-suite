"""
AGGLOMERATIVE HIERARCHICAL CLUSTERING
Hierarchical clustering: bottom-up approach.

Install: pip install numpy matplotlib scikit-learn scipy
Run:     python 03_agglomerative.py
"""
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs
from scipy.cluster.hierarchy import linkage, dendrogram

def main():
    X, _ = make_blobs(n_samples=80, centers=3, cluster_std=1.0, random_state=12)

    # Start with each point as its own cluster; repeatedly merge the closest
    # clusters. Ward linkage minimizes the increase in within-cluster variance.
    model = AgglomerativeClustering(n_clusters=3, linkage="ward")
    labels = model.fit_predict(X)

    print("Agglomerative Hierarchical Clustering")
    print("Requested final clusters: 3")
    print("Cluster labels:", labels)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=35)
    axes[0].set_title("Agglomerative Clusters")
    axes[0].set_xlabel("Feature 1"); axes[0].set_ylabel("Feature 2")

    # A dendrogram visualizes the sequence and distances of merges.
    tree = linkage(X, method="ward")
    dendrogram(tree, ax=axes[1], truncate_mode="lastp", p=25)
    axes[1].set_title("Dendrogram (merge hierarchy)")
    axes[1].set_xlabel("Merged groups / observations")
    axes[1].set_ylabel("Merge distance")
    plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main()
