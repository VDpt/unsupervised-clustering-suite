"""
K-MEDOIDS CLUSTERING (PAM: Partitioning Around Medoids)
Centroid-based / representative-point clustering.

Install: pip install numpy matplotlib scikit-learn
Run:     python 02_kmedoids.py

This educational implementation uses Euclidean distance and the PAM
swap procedure. A medoid is an actual data point, unlike a K-Means centroid.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.metrics import pairwise_distances

def kmedoids_pam(X, k, max_iter=100, random_state=42):
    """Return cluster labels and medoid indices using a simple PAM search."""
    rng = np.random.default_rng(random_state)
    D = pairwise_distances(X, metric="euclidean")
    medoids = rng.choice(len(X), size=k, replace=False)

    for _ in range(max_iter):
        # Assign every observation to its nearest current medoid.
        labels = np.argmin(D[:, medoids], axis=1)
        current_cost = np.sum(D[np.arange(len(X)), medoids[labels]])
        best_cost, best_medoids = current_cost, medoids.copy()

        # Test replacing each medoid with each non-medoid observation.
        non_medoids = np.setdiff1d(np.arange(len(X)), medoids)
        for position in range(k):
            for candidate in non_medoids:
                trial = medoids.copy()
                trial[position] = candidate
                trial_labels = np.argmin(D[:, trial], axis=1)
                trial_cost = np.sum(D[np.arange(len(X)), trial[trial_labels]])
                if trial_cost < best_cost - 1e-9:
                    best_cost, best_medoids = trial_cost, trial.copy()

        if np.array_equal(best_medoids, medoids):
            break
        medoids = best_medoids

    labels = np.argmin(D[:, medoids], axis=1)
    return labels, medoids

def main():
    X, _ = make_blobs(n_samples=180, centers=3, cluster_std=1.0, random_state=7)
    labels, medoid_indices = kmedoids_pam(X, k=3)
    print("K-Medoids (PAM)")
    print("Medoid coordinates:\n", X[medoid_indices])
    print("Silhouette score:", round(silhouette_score(X, labels), 3))

    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=30)
    plt.scatter(X[medoid_indices, 0], X[medoid_indices, 1],
                c="red", marker="D", s=150, label="Medoids")
    plt.title("K-Medoids Clustering (PAM)")
    plt.xlabel("Feature 1"); plt.ylabel("Feature 2")
    plt.legend(); plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main()
