"""
DIVISIVE HIERARCHICAL CLUSTERING (DIANA-style)
Hierarchical clustering: top-down approach.

Install: pip install numpy matplotlib scikit-learn
Run:     python 04_divisive_diana.py

This is a clear DIANA-style implementation: begin with one cluster, select
the cluster with the largest diameter, form a splinter group, and move points
that are more attracted to the splinter group. Repeat until k groups remain.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import pairwise_distances

def cluster_diameter(X, indices, D):
    if len(indices) < 2:
        return 0.0
    return float(np.max(D[np.ix_(indices, indices)]))

def diana(X, k=3):
    D = pairwise_distances(X)
    clusters = [list(range(len(X)))]

    while len(clusters) < k:
        # Split the non-singleton cluster with the greatest diameter.
        candidates = [(cluster_diameter(X, c, D), i)
                      for i, c in enumerate(clusters) if len(c) > 1]
        if not candidates:
            break
        _, chosen_index = max(candidates)
        original = clusters.pop(chosen_index)

        # Start the splinter group with the point having the greatest
        # average distance from all other points in this cluster.
        avg_dist = D[np.ix_(original, original)].mean(axis=1)
        splinter = [original[int(np.argmax(avg_dist))]]
        remaining = [p for p in original if p not in splinter]

        # Move a point when its average distance to the splinter group is
        # smaller than its average distance to the remaining group.
        changed = True
        while changed and remaining:
            changed = False
            moves = []
            for point in remaining:
                avg_to_splinter = D[point, splinter].mean()
                avg_to_remaining = (
                    D[point, [q for q in remaining if q != point]].mean()
                    if len(remaining) > 1 else float("inf")
                )
                if avg_to_splinter < avg_to_remaining:
                    moves.append(point)
            if moves:
                for point in moves:
                    remaining.remove(point)
                    splinter.append(point)
                changed = True

        clusters.extend([remaining, splinter])
        clusters = [c for c in clusters if c]

    labels = np.empty(len(X), dtype=int)
    for label, cluster in enumerate(clusters):
        labels[cluster] = label
    return labels, clusters

def main():
    X, _ = make_blobs(n_samples=120, centers=3, cluster_std=0.85, random_state=21)
    labels, clusters = diana(X, k=3)
    print("Divisive Hierarchical Clustering (DIANA-style)")
    print("Final number of clusters:", len(clusters))
    print("Cluster sizes:", [len(c) for c in clusters])

    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=35)
    plt.title("Divisive Hierarchical Clustering")
    plt.xlabel("Feature 1"); plt.ylabel("Feature 2")
    plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main()
