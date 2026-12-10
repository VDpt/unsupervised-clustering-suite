"""
GAUSSIAN MIXTURE MODEL (GMM)
Model / distribution-based clustering using probability distributions.

Install: pip install numpy matplotlib scikit-learn
Run:     python 07_gaussian_mixture.py
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_blobs

def main():
    X, _ = make_blobs(n_samples=300, centers=3, cluster_std=1.2,
                      random_state=18)

    # The EM algorithm estimates the Gaussian components and their parameters.
    model = GaussianMixture(n_components=3, covariance_type="full",
                            random_state=42, n_init=5)
    model.fit(X)
    labels = model.predict(X)
    probabilities = model.predict_proba(X)

    print("Gaussian Mixture Model")
    print("Number of components:", model.n_components)
    print("BIC:", round(model.bic(X), 2))
    print("AIC:", round(model.aic(X), 2))
    print("Mean membership confidence:", round(probabilities.max(axis=1).mean(), 3))

    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=30)
    plt.scatter(model.means_[:, 0], model.means_[:, 1],
                c="red", marker="X", s=160, label="Gaussian means")
    plt.title("Gaussian Mixture Model Clustering")
    plt.xlabel("Feature 1"); plt.ylabel("Feature 2")
    plt.legend(); plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main()
