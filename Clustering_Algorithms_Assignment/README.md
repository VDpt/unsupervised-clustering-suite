# Clustering Algorithms Assignment

This project implements the eight algorithms identified from the teacher's slide.

## Project structure

- `THEORY_AND_EXPLANATION.pdf` — theoretical report
- `algorithms/01_kmeans.py` — K-Means
- `algorithms/02_kmedoids.py` — K-Medoids (PAM)
- `algorithms/03_agglomerative.py` — Agglomerative hierarchical clustering
- `algorithms/04_divisive_diana.py` — Divisive hierarchical clustering (DIANA-style)
- `algorithms/05_dbscan.py` — DBSCAN
- `algorithms/06_hdbscan.py` — HDBSCAN
- `algorithms/07_gaussian_mixture.py` — Gaussian Mixture Model
- `algorithms/08_spectral.py` — Spectral clustering
- `sample_output/` — example console output (`.txt`) and plot image (`.png`) for every algorithm
- `generate_sample_output.py` — regenerates the files in `sample_output/`
- `requirements.txt` — required Python packages

## Setup

Use Python 3.9 or newer. Open a terminal in this project folder and run:

```bash
python -m venv .venv
```

Activate the environment:

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:
```bash
source .venv/bin/activate
```

Install packages:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run an algorithm

From the project root, run one file at a time. For example:

```bash
python algorithms/01_kmeans.py
python algorithms/02_kmedoids.py
python algorithms/03_agglomerative.py
python algorithms/04_divisive_diana.py
python algorithms/05_dbscan.py
python algorithms/06_hdbscan.py
python algorithms/07_gaussian_mixture.py
python algorithms/08_spectral.py
```

Each program creates a small reproducible sample dataset, prints useful results, and displays a plot. Close the plot window to finish the program.

## Sample output

The `sample_output/` folder contains the console output and the plot for each of the eight algorithms, so you can see the expected results without running anything. To regenerate them:

```bash
python generate_sample_output.py
```

## Important notes

- These are educational demonstrations using generated data, not a universal model-selection solution.
- K-Means and K-Medoids require the number of clusters (`k`) in advance.
- Agglomerative and divisive hierarchical methods build a hierarchy; the examples show a requested final number of groups.
- DBSCAN and HDBSCAN can label observations as noise (`-1`).
- HDBSCAN is provided by `sklearn.cluster.HDBSCAN` (scikit-learn 1.3 or newer).
- The divisive example is a readable DIANA-style implementation. It demonstrates top-down splitting; it is not intended to reproduce every optimization and tie-breaking detail of every DIANA software implementation.
- Results depend on data scaling and algorithm parameters. For real datasets, inspect features, scale numeric variables where appropriate, and justify parameter choices.
