"""
Generate sample output (text + plot image) for all 8 algorithms.

Run from the project root:  python generate_sample_output.py
Results are saved in the sample_output/ folder.
"""
import contextlib
import importlib.util
import io
import os

import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
ALGO_DIR = os.path.join(ROOT, "algorithms")
OUT_DIR = os.path.join(ROOT, "sample_output")
os.makedirs(OUT_DIR, exist_ok=True)

def run(filename):
    name = filename[:-3]
    spec = importlib.util.spec_from_file_location(name, os.path.join(ALGO_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    plt.close("all")
    plt.show = lambda *a, **k: None  # the plot is saved below instead
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        module.main()

    with open(os.path.join(OUT_DIR, name + "_output.txt"), "w", encoding="utf-8") as f:
        f.write(buffer.getvalue())
    plt.gcf().savefig(os.path.join(OUT_DIR, name + "_plot.png"), dpi=130)
    plt.close("all")
    print("saved:", name)

if __name__ == "__main__":
    for file in sorted(os.listdir(ALGO_DIR)):
        if file.endswith(".py"):
            run(file)
