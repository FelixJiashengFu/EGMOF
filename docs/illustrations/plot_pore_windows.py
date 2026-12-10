"""Plot the bundled Zeo++ .res files. Run with Python and matplotlib."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    output = Path(__file__).resolve().parent
    data = output.parents[1] / "src/egmof/descriptors/cif_opt"
    rows = []
    for path in data.glob("*.res"):
        cavity, window, _ = map(float, path.read_text().split()[-3:])
        rows.append((window, cavity, path.stem))
    rows.sort()

    fig, ax = plt.subplots(figsize=(9.4, 4.8), layout="constrained")
    for y, (window, cavity, _) in enumerate(rows):
        ax.plot([window, cavity], [y, y], color="#a5bec2", linewidth=2.4, zorder=1)
        ax.scatter(window, y, s=55, color="#116c67", zorder=2)
        ax.scatter(cavity, y, s=62, marker="D", color="#a94826", zorder=2)
    ax.set_yticks(range(len(rows)), [name for _, _, name in rows], fontsize=10)
    ax.set_xlabel("Sphere diameter (Å)")
    ax.set_xlim(0, 19)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xticks(range(0, 19, 2))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e0e7e5")
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    legend = [
        Line2D([], [], marker="o", linestyle="", color="#116c67", label="Largest free sphere  (Df)"),
        Line2D([], [], marker="D", linestyle="", color="#a94826", label="Largest included sphere  (Di)"),
    ]
    ax.legend(handles=legend, loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    fig.savefig(output / "pore-windows.png", dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
