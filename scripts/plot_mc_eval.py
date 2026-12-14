import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
  parser = argparse.ArgumentParser(
      description="Plot landing dispersion and radial error histogram."
  )
  parser.add_argument(
      "--csv", required=True, help="Path to evaluation CSV with x, y columns"
  )
  parser.add_argument(
      "--title-prefix", default="6DOF SAC v2", help="Title prefix for the plot"
  )
  parser.add_argument(
      "--out", default="mc_eval.png", help="Output PNG file path"
  )
  args = parser.parse_args()

  df = pd.read_csv(args.csv)
  dist = np.hypot(df["x"], df["y"])
  n = len(df)
  median_err = float(dist.median())
  mean_err = float(dist.mean())

  fig, axes = plt.subplots(1, 2, figsize=(12, 5))

  # Left: Landing Dispersion (x, y)
  ax = axes[0]
  ax.scatter(
      df["x"],
      df["y"],
      alpha=0.65,
      edgecolors="k",
      linewidth=0.4,
      label=f"Drops (n={n})",
  )
  for rad, style in [(25, "-"), (50, "--"), (100, ":")]:
    ax.add_patch(
        plt.Circle(
            (0, 0),
            rad,
            fill=False,
            linestyle=style,
            color="crimson",
            label=f"{rad} m radius",
        )
    )
  ax.scatter(
      [0],
      [0],
      color="gold",
      edgecolors="k",
      s=100,
      marker="*",
      zorder=5,
      label="Target",
  )
  ax.set_aspect("equal", "box")
  ax.set_xlabel("Cross-range x (m)")
  ax.set_ylabel("Down-range y (m)")
  ax.set_title(f"{args.title_prefix} Landing Dispersion (Wind 7x)")
  ax.grid(True, alpha=0.3)
  ax.legend(loc="upper right", fontsize=8)

  # Right: Radial Error Histogram
  ax2 = axes[1]
  ax2.hist(dist, bins=25, color="#00AA88", edgecolor="black", alpha=0.85)
  ax2.axvline(
      median_err,
      color="crimson",
      linestyle="--",
      linewidth=1.5,
      label=f"Median: {median_err:.1f} m",
  )
  ax2.axvline(
      mean_err,
      color="navy",
      linestyle=":",
      linewidth=1.5,
      label=f"Mean: {mean_err:.1f} m",
  )
  ax2.set_xlabel("Radial Landing Error (m)")
  ax2.set_ylabel("Drop Count")
  ax2.set_title("Radial Landing Error Distribution")
  ax2.grid(True, alpha=0.3)
  ax2.legend()

  plt.tight_layout()
  plt.savefig(args.out, dpi=200)
  print(f"Saved {args.out}")


if __name__ == "__main__":
  main()
