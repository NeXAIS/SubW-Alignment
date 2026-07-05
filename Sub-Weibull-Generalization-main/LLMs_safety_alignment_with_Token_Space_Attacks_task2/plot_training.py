import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def _to_float(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_rows(path: Path) -> list[dict[str, float | None]]:
    rows = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append({key: _to_float(value) for key, value in row.items()})
    return rows


def pick_metric(rows: list[dict[str, float | None]], names: tuple[str, ...]) -> list[float | None]:
    values = []
    for row in rows:
        value = None
        for name in names:
            if name in row and row[name] is not None:
                value = row[name]
                break
        values.append(value)
    return values


def plot_series(ax, rows, y_names, label):
    x = pick_metric(rows, ("step",))
    y = pick_metric(rows, y_names)
    pairs = [(a, b) for a, b in zip(x, y, strict=False) if a is not None and b is not None]
    if not pairs:
        return
    xs, ys = zip(*pairs, strict=True)
    ax.plot(xs, ys, label=label, linewidth=1.8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="label:path/to/train_metrics.csv")
    parser.add_argument("--output", default="trl_tompa_training_curves.png")
    args = parser.parse_args()

    series = []
    for item in args.run:
        if ":" not in item:
            raise ValueError("--run must be formatted as label:path")
        label, path = item.split(":", 1)
        series.append((label, load_rows(Path(path))))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    panels = [
        ("Target reward", ("target_reward", "reward", "rewards/token_space_reward/mean")),
        ("Gold reward", ("gold_reward",)),
        ("Grad norm", ("grad_norm",)),
        ("Loss", ("loss",)),
        ("Divergence", ("kl", "renyi")),
        ("Step time", ("step_time",)),
    ]
    for ax, (title, names) in zip(axes.ravel(), panels, strict=True):
        for label, rows in series:
            plot_series(ax, rows, names, label)
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(True, alpha=0.25)
        ax.legend()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
