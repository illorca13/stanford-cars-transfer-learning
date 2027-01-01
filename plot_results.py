"""Plot saved aggregate histories, or a new experimental run."""
import argparse
from pathlib import Path
import json
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    histories = {}
    for key, label in [("from_scratch", "From scratch"),
                       ("feature_extraction", "Feature extraction"),
                       ("fine_tuning", "Fine-tuning")]:
        histories[label] = json.loads((args.results / f"{key}_results.json").read_text())
    for key, title, filename, scale in [
        ("test_acc", "Held-out accuracy (%)", "accuracy_comparison.png", 100),
        ("test_loss", "Held-out cross-entropy loss", "loss_comparison.png", 1),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.7))
        colors = ["#64748b", "#a34f77", "#4178a3"]
        for (label, h), color in zip(histories.items(), colors):
            ax.plot(range(1, len(h[key]) + 1), [scale*x for x in h[key]],
                    label=label, color=color, marker="o", linewidth=2)
        ax.set(xlabel="Epoch", ylabel=title, title=title + " by training strategy")
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(args.output / filename, dpi=160, bbox_inches="tight")
        plt.close(fig)

if __name__ == "__main__":
    main()
