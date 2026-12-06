import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot():
    out = Path(__file__).resolve().parent / "results"
    with (out / "metrics.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    epochs = [int(row["epoch"]) for row in rows]
    for field, label in [("train_loss", "Обучение"), ("val_loss", "Проверка")]:
        plt.plot(epochs, [float(row[field]) for row in rows], "o-", label=label)
    plt.xticks(epochs)
    plt.xlabel("Эпоха")
    plt.ylabel("Ошибка предсказания токена")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "learning.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    plot()
