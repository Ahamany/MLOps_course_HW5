"""Ручное логирование метрик, графиков и обученной модели."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import torch
from sklearn.metrics import ConfusionMatrixDisplay
from torch import nn

from homework.manual import run_manual
from homework.tracking import MANUAL_EXPERIMENT, configure_tracking
from homework.wine import WineData


@torch.no_grad()
def log_artifacts(
    model: nn.Module, data: WineData, history: list[dict[str, float]]
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    epochs = range(1, len(history) + 1)
    for key, label in (("train_loss", "Обучение"), ("val_loss", "Валидация")):
        ax.plot(epochs, [metrics[key] for metrics in history], label=label)
    ax.set(xlabel="Эпоха", ylabel="Cross-entropy", title="Динамика ошибки")
    ax.legend()
    mlflow.log_figure(fig, "loss.png")
    plt.close(fig)

    test_features, test_targets = data.test.tensors
    predictions = model(test_features).argmax(dim=1)
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        test_targets.numpy(),
        predictions.numpy(),
        labels=range(len(data.class_names)),
        display_labels=data.class_names,
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set(xlabel="Предсказанный класс", ylabel="Истинный класс", title="Матрица ошибок на тесте")
    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.close(fig)

    mlflow.log_dict(
        {
            "feature_names": data.feature_names,
            "class_names": data.class_names,
            "mean": data.scaler.mean_.tolist(),
            "scale": data.scaler.scale_.tolist(),
        },
        "preprocessing.json",
    )
    mlflow.pytorch.log_model(
        model,
        name="model",
        input_example=data.train.tensors[0][:5].numpy(),
        serialization_format="pt2",
    )


if __name__ == "__main__":
    configure_tracking(MANUAL_EXPERIMENT)
    run_manual(stage="artifacts", log_artifacts=log_artifacts)
