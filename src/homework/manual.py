from collections.abc import Callable
from dataclasses import asdict

import mlflow
import torch
from torch import nn
from torch.utils.data import DataLoader

from homework.wine import BATCH_SIZE, CONFIGS, SEED, TrainConfig, WineData, load_data, make_model

ArtifactLogger = Callable[[nn.Module, WineData, list[dict[str, float]]], None]


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    seen = 0
    for features, targets in loader:
        logits = model(features)
        total_loss += loss_fn(logits, targets).item() * targets.numel()
        correct += (logits.argmax(dim=1) == targets).sum().item()
        seen += targets.numel()
    return total_loss / seen, correct / seen


def train(
    config: TrainConfig,
    data: WineData,
    stage: str,
    log_artifacts: ArtifactLogger | None,
) -> None:
    torch.manual_seed(SEED)
    train_loader, val_loader, test_loader = data.loaders()
    model = make_model(len(data.feature_names), config.hidden, len(data.class_names))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    loss_fn = nn.CrossEntropyLoss()

    with mlflow.start_run(run_name=config.run_name, tags={"stage": stage, "dataset": "wine"}):
        mlflow.log_params({**asdict(config), "batch_size": BATCH_SIZE, "seed": SEED})
        history = []
        for epoch in range(config.epochs):
            model.train()
            train_loss = 0.0
            for features, targets in train_loader:
                optimizer.zero_grad()
                loss = loss_fn(model(features), targets)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * targets.numel()

            val_loss, val_accuracy = evaluate(model, val_loader, loss_fn)
            metrics = {
                "train_loss": train_loss / len(data.train),
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
            history.append(metrics)
            mlflow.log_metrics(metrics, step=epoch)

        test_loss, test_accuracy = evaluate(model, test_loader, loss_fn)
        mlflow.log_metrics({"test_loss": test_loss, "test_accuracy": test_accuracy})
        if log_artifacts is not None:
            log_artifacts(model, data, history)
        print(f"{config.run_name} | val_accuracy={val_accuracy:.3f} | test_accuracy={test_accuracy:.3f}")


def run_manual(stage: str = "manual", log_artifacts: ArtifactLogger | None = None) -> None:
    torch.set_num_threads(1)
    data = load_data()
    for config in CONFIGS:
        train(config, data, stage, log_artifacts)
