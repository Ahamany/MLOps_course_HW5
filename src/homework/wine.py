from dataclasses import dataclass

import numpy as np
import torch
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
BATCH_SIZE = 16


@dataclass(frozen=True)
class TrainConfig:
    lr: float
    hidden: int
    epochs: int

    @property
    def run_name(self) -> str:
        return f"lr={self.lr}, hidden={self.hidden}, epochs={self.epochs}"


CONFIGS = (
    TrainConfig(lr=0.01, hidden=16, epochs=15),
    TrainConfig(lr=0.003, hidden=32, epochs=25),
    TrainConfig(lr=0.0003, hidden=16, epochs=15),
)


@dataclass(frozen=True)
class WineData:
    train: TensorDataset
    val: TensorDataset
    test: TensorDataset
    feature_names: list[str]
    class_names: list[str]
    scaler: StandardScaler

    def loaders(self) -> tuple[DataLoader, DataLoader, DataLoader]:
        return (
            DataLoader(
                self.train,
                batch_size=BATCH_SIZE,
                shuffle=True,
                generator=torch.Generator().manual_seed(SEED),
            ),
            DataLoader(self.val, batch_size=BATCH_SIZE),
            DataLoader(self.test, batch_size=BATCH_SIZE),
        )


def load_data() -> WineData:
    wine = load_wine()
    X_train, X_eval, y_train, y_eval = train_test_split(
        wine.data, wine.target, test_size=0.4, stratify=wine.target, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_eval, y_eval, test_size=0.5, stratify=y_eval, random_state=SEED
    )
    scaler = StandardScaler().fit(X_train)

    def as_dataset(features: np.ndarray, targets: np.ndarray) -> TensorDataset:
        standardized = scaler.transform(features)
        return TensorDataset(
            torch.tensor(standardized, dtype=torch.float32),
            torch.tensor(targets, dtype=torch.long),
        )

    return WineData(
        train=as_dataset(X_train, y_train),
        val=as_dataset(X_val, y_val),
        test=as_dataset(X_test, y_test),
        feature_names=list(wine.feature_names),
        class_names=wine.target_names.tolist(),
        scaler=scaler,
    )


def make_model(input_size: int, hidden: int, classes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_size, hidden),
        nn.GELU(),
        nn.Dropout(p=0.15),
        nn.Linear(hidden, hidden // 2),
        nn.GELU(),
        nn.Linear(hidden // 2, classes),
    )
