"""Обучение в PyTorch Lightning с автоматическим логированием в MLflow."""

import lightning as L
import mlflow
import mlflow.pytorch
import torch
from torch import nn

from homework.tracking import AUTOLOG_EXPERIMENT, configure_tracking
from homework.wine import BATCH_SIZE, CONFIGS, SEED, TrainConfig, WineData, load_data, make_model


class WineLightningModel(L.LightningModule):
    def __init__(self, config: TrainConfig, data: WineData):
        super().__init__()
        self.lr = config.lr
        self.net = make_model(len(data.feature_names), config.hidden, len(data.class_names))
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)

    def training_step(self, batch, batch_idx):
        features, targets = batch
        loss = self.loss_fn(self(features), targets)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def _evaluate_batch(self, batch, split):
        features, targets = batch
        logits = self(features)
        accuracy = (logits.argmax(dim=1) == targets).float().mean()
        self.log(f"{split}_loss", self.loss_fn(logits, targets))
        self.log(f"{split}_accuracy", accuracy)

    def validation_step(self, batch, batch_idx):
        self._evaluate_batch(batch, "val")

    def test_step(self, batch, batch_idx):
        self._evaluate_batch(batch, "test")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)


def main() -> None:
    configure_tracking(AUTOLOG_EXPERIMENT)
    mlflow.pytorch.autolog(checkpoint=True, checkpoint_save_best_only=False)
    torch.set_num_threads(1)
    data = load_data()
    for config in CONFIGS:
        L.seed_everything(SEED)
        train_loader, val_loader, test_loader = data.loaders()
        model = WineLightningModel(config, data)
        trainer = L.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=config.epochs,
            deterministic=True,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        with mlflow.start_run(run_name=config.run_name, tags={"stage": "autolog", "dataset": "wine"}):
            mlflow.log_params({"hidden": config.hidden, "batch_size": BATCH_SIZE, "seed": SEED})
            trainer.fit(model, train_loader, val_loader)
            # Autolog записывает fit; итоговое тестирование сохраняем в тот же запуск.
            metrics = trainer.test(model, dataloaders=test_loader, verbose=False)[0]
            mlflow.log_metrics(metrics)
            print(f"{config.run_name} | test_accuracy={metrics['test_accuracy']:.3f}")


if __name__ == "__main__":
    main()
