"""Поиск, фильтрация и ранжирование завершённых запусков через MLflow API."""

import mlflow

from homework.tracking import MANUAL_EXPERIMENT, configure_tracking

COLUMNS = [
    "tags.mlflow.runName",
    "tags.stage",
    "params.lr",
    "params.hidden",
    "metrics.val_accuracy",
    "metrics.test_accuracy",
]
FINISHED = "attributes.status = 'FINISHED'"
ORDER = ["metrics.val_accuracy DESC", "metrics.val_loss ASC", "attributes.start_time DESC"]


def main() -> None:
    configure_tracking()
    if mlflow.get_experiment_by_name(MANUAL_EXPERIMENT) is None:
        print("Эксперимент wine пока не создан. Сначала запустите обучение.")
        return

    runs = mlflow.search_runs(
        experiment_names=[MANUAL_EXPERIMENT],
        filter_string=FINISHED,
        order_by=ORDER,
    )
    if runs.empty:
        print("Успешных запусков пока нет.")
        return
    print("Завершённые запуски по точности на валидации")
    print(runs.reindex(columns=COLUMNS).to_string(index=False))

    good = mlflow.search_runs(
        experiment_names=[MANUAL_EXPERIMENT],
        filter_string=f"{FINISHED} AND params.hidden = '16' AND metrics.val_accuracy > 0.9",
        order_by=ORDER,
    )
    print("\nСкрытый слой из 16 нейронов и точность на валидации выше 90%")
    if good.empty:
        print("Нет подходящих запусков.")
    else:
        print(good.reindex(columns=COLUMNS).to_string(index=False))

    best = runs.iloc[0]
    print(f"\nЛучший запуск: {best['tags.mlflow.runName']} | run_id={best['run_id']}")


if __name__ == "__main__":
    main()
