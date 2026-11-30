"""Ручное логирование гиперпараметров и метрик обучения."""

from homework.manual import run_manual
from homework.tracking import MANUAL_EXPERIMENT, configure_tracking


if __name__ == "__main__":
    configure_tracking(MANUAL_EXPERIMENT)
    run_manual()
