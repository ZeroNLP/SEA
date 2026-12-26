import logging
import os
from typing import Iterable, Optional, Sequence

import torch
from transformers.trainer import TRAINER_STATE_NAME


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    return logging.getLogger(name)


def get_device_count() -> int:
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    return 0


def print_env() -> None:
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA device count: {get_device_count()}")
    print(f"FORCE_TORCHRUN: {os.getenv('FORCE_TORCHRUN', '0')}")


def plot_loss(
    output_dir: str,
    keys: Iterable[str] = ("loss",),
    log_history: Optional[Sequence[dict]] = None,
) -> None:
    trainer_state_path = os.path.join(output_dir, TRAINER_STATE_NAME)

    try:
        import matplotlib

        matplotlib.use("agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    if log_history is None:
        if not os.path.exists(trainer_state_path):
            return
        import json

        with open(trainer_state_path, "r", encoding="utf-8") as f:
            trainer_state = json.load(f)

        log_history = trainer_state.get("log_history", [])

    for key in keys:
        steps = []
        values = []
        for record in log_history:
            if key in record and "step" in record:
                steps.append(record["step"])
                values.append(record[key])

        if not values:
            continue

        plt.figure()
        plt.plot(steps, values, color="#1f77b4", label=key)
        plt.xlabel("step")
        plt.ylabel(key)
        plt.title(f"training {key}")
        plt.legend()
        figure_path = os.path.join(output_dir, f"training_{key.replace('/', '_')}.png")
        plt.savefig(figure_path, format="png", dpi=100)
        plt.close()
