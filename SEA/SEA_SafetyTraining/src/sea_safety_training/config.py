from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class TrainConfig:
    model_name_or_path: str
    template: str
    stage: str
    output_dir: str
    data_path: str
    embedding_dir: str
    video_grid_thw_path: Optional[str] = None
    seed: int = 42
    do_train: bool = True
    trust_remote_code: bool = True
    deepspeed: Optional[str] = None
    logging_steps: int = 10
    save_steps: int = 200
    plot_loss: bool = True
    overwrite_output_dir: bool = True
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-5
    num_train_epochs: float = 1.0
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.0
    bf16: bool = False
    ddp_timeout: int = 18000
    weight_decay: float = 0.0
    freeze_vision_tower: bool = True
    freeze_multi_modal_projector: bool = True
    ref_model: Optional[str] = None


def load_yaml_config(config_path: str) -> TrainConfig:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    config = TrainConfig(**raw)
    if config.template not in {"llava", "qwen2_vl", "qwen2_audio"}:
        raise ValueError("Supported templates: llava, qwen2_vl, qwen2_audio.")
    if config.stage not in {"sft", "dpo"}:
        raise ValueError("Supported SEA stages: sft, dpo.")
    if config.stage == "dpo" and not config.ref_model:
        raise ValueError("Set ref_model to the unaligned base model for SEA DPO.")
    if config.template == "qwen2_vl" and not config.video_grid_thw_path:
        raise ValueError("Qwen2-VL requires video_grid_thw_path from embedding search.")
    # Resolve data, output and DeepSpeed paths relative to this YAML file.
    # Hugging Face model IDs and local model paths are left as supplied.
    for name in ["data_path", "embedding_dir", "video_grid_thw_path", "output_dir", "deepspeed"]:
        value = getattr(config, name)
        if value is not None:
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = Path(config_path).resolve().parent / path
            setattr(config, name, str(path.resolve()))
    return config


def read_args(args: Optional[Dict[str, Any]] = None):
    return args
