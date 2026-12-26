# SEA safety training

Use SEA embeddings for SFT or DPO with LLaVA-1.5-7B, Qwen2-VL-7B (video), and Qwen2-Audio-7B.

See the [repository README](../../README.md) for installation, data preparation, embedding search, training commands, and benchmark evaluation.

- `src/sea_safety_training/datasets.py` loads saved search embeddings and interleaves their rewritten questions with the original text preference pairs.
- `src/sea_safety_training/training.py` inserts embeddings at each model's modality boundary and implements SEA SFT/DPO.
- `examples/train_full` contains one SFT and one DPO configuration per model. Dataset, output, and DeepSpeed paths are relative to each YAML file.
- `sea-safety-train train <config.yaml>` launches training. `sea-safety-train env` prints device information.

SFT trains on the chosen response. DPO compares chosen and rejected responses against the frozen reference specified by `ref_model`. The encoder and projector stay frozen. Every periodic checkpoint is retained, and the final model is saved in `output_dir`.
