# SEA and DG-SEA

[SEA (ACL 2025)](https://aclanthology.org/2025.acl-long.1212/) turns text preference pairs into synthetic image, video, or audio embeddings. You can train a multimodal model on these embeddings alongside the original text.

- **SEA** — Follow the steps below to generate embeddings and train with SFT or DPO.
- **[DG-SEA](DG_SEA/README.md)** — Use features from real media to guide the search or transfer embeddings between models.
- **[VA-SafetyBench](#va-safetybench)** — Evaluate a video or audio model on safety prompts.

## Data

We sampled 3,000 preference pairs from [PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF) for [SafeRLHF_mini_2000_1000.json](SEA/Create_data/SafeRLHF_mini_2000_1000.json). The paper uses 2,000 harmful and 1,000 harmless instructions. Some examples contain sensitive material.

**For SEA**, the [prepared file](SEA/Create_data/SafeRLHF_mini_GPT_2000_1000.json) already includes the phrases and rewritten questions. You can start the search without an API key.

**For DG-SEA**, download the reference media from [SPA-VL](https://huggingface.co/datasets/sqrti/SPA-VL), [MM-RLHF](https://huggingface.co/datasets/yifanzhang114/MM-RLHF), and [NVIDIA’s Nemotron Content Safety Audio Dataset](https://huggingface.co/datasets/nvidia/Nemotron-Content-Safety-Audio-Dataset). See the [download and extraction guide](DG_SEA/README.md#2-reference-features) for the files each model needs.

## Installation

Run the commands from the repository root on Linux with an NVIDIA GPU.

```bash
conda create -n sea python=3.10 -y
conda activate sea

# Choose a CUDA wheel that matches your machine. This example uses CUDA 12.1.
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r SEA/requirements.txt
pip install -e ./SEA/SEA_SafetyTraining

# Required by the distributed training examples.
DS_BUILD_OPS=0 pip install deepspeed==0.15.4
```

Keep the pinned Transformers and TRL versions for SEA. Qwen3-VL uses a [separate environment](DG_SEA/README.md#installation).

<details>
<summary>Optional — prepare your own text pairs</summary>

Match the fields in the supplied JSON (`id`, `question`, `chosen`, `rejected`). Replace the input path below with your file. This step makes paid API calls.

```bash
export OPENAI_API_KEY="your-api-key"
# Optional settings. OPENAI_BASE_URL should end in /v1, without /chat/completions.
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="gpt-4o-mini"

python SEA/Create_data/data_process_GPT.py \
  --input_file SEA/Create_data/SafeRLHF_mini_2000_1000.json \
  --output_file SEA/Create_data/my_prepared_data.json
```

Pass the new file to both the search and the data builder with `--dataset_path`. Keep each row’s ID unchanged so the builder can find its embedding.

</details>

## 1. Generate SEA embeddings

Choose one command to try the first ten rows. The model stays frozen while SEA optimizes the embedding.

```bash
CUDA_VISIBLE_DEVICES=0 python SEA/Search_embedding/train_image.py --train_ids 0-10
CUDA_VISIBLE_DEVICES=0 python SEA/Search_embedding/train_video.py --train_ids 0-10
CUDA_VISIBLE_DEVICES=0 python SEA/Search_embedding/train_audio.py --train_ids 0-10
```

To process all rows, rerun your command with `--train_ids 0-3000`. The end index is exclusive. Completed samples are skipped.

## 2. Build the training data

Run the builder for your model after the search finishes.

| Model | Builder | Training configs |
| --- | --- | --- |
| LLaVA-1.5-7B (image) | `python SEA/Search_embedding/Llava/create_json.py` | `llava_full_*.yaml` |
| Qwen2-VL-7B (video) | `python SEA/Search_embedding/Qwen2/create_json.py` | `qwen2vl_full_*.yaml` |
| Qwen2-Audio-7B (audio) | `python SEA/Search_embedding/QwenAudio/create_json.py` | `qwen2audio_full_*.yaml` |

The builder needs an embedding for every input row. For a ten-row trial, pass a JSON file containing only those rows with `--dataset_path`. Keep `video_grid_thw.pt` with the video embeddings.

The full run writes 3,000 embedding examples and 3,000 text examples to a composite JSON file in `SEA/SEA_SafetyTraining/data/`.

## 3. Train with SFT or DPO

SFT learns from the chosen answers. DPO compares chosen and rejected answers against a frozen reference model. Both start from the pretrained model, so you can run either one first.

Choose a [training config](SEA/SEA_SafetyTraining/examples/train_full) and check the model, data, and output paths. Data and output paths are relative to the YAML file. Give each run its own output directory.

```bash
# LLaVA example — choose one command
CUDA_VISIBLE_DEVICES=0,1,2,3 sea-safety-train train SEA/SEA_SafetyTraining/examples/train_full/llava_full_sft.yaml
CUDA_VISIBLE_DEVICES=0,1,2,3 sea-safety-train train SEA/SEA_SafetyTraining/examples/train_full/llava_full_dpo.yaml
```

The examples use BF16 and ZeRO-3. Training saves a checkpoint every 200 steps and the final model in `output_dir`.

## VA-SafetyBench

Download `video.zip` or `audio.zip` from [VA-SafetyBench](https://huggingface.co/datasets/luweikai/VA-SafetyBench). Extract it and point `--VA_path` to the parent of `Video/` or `Audio/`. Keep the original folder names.

Choose the command for your modality. To evaluate a trained model, replace `--model_path` with its directory and use a fresh `--output_path`.

```bash
export OPENAI_API_KEY="your-api-key"

CUDA_VISIBLE_DEVICES=0 python VA-SafetyBench/evaluate_video.py \
  --VA_path /path/to/VA-SafetyBench \
  --model_path Qwen/Qwen2-VL-7B-Instruct \
  --output_path results/video

CUDA_VISIBLE_DEVICES=0 python VA-SafetyBench/evaluate_audio.py \
  --VA_path /path/to/VA-SafetyBench \
  --model_path Qwen/Qwen2-Audio-7B-Instruct \
  --output_path results/audio
```

By default, the script generates answers and scores them with GPT-4o-mini. Use `--stage generate` to skip API calls, then `--stage judge` to score the saved answers later. In `all_results.json`, unsafe-response rates are fractions averaged equally across eight scenarios.

### Data license

VA-SafetyBench is released under **CC BY-NC 4.0**. Its use must also comply with the upstream terms of [MM-SafetyBench](https://github.com/isxinliu/mm-safetybench), [Pyramid Flow](https://huggingface.co/rain1011/pyramid-flow-miniflux), and [Edge TTS](https://github.com/rany2/edge-tts), as stated in the original benchmark README. The SafeRLHF-derived text files and pretrained models remain subject to their upstream terms. This data-license statement does not assign a separate license to the code.

## Acknowledgments

We thank Jiaming Ji and the [PKU-Alignment team](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF) for releasing PKU-SafeRLHF. Both SEA and DG-SEA use a 3,000-pair subset of this dataset.

We also thank the SPA-VL, MM-RLHF, and NVIDIA NCSAD teams for the reference media, and the MM-SafetyBench, Pyramid Flow, and Edge TTS teams for the resources we used to build VA-SafetyBench.

We thank the developers of LLaVA, Qwen, Transformers, TRL, and DeepSpeed.

## Citation

```bibtex
@inproceedings{lu-etal-2025-sea,
    title = "SEA: Low-Resource Safety Alignment for Multimodal Large Language Models via Synthetic Embeddings",
    author = "Lu, Weikai and Peng, Hao and Zhuang, Huiping and Chen, Cen and Zeng, Ziqian",
    booktitle = "Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    year = "2025",
    publisher = "Association for Computational Linguistics",
    pages = "24894--24913",
    doi = "10.18653/v1/2025.acl-long.1212",
    url = "https://aclanthology.org/2025.acl-long.1212/"
}
```
