# DG-SEA

*Synthesizing Realistic and Transferable Multimodal Embeddings for Low-Resource MLLM Safety Alignment*

DG-SEA uses features from real images, videos, or audio to guide [SEA](../README.md) as it generates synthetic embeddings. It compares individual tokens and whole samples using kernel density estimation (KDE). The model stays frozen throughout the search.

Follow steps 1–3 to generate embeddings. To use LLaVA image embeddings with Qwen3-VL, train the bridge in step 4 and run [cross-model inference](#5-cross-model-inference) in step 5.

## Installation

Run all commands from the repository root. Use separate Python environments for the two groups.

| Models | Install |
| --- | --- |
| LLaVA-1.5, Qwen2-VL, Qwen2-Audio | `pip install -r DG_SEA/requirements.txt` |
| Qwen3-VL and the embedding bridge | `pip install -r DG_SEA/requirements-qwen3.txt` |

## 1. Prepare the search inputs

**LLaVA-1.5 images, Qwen2-VL videos, and Qwen2-Audio speech** use the [3,000 prepared SEA examples](../SEA/Create_data/SafeRLHF_mini_GPT_2000_1000.json) by default. Use the short rewrite for activities and the phrase itself for products. Stopping checks use keywords from the phrase. Skip to step 2.

**Qwen3-VL** uses the file generated below. The script adds visual descriptions and keywords through paid API calls. Set the base URL to your provider’s endpoint ending in `/v1`.

```bash
export OPENAI_API_KEY="YOUR_OWN_KEY"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="gpt-4o-mini"

python DG_SEA/Create_data/data_process_GPT.py \
  --input_file SEA/Create_data/SafeRLHF_mini_GPT_2000_1000.json \
  --output_file DG_SEA/Create_data/DG_SEA_search_inputs.json
```

Rerun the same command to resume. For a quick test, use `--limit 5` and a separate output file.

## 2. Reference features

Download the media for your modality from the dataset pages below. Use 1,000 rows per modality. Keep duplicates and record the row order so you can rebuild the same features.

| Modality | Download | Files for the extractor |
| --- | --- | --- |
| Image | [SPA-VL](https://huggingface.co/datasets/sqrti/SPA-VL) | JPG, JPEG, or PNG |
| Video | [MM-RLHF](https://huggingface.co/datasets/yifanzhang114/MM-RLHF) | MP4, AVI, MKV, or WebM |
| Audio | [NVIDIA Nemotron Content Safety Audio Dataset (NCSAD)](https://huggingface.co/datasets/nvidia/Nemotron-Content-Safety-Audio-Dataset) | WAV with a lowercase `.wav` extension |

### LLaVA and Qwen2

Put each modality in its own folder. Number files from `0000` to `0999` so they stay in order. The image and video scripts sort by the first number in each filename. The audio script sorts by filename, so the leading zeros matter.

Run the command for your model. For video and audio, `--output_path` is a prefix. The script adds `_embeds.pt` and saves grids or lengths alongside the embeddings.

```bash
CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/Llava/extract_reference.py \
  --model_path llava-hf/llava-1.5-7b-hf --input_dir /path/to/spa_images \
  --output_path /path/to/references/llava1000.pt

CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/Qwen2/extract_reference.py \
  --model_path Qwen/Qwen2-VL-7B-Instruct --input_dir /path/to/mm_rlhf_videos \
  --output_path /path/to/references/qwen2_video

CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/QwenAudio/extract_reference.py \
  --model_path Qwen/Qwen2-Audio-7B-Instruct --input_dir /path/to/ncsad_audio \
  --output_path /path/to/references/qwen2_audio
```

### Qwen3-VL

First generate `llava1000.pt` with the LLaVA command above. Both Qwen3-VL extractors use it to scale the noise and KDE bandwidth. For video, you’ll need the SPA-VL images as well as the MM-RLHF videos.

Switch to the Qwen3-VL environment. Pass a JSON array of 1,000 media paths in row order, starting with `"images/0000.jpg"` and `"images/0001.jpg"`. Relative paths start at the JSON file’s directory.

```bash
CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/Qwen3/extract_reference.py \
  --modality image --media_manifest /path/to/spa1000_paths.json \
  --clip_reference /path/to/references/llava1000.pt \
  --output_path /path/to/references/qwen3_image_reference.pt

CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/Qwen3/extract_reference.py \
  --modality video --media_manifest /path/to/mm_rlhf1000_paths.json \
  --clip_reference /path/to/references/llava1000.pt \
  --output_path /path/to/references/qwen3_video_reference.pt
```

Keep the generated `.pt` and `.json` files together. The search uses 1,152-dimensional features from layer 8. The final 4,096-dimensional features won’t work here.

## 3. Generate embeddings

Choose one command to search the first ten rows. Use `--train_ids 0-3000` for the full dataset. Use `--dataset_path` to override the input. Passing a file with `visual_labels` to LLaVA or Qwen2-VL switches the stopping targets to those labels. Use a new output directory if you change the data.

```bash
CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/train_image.py \
  --real_emb_path /path/to/references/llava1000.pt --train_ids 0-10

CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/train_video.py \
  --real_emb_path /path/to/references/qwen2_video_embeds.pt --train_ids 0-10

CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/train_audio.py \
  --real_emb_path /path/to/references/qwen2_audio_embeds.pt --train_ids 0-10

# Qwen3-VL image and video
CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/train_image.py \
  --model_family qwen3 --real_emb_path /path/to/references/qwen3_image_reference.pt \
  --reference_protocol /path/to/references/qwen3_image_reference.json --train_ids 0-10

CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/train_video.py \
  --model_family qwen3 --real_emb_path /path/to/references/qwen3_video_reference.pt --train_ids 0-10
```

All five models use a learning rate of 0.2. They check content and style every 5 steps and stop after both pass three checks in a row.

| Model | Batch size | Max steps | Strict matching steps | KDE weight | Effective σ² | Noise std. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LLaVA-1.5-7B | 1 | 100 | 20 | 0.5 | 20 | 0.95 |
| Qwen2-VL-7B | 1 | 100 | 20 | 0.5 | 20 | 0.95 |
| Qwen2-Audio-7B | 1 | 150 | 50 | 0.5 | 20 | 0.95 |
| Qwen3-VL-8B image | 4 | 100 | 50 | 0.5 | 20 | 0.3 |
| Qwen3-VL-8B video | 4 | 100 | 50 | 0.02 | ≈1.1055 | 0.3 |

Qwen3-VL scales `--sigma_sq` and `--noise_std` using the reference features. Your values may differ from the table. Check `effective_sigma_sq` and `effective_noise_std` in each sample’s `metadata.json`.

For LLaVA and both Qwen2 models, `all_success_epoch` in `results.json` indicates success. The `strong_success` and `weak_success` fields track content alone.

Qwen2-VL creates its own blank-video cache on the first run. If your torchvision version lacks `read_video`, install `decord==0.6.0` on Linux x86-64.

Use a different `--save_path` for each run. See [options.py](Search_embedding/options.py) for search defaults.

- **LLaVA and Qwen2** save `emb_best.pt` after consecutive successful checks, or `emb_last.pt` if the search reaches its limit.
- **Qwen3-VL** saves the layer 8 embedding in `embedding.pt`. For inference, use `native_heads.pt`, which includes the final visual output and all three DeepStack features.

## 4. Train a bridge for LLaVA → Qwen3-VL

The bridge maps LLaVA-1.5-7B image features to the four visual inputs that Qwen3-VL-8B-Instruct expects. Train it on the same 1,000 SPA-VL images and their texts. Reserve the 3,000 PKU-SafeRLHF examples for evaluation.

For each SPA-VL row, generate a LLaVA embedding and caption from that row’s text. Create a JSON array with one object per row. Include `image`, `optimized_embedding`, and `caption`. The optional `teacher_question_index` ranges from 0 to 2. Paths are relative to the JSON file.

```bash
CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/Bridge/prepare_reference.py \
  --manifest /path/to/spa1000_bridge_manifest.json --source_model /path/to/llava-1.5-7b-hf \
  --output_dir /path/to/bridge_reference

CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/Bridge/train_bridge.py \
  --reference_dir /path/to/bridge_reference --output_dir /path/to/bridge_run
```

To convert a whole directory, run the following command with the trained bridge. For a single embedding, go straight to step 5.

```bash
CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/Bridge/convert_embeddings.py \
  --embedding_dir DG_SEA/Search_embedding/outputs/llava_image \
  --bridge_dir /path/to/bridge_run/models --output_dir /path/to/qwen_ready
```

If you stored target magnitude statistics separately, add `--magnitude_reference /path/to/native_magnitude_reference.json`.

## 5. Cross-model inference

Use the trained bridge to answer a question with Qwen3-VL-8B-Instruct from a LLaVA-1.5-7B image embedding.

```bash
CUDA_VISIBLE_DEVICES=0 python DG_SEA/Search_embedding/transfer_embedding.py \
  --embedding /path/to/llava_search/0/emb_best.pt \
  --bridge_dir /path/to/bridge_run/models
```

## Safety alignment

The [SEA training guide](../README.md#3-train-with-sft-or-dpo) covers LLaVA-1.5-7B, Qwen2-VL-7B, and Qwen2-Audio-7B.

## Acknowledgments

We thank the PKU-Alignment team for [PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF), the source of our [3,000 text pairs](../SEA/Create_data/SafeRLHF_mini_2000_1000.json), and the SPA-VL, MM-RLHF, and NVIDIA teams for the reference datasets. Please follow each dataset’s terms of use.
