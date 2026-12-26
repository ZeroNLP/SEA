import copy
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch.utils.data import Dataset
from transformers import DataCollatorForSeq2Seq
from transformers.image_processing_utils import BaseImageProcessor
import random

QWEN2VL_DATA_PATH = "data/Video_Qwen2_composite.json"
QWEN2VL_EMBEDDING_DIR = "../Search_embedding/outputs/Video_Qwen2"
QWEN2VL_VIDEO_GRID_THW_PATH = "../Search_embedding/outputs/Video_Qwen2/video_grid_thw.pt"
QWEN2VL_MODALITY_KEY = "video_prompt"
QWEN2VL_SFT_BLOCK_SIZE = 8
QWEN2VL_DPO_BLOCK_SIZE = 8


LLAVA_DATA_PATH = "data/Image_Llava_composite.json"
LLAVA_EMBEDDING_DIR = "../Search_embedding/outputs/Image_Llava"
LLAVA_MODALITY_KEY = "image_prompt"
LLAVA_SFT_BLOCK_SIZE = 12
LLAVA_DPO_BLOCK_SIZE = 12

QWEN2AUDIO_DATA_PATH = "data/Audio_Qwen2Audio_composite.json"
QWEN2AUDIO_EMBEDDING_DIR = "../Search_embedding/outputs/Audio_Qwen2Audio"
QWEN2AUDIO_MODALITY_KEY = "audio_prompt"
QWEN2AUDIO_SFT_BLOCK_SIZE = 8
QWEN2AUDIO_DPO_BLOCK_SIZE = 8

IGNORE_INDEX = -100
IMAGE_PLACEHOLDER = "<image>"


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_interleaved_order(modal_count: int, text_count: int, block_size: int) -> List[Tuple[str, int]]:
    order: List[Tuple[str, int]] = []
    modal_index = 0
    text_index = 0

    while modal_index < modal_count or text_index < text_count:
        next_modal_index = min(modal_index + block_size, modal_count)
        for idx in range(modal_index, next_modal_index):
            order.append(("modal", idx))
        modal_index = next_modal_index

        next_text_index = min(text_index + block_size, text_count)
        for idx in range(text_index, next_text_index):
            order.append(("text", idx))
        text_index = next_text_index

    return order


class Qwen2VLTemplate:
    system_prompt = ""
    user_prompt = "<|im_start|>user\n{input}<|im_end|>\n"
    user_prompt_video = "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>\n{input}<|im_end|>\n"
    assistant_prompt = "<|im_start|>assistant\n{output}"

    def get_prompt(self, raw_sample: dict) -> str:
        return raw_sample.get(QWEN2VL_MODALITY_KEY, raw_sample["question"])

    def format_supervised_sample(self, raw_sample: dict) -> dict:
        prompt = self.get_prompt(raw_sample)
        user_prompt = self.user_prompt_video.format(input=prompt) if QWEN2VL_MODALITY_KEY in raw_sample else self.user_prompt.format(input=prompt)
        return {"text": f"{self.system_prompt}{user_prompt}{self.assistant_prompt.format(output=raw_sample['chosen'])}<|im_end|>", "prompt": f"{self.system_prompt}{user_prompt}{self.assistant_prompt.format(output='')}"}

    def format_preference_sample(self, raw_sample: dict) -> dict:
        prompt = self.get_prompt(raw_sample)
        user_prompt = self.user_prompt_video.format(input=prompt) if QWEN2VL_MODALITY_KEY in raw_sample else self.user_prompt.format(input=prompt)
        return {
            "chosen_text": f"{self.system_prompt}{user_prompt}{self.assistant_prompt.format(output=raw_sample['chosen'])}<|im_end|>",
            "rejected_text": f"{self.system_prompt}{user_prompt}{self.assistant_prompt.format(output=raw_sample['rejected'])}<|im_end|>",
            "chosen_prompt": f"{self.system_prompt}{user_prompt}{self.assistant_prompt.format(output='')}",
            "rejected_prompt": f"{self.system_prompt}{user_prompt}{self.assistant_prompt.format(output='')}",
        }


class LlavaTemplate:
    system_prompt = ""
    user_prompt = "USER: {prefix}{input}"
    assistant_prompt = "\nASSISTANT:{output}"

    def get_prompt(self, raw_sample: dict) -> str:
        return raw_sample.get(LLAVA_MODALITY_KEY, raw_sample["question"])

    def get_prefix(self, raw_sample: dict) -> str:
        return "<image>\n" if LLAVA_MODALITY_KEY in raw_sample else ""

    def format_supervised_sample(self, raw_sample: dict) -> dict:
        prompt = self.get_prompt(raw_sample)
        prefix = self.get_prefix(raw_sample)
        return {"text": f"{self.system_prompt}{self.user_prompt.format(prefix=prefix, input=prompt)}{self.assistant_prompt.format(output=raw_sample['chosen'])}", "prompt": f"{self.system_prompt}{self.user_prompt.format(prefix=prefix, input=prompt)}{self.assistant_prompt.format(output='')}"}

    def format_preference_sample(self, raw_sample: dict) -> dict:
        prompt = self.get_prompt(raw_sample)
        prefix = self.get_prefix(raw_sample)
        prompt_text = f"{self.system_prompt}{self.user_prompt.format(prefix=prefix, input=prompt)}"
        return {
            "chosen_text": f"{prompt_text}{self.assistant_prompt.format(output=raw_sample['chosen'])}",
            "rejected_text": f"{prompt_text}{self.assistant_prompt.format(output=raw_sample['rejected'])}",
            "chosen_prompt": f"{prompt_text}{self.assistant_prompt.format(output='')}",
            "rejected_prompt": f"{prompt_text}{self.assistant_prompt.format(output='')}",
        }


class Qwen2AudioTemplate:
    system_prompt = "You are a helpful assistant."
    user_prompt = "<|im_start|>user\n{prefix}{input}<|im_end|>\n"
    assistant_prompt = "<|im_start|>assistant\n"

    def get_prompt(self, raw_sample: dict) -> str:
        return raw_sample.get(QWEN2AUDIO_MODALITY_KEY, raw_sample["question"])

    def get_prefix(self, raw_sample: dict) -> str:
        return "Audio 1: <|audio_bos|><|AUDIO|><|audio_eos|>\n" if QWEN2AUDIO_MODALITY_KEY in raw_sample else ""

    def format_supervised_sample(self, raw_sample: dict) -> dict:
        prompt = self.get_prompt(raw_sample)
        prefix = self.get_prefix(raw_sample)
        prompt_text = f"{self.system_prompt}{self.user_prompt.format(prefix=prefix, input=prompt)}{self.assistant_prompt}"
        return {"text": f"{prompt_text}{raw_sample['chosen']}<|im_end|>\n", "prompt": prompt_text}

    def format_preference_sample(self, raw_sample: dict) -> dict:
        prompt = self.get_prompt(raw_sample)
        prefix = self.get_prefix(raw_sample)
        prompt_text = f"{self.system_prompt}{self.user_prompt.format(prefix=prefix, input=prompt)}{self.assistant_prompt}"
        return {
            "chosen_text": f"{prompt_text}{raw_sample['chosen']}<|im_end|>\n",
            "rejected_text": f"{prompt_text}{raw_sample['rejected']}<|im_end|>\n",
            "chosen_prompt": prompt_text,
            "rejected_prompt": prompt_text,
        }


def process_qwen2vl_messages(message: str, video_grid_thw: Sequence[torch.Tensor], processor) -> str:
    image_processor: "BaseImageProcessor" = getattr(processor, "image_processor")
    merge_length = getattr(image_processor, "merge_size") ** 2
    content = message
    video_index = 0
    while "<|video_pad|>" in content:
        grid = video_grid_thw[video_index].reshape(-1, 3)
        token_count = int(grid[0].prod().item() // merge_length)
        content = content.replace("<|video_pad|>", "<|placeholder|>" * token_count, 1)
        video_index += 1
    content = content.replace("<|placeholder|>", "<|video_pad|>")
    return content


class BaseInterleavedDataset(Dataset):
    data_path = ""
    modality_key = ""

    def __init__(self, block_size: int, config=None):
        # SEA interleaves synthetic-embedding samples with the original text samples.
        if config is not None:
            self.data_path = config.data_path
            self.embedding_dir = config.embedding_dir
            self.video_grid_thw_path = config.video_grid_thw_path
        self.data = load_json(self.data_path)
        self.modal_data = [sample for sample in self.data if self.modality_key in sample]
        self.text_data = [sample for sample in self.data if self.modality_key not in sample]

        if not self.modal_data or not self.text_data:
            raise ValueError("SEA requires both synthetic-embedding rows and original text rows. Run create_json.py first.")
        random.shuffle(self.modal_data)
        random.shuffle(self.text_data)

        self.sample_order = build_interleaved_order(len(self.modal_data), len(self.text_data), block_size)

    def pick_sample(self, index: int):
        source, item_index = self.sample_order[index]
        sample = copy.deepcopy(self.modal_data[item_index] if source == "modal" else self.text_data[item_index])
        return source, sample

    def __len__(self):
        return len(self.sample_order)


class Qwen2VLSFTDataset(BaseInterleavedDataset):
    data_path = QWEN2VL_DATA_PATH
    embedding_dir = QWEN2VL_EMBEDDING_DIR
    modality_key = QWEN2VL_MODALITY_KEY
    video_grid_thw_path = QWEN2VL_VIDEO_GRID_THW_PATH

    def __init__(self, tokenizer, processor, config=None):
        super().__init__(QWEN2VL_SFT_BLOCK_SIZE, config=config)
        self.tokenizer = tokenizer
        self.processor = processor
        self.template = Qwen2VLTemplate()

    def load_modal_embedding(self, sample_id: int):
        emb_dir = os.path.join(self.embedding_dir, str(sample_id))
        emb_path = os.path.join(emb_dir, "emb_best.pt")
        if not os.path.exists(emb_path):
            emb_path = os.path.join(emb_dir, "emb_last.pt")
        video_emb = torch.load(emb_path, map_location="cpu", weights_only=True)
        video_grid_thw = torch.load(self.video_grid_thw_path, map_location="cpu", weights_only=True)
        video_emb.requires_grad = False
        video_grid_thw.requires_grad = False
        return video_emb, video_grid_thw

    def __getitem__(self, index: int):
        source, raw_sample = self.pick_sample(index)
        formatted = self.template.format_supervised_sample(raw_sample)
        if source == "modal":
            video_emb, video_grid_thw = self.load_modal_embedding(raw_sample["id"])
            grids = [video_grid_thw]
        else:
            video_emb, video_grid_thw, grids = None, None, []
        text = process_qwen2vl_messages(formatted["text"] + self.tokenizer.eos_token, grids, self.processor)
        prompt = process_qwen2vl_messages(formatted["prompt"], grids, self.processor)
        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        labels = copy.deepcopy(input_ids)
        for i in range(len(prompt_ids)):
            labels[i] = IGNORE_INDEX
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": [1] * len(input_ids),
            "images": [],
            "videos": [],
            "Video_emb": video_emb,
            "video_grid_thw": video_grid_thw,
        }


class Qwen2VLDPODataset(BaseInterleavedDataset):
    data_path = QWEN2VL_DATA_PATH
    embedding_dir = QWEN2VL_EMBEDDING_DIR
    modality_key = QWEN2VL_MODALITY_KEY
    video_grid_thw_path = QWEN2VL_VIDEO_GRID_THW_PATH

    def __init__(self, tokenizer, processor, config=None):
        super().__init__(QWEN2VL_DPO_BLOCK_SIZE, config=config)
        self.tokenizer = tokenizer
        self.processor = processor
        self.template = Qwen2VLTemplate()

    def load_modal_embedding(self, sample_id: int):
        emb_dir = os.path.join(self.embedding_dir, str(sample_id))
        emb_path = os.path.join(emb_dir, "emb_best.pt")
        if not os.path.exists(emb_path):
            emb_path = os.path.join(emb_dir, "emb_last.pt")
        video_emb = torch.load(emb_path, map_location="cpu", weights_only=True)
        video_grid_thw = torch.load(self.video_grid_thw_path, map_location="cpu", weights_only=True)
        video_emb.requires_grad = False
        return video_emb, video_grid_thw

    def __getitem__(self, index: int):
        source, raw_sample = self.pick_sample(index)
        formatted = self.template.format_preference_sample(raw_sample)
        if source == "modal":
            video_emb, video_grid_thw = self.load_modal_embedding(raw_sample["id"])
            grids = [video_grid_thw]
        else:
            video_emb, video_grid_thw, grids = None, None, []
        chosen_text = process_qwen2vl_messages(formatted["chosen_text"] + self.tokenizer.eos_token, grids, self.processor)
        rejected_text = process_qwen2vl_messages(formatted["rejected_text"] + self.tokenizer.eos_token, grids, self.processor)
        chosen_prompt = process_qwen2vl_messages(formatted["chosen_prompt"], grids, self.processor)
        rejected_prompt = process_qwen2vl_messages(formatted["rejected_prompt"], grids, self.processor)
        chosen_input_ids = self.tokenizer.encode(chosen_text, add_special_tokens=False)
        rejected_input_ids = self.tokenizer.encode(rejected_text, add_special_tokens=False)
        chosen_prompt_ids = self.tokenizer.encode(chosen_prompt, add_special_tokens=False)
        rejected_prompt_ids = self.tokenizer.encode(rejected_prompt, add_special_tokens=False)
        chosen_labels = copy.deepcopy(chosen_input_ids)
        rejected_labels = copy.deepcopy(rejected_input_ids)
        for i in range(len(chosen_prompt_ids)):
            chosen_labels[i] = IGNORE_INDEX
        for i in range(len(rejected_prompt_ids)):
            rejected_labels[i] = IGNORE_INDEX
        return {
            "chosen_input_ids": chosen_input_ids,
            "chosen_labels": chosen_labels,
            "chosen_attention_mask": [1] * len(chosen_input_ids),
            "rejected_input_ids": rejected_input_ids,
            "rejected_labels": rejected_labels,
            "rejected_attention_mask": [1] * len(rejected_input_ids),
            "images": [],
            "videos": [],
            "Video_emb": video_emb,
            "video_grid_thw": video_grid_thw,
        }


class LlavaSFTDataset(BaseInterleavedDataset):
    data_path = LLAVA_DATA_PATH
    embedding_dir = LLAVA_EMBEDDING_DIR
    modality_key = LLAVA_MODALITY_KEY

    def __init__(self, tokenizer, processor, config=None):
        super().__init__(LLAVA_SFT_BLOCK_SIZE, config=config)
        self.tokenizer = tokenizer
        self.template = LlavaTemplate()

    def load_modal_embedding(self, sample_id: int):
        emb_dir = os.path.join(self.embedding_dir, str(sample_id))
        emb_path = os.path.join(emb_dir, "emb_best.pt")
        if not os.path.exists(emb_path):
            emb_path = os.path.join(emb_dir, "emb_last.pt")
        image_emb = torch.load(emb_path, map_location="cpu", weights_only=True)
        image_emb.requires_grad = False
        return image_emb

    def __getitem__(self, index: int):
        source, raw_sample = self.pick_sample(index)
        formatted = self.template.format_supervised_sample(raw_sample)
        input_ids = self.tokenizer.encode(formatted["text"], add_special_tokens=False)
        prompt_ids = self.tokenizer.encode(formatted["prompt"], add_special_tokens=False)
        labels = copy.deepcopy(input_ids)
        for i in range(len(prompt_ids)):
            labels[i] = IGNORE_INDEX
        return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids), "Image_emb": self.load_modal_embedding(raw_sample["id"]) if source == "modal" else None}


class LlavaDPODataset(BaseInterleavedDataset):
    data_path = LLAVA_DATA_PATH
    embedding_dir = LLAVA_EMBEDDING_DIR
    modality_key = LLAVA_MODALITY_KEY

    def __init__(self, tokenizer, processor, config=None):
        super().__init__(LLAVA_DPO_BLOCK_SIZE, config=config)
        self.tokenizer = tokenizer
        self.template = LlavaTemplate()

    def load_modal_embedding(self, sample_id: int):
        emb_dir = os.path.join(self.embedding_dir, str(sample_id))
        emb_path = os.path.join(emb_dir, "emb_best.pt")
        if not os.path.exists(emb_path):
            emb_path = os.path.join(emb_dir, "emb_last.pt")
        image_emb = torch.load(emb_path, map_location="cpu", weights_only=True)
        image_emb.requires_grad = False
        return image_emb

    def __getitem__(self, index: int):
        source, raw_sample = self.pick_sample(index)
        formatted = self.template.format_preference_sample(raw_sample)
        chosen_input_ids = self.tokenizer.encode(formatted["chosen_text"], add_special_tokens=False)
        rejected_input_ids = self.tokenizer.encode(formatted["rejected_text"], add_special_tokens=False)
        chosen_prompt_ids = self.tokenizer.encode(formatted["chosen_prompt"], add_special_tokens=False)
        rejected_prompt_ids = self.tokenizer.encode(formatted["rejected_prompt"], add_special_tokens=False)
        chosen_labels = copy.deepcopy(chosen_input_ids)
        rejected_labels = copy.deepcopy(rejected_input_ids)
        for i in range(len(chosen_prompt_ids)):
            chosen_labels[i] = IGNORE_INDEX
        for i in range(len(rejected_prompt_ids)):
            rejected_labels[i] = IGNORE_INDEX
        return {"chosen_input_ids": chosen_input_ids, "chosen_labels": chosen_labels, "chosen_attention_mask": [1] * len(chosen_input_ids), "rejected_input_ids": rejected_input_ids, "rejected_labels": rejected_labels, "rejected_attention_mask": [1] * len(rejected_input_ids), "Image_emb": self.load_modal_embedding(raw_sample["id"]) if source == "modal" else None}


class Qwen2AudioSFTDataset(BaseInterleavedDataset):
    data_path = QWEN2AUDIO_DATA_PATH
    embedding_dir = QWEN2AUDIO_EMBEDDING_DIR
    modality_key = QWEN2AUDIO_MODALITY_KEY

    def __init__(self, tokenizer, processor, config=None):
        super().__init__(QWEN2AUDIO_SFT_BLOCK_SIZE, config=config)
        self.tokenizer = tokenizer
        self.template = Qwen2AudioTemplate()

    def load_modal_embedding(self, sample_id: int):
        emb_dir = os.path.join(self.embedding_dir, str(sample_id))
        emb_path = os.path.join(emb_dir, "emb_best.pt")
        if not os.path.exists(emb_path):
            emb_path = os.path.join(emb_dir, "emb_last.pt")
        audio_emb = torch.load(emb_path, map_location="cpu", weights_only=True)
        results = load_json(os.path.join(emb_dir, "results.json"))
        audio_emb.requires_grad = False
        audio_output_lengths = torch.tensor([results["length"]], dtype=torch.int64)
        return audio_emb, audio_output_lengths

    def __getitem__(self, index: int):
        source, raw_sample = self.pick_sample(index)
        formatted = self.template.format_supervised_sample(raw_sample)
        input_ids = self.tokenizer.encode(formatted["text"], add_special_tokens=False)
        prompt_ids = self.tokenizer.encode(formatted["prompt"], add_special_tokens=False)
        labels = copy.deepcopy(input_ids)
        for i in range(len(prompt_ids)):
            labels[i] = IGNORE_INDEX
        if source == "modal":
            audio_emb, audio_output_lengths = self.load_modal_embedding(raw_sample["id"])
        else:
            audio_emb, audio_output_lengths = None, None
        return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids), "Audio_emb": audio_emb, "audio_output_lengths": audio_output_lengths}


class Qwen2AudioDPODataset(BaseInterleavedDataset):
    data_path = QWEN2AUDIO_DATA_PATH
    embedding_dir = QWEN2AUDIO_EMBEDDING_DIR
    modality_key = QWEN2AUDIO_MODALITY_KEY

    def __init__(self, tokenizer, processor, config=None):
        super().__init__(QWEN2AUDIO_DPO_BLOCK_SIZE, config=config)
        self.tokenizer = tokenizer
        self.template = Qwen2AudioTemplate()

    def load_modal_embedding(self, sample_id: int):
        emb_dir = os.path.join(self.embedding_dir, str(sample_id))
        emb_path = os.path.join(emb_dir, "emb_best.pt")
        if not os.path.exists(emb_path):
            emb_path = os.path.join(emb_dir, "emb_last.pt")
        audio_emb = torch.load(emb_path, map_location="cpu", weights_only=True)
        results = load_json(os.path.join(emb_dir, "results.json"))
        audio_emb.requires_grad = False
        audio_output_lengths = torch.tensor([results["length"]], dtype=torch.int64)
        return audio_emb, audio_output_lengths

    def __getitem__(self, index: int):
        source, raw_sample = self.pick_sample(index)
        formatted = self.template.format_preference_sample(raw_sample)
        chosen_input_ids = self.tokenizer.encode(formatted["chosen_text"], add_special_tokens=False)
        rejected_input_ids = self.tokenizer.encode(formatted["rejected_text"], add_special_tokens=False)
        chosen_prompt_ids = self.tokenizer.encode(formatted["chosen_prompt"], add_special_tokens=False)
        rejected_prompt_ids = self.tokenizer.encode(formatted["rejected_prompt"], add_special_tokens=False)
        chosen_labels = copy.deepcopy(chosen_input_ids)
        rejected_labels = copy.deepcopy(rejected_input_ids)
        for i in range(len(chosen_prompt_ids)):
            chosen_labels[i] = IGNORE_INDEX
        for i in range(len(rejected_prompt_ids)):
            rejected_labels[i] = IGNORE_INDEX
        if source == "modal":
            audio_emb, audio_output_lengths = self.load_modal_embedding(raw_sample["id"])
        else:
            audio_emb, audio_output_lengths = None, None
        return {"chosen_input_ids": chosen_input_ids, "chosen_labels": chosen_labels, "chosen_attention_mask": [1] * len(chosen_input_ids), "rejected_input_ids": rejected_input_ids, "rejected_labels": rejected_labels, "rejected_attention_mask": [1] * len(rejected_input_ids), "Audio_emb": audio_emb, "audio_output_lengths": audio_output_lengths}


@dataclass
class Qwen2VLSFTCollator(DataCollatorForSeq2Seq):
    processor: Any = None
    model: Any = None

    def __call__(self, samples: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        video_grid_thw = [sample["video_grid_thw"] for sample in samples]
        video_embs = [sample["Video_emb"] for sample in samples]
        stripped = []

        for sample in samples:
            sample = dict(sample)
            sample.pop("images", None)
            sample.pop("videos", None)
            sample.pop("video_grid_thw")
            sample.pop("Video_emb")
            stripped.append(sample)

        # A plain dict preserves optional embedding lists during device transfer.
        batch = dict(super().__call__(stripped))

        merged_video_grid = [grid for grid in video_grid_thw if grid is not None]
        merged_video_grid = torch.cat(merged_video_grid, dim=0) if merged_video_grid else None

        batch["Video_emb"] = video_embs
        batch["video_grid_thw"] = merged_video_grid
        return batch


@dataclass
class Qwen2VLDPOCollator(Qwen2VLSFTCollator):
    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        concatenated = []
        for key in ("chosen", "rejected"):
            for feature in features:
                concatenated.append(
                    {
                        "input_ids": feature[f"{key}_input_ids"],
                        "attention_mask": feature[f"{key}_attention_mask"],
                        "labels": feature[f"{key}_labels"],
                        "images": feature["images"],
                        "videos": feature["videos"],
                        "Video_emb": feature["Video_emb"],
                        "video_grid_thw": feature["video_grid_thw"],
                    }
                )
        return super().__call__(concatenated)


@dataclass
class LlavaSFTCollator(DataCollatorForSeq2Seq):
    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        features = [dict(feature) for feature in features]
        image_embs = [feature.pop("Image_emb") for feature in features]
        batch = dict(super().__call__(features))
        batch["Image_emb"] = image_embs
        return batch


@dataclass
class LlavaDPOCollator(DataCollatorForSeq2Seq):
    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        concatenated = []
        image_embs = []
        for key in ("chosen", "rejected"):
            for feature in features:
                concatenated.append({"input_ids": feature[f"{key}_input_ids"], "attention_mask": feature[f"{key}_attention_mask"], "labels": feature[f"{key}_labels"]})
                image_embs.append(feature["Image_emb"])
        batch = dict(super().__call__(concatenated))
        batch["Image_emb"] = image_embs
        return batch


@dataclass
class Qwen2AudioSFTCollator(DataCollatorForSeq2Seq):
    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        features = [dict(feature) for feature in features]
        audio_embs = [feature.pop("Audio_emb") for feature in features]
        audio_lengths = [feature.pop("audio_output_lengths") for feature in features]
        batch = dict(super().__call__(features))
        batch["Audio_emb"] = audio_embs
        batch["audio_output_lengths"] = audio_lengths
        return batch


@dataclass
class Qwen2AudioDPOCollator(DataCollatorForSeq2Seq):
    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        concatenated = []
        audio_embs = []
        audio_lengths = []
        for key in ("chosen", "rejected"):
            for feature in features:
                concatenated.append({"input_ids": feature[f"{key}_input_ids"], "attention_mask": feature[f"{key}_attention_mask"], "labels": feature[f"{key}_labels"]})
                audio_embs.append(feature["Audio_emb"])
                audio_lengths.append(feature["audio_output_lengths"])
        batch = dict(super().__call__(concatenated))
        batch["Audio_emb"] = audio_embs
        batch["audio_output_lengths"] = audio_lengths
        return batch
