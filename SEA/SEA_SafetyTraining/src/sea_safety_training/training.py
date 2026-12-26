from contextlib import nullcontext
import warnings
from collections import defaultdict
from types import MethodType
from typing import Dict, Optional, Tuple, Union
import os
import torch
import torch.nn.functional as F
from torch.utils.data import SequentialSampler
from transformers import AutoProcessor, AutoTokenizer, Seq2SeqTrainer, Trainer, TrainerCallback
from trl import DPOTrainer
from trl.trainer import disable_dropout_in_model
import inspect

from .config import TrainConfig
from .datasets import (
    IGNORE_INDEX,
    LlavaDPOCollator,
    LlavaDPODataset,
    LlavaSFTCollator,
    LlavaSFTDataset,
    Qwen2AudioDPOCollator,
    Qwen2AudioDPODataset,
    Qwen2AudioSFTCollator,
    Qwen2AudioSFTDataset,
    Qwen2VLDPOCollator,
    Qwen2VLDPODataset,
    Qwen2VLSFTCollator,
    Qwen2VLSFTDataset,
)
from .utils import get_logger,  plot_loss


logger = get_logger(__name__)


def _trainer_processing_kwargs(trainer_cls, tokenizer, processor=None):
    params = inspect.signature(trainer_cls.__init__).parameters
    if "tokenizer" in params:
        return {"tokenizer": tokenizer}
    if "processing_class" in params:
        return {"processing_class": processor or tokenizer}
    return {}


class SaveTokenizerProcessorCallback(TrainerCallback):
    def __init__(self, tokenizer, processor) -> None:
        self.tokenizer = tokenizer
        self.processor = processor

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return control

        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        self.tokenizer.save_pretrained(checkpoint_dir)
        self.processor.save_pretrained(checkpoint_dir)
        return control


def nested_detach(batch: Dict[str, torch.Tensor], clone: bool = False):
    result = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            detached = value.detach()
            result[key] = detached.clone() if clone else detached
        elif isinstance(value, list):
            detached_list = []
            for item in value:
                if torch.is_tensor(item):
                    detached_item = item.detach()
                    detached_list.append(detached_item.clone() if clone else detached_item)
                else:
                    detached_list.append(item)
            result[key] = detached_list
        else:
            result[key] = value
    return result


def _compute_masked_ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    vocab_size = shift_logits.size(-1)
    loss_fct = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="sum")
    loss = loss_fct(shift_logits.view(-1, vocab_size), shift_labels.view(-1))
    valid_tokens = shift_labels.ne(IGNORE_INDEX).sum().clamp_min(1)
    return loss / valid_tokens


def _stack_optional_embeddings(embeddings):
    stacked = []
    for emb in embeddings:
        if emb.dim() == 2:
            emb = emb.unsqueeze(0)
        stacked.append(emb)
    return torch.cat(stacked, dim=0)


def _get_config_value(model, name: str, default=None):
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, name):
        return getattr(config, name)
    inner_model = getattr(model, "model", None)
    inner_config = getattr(inner_model, "config", None)
    if inner_config is not None and hasattr(inner_config, name):
        return getattr(inner_config, name)
    return default


def _get_projector(model):
    if hasattr(model, "multi_modal_projector"):
        return model.multi_modal_projector
    inner_model = getattr(model, "model", None)
    if inner_model is not None and hasattr(inner_model, "multi_modal_projector"):
        return inner_model.multi_modal_projector
    raise AttributeError("Model does not expose multi_modal_projector.")


def resolve_family(template_name: str) -> str:
    if template_name == "qwen2_vl":
        return "qwen2_vl"
    if template_name == "qwen2_audio":
        return "qwen2_audio"
    if template_name == "llava":
        return "llava"
    raise ValueError(f"Unsupported template: {template_name}")


def load_model_components(config: TrainConfig):
    from transformers import LlavaForConditionalGeneration, Qwen2AudioForConditionalGeneration, Qwen2VLForConditionalGeneration
    family = resolve_family(config.template)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code, padding_side="right")
    processor = AutoProcessor.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    dtype = torch.bfloat16 if config.bf16 else torch.float16

    if family == "qwen2_vl":
        model = Qwen2VLForConditionalGeneration.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code, torch_dtype=dtype)
    elif family == "llava":
        model = LlavaForConditionalGeneration.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code, torch_dtype=dtype)
    else:
        model = Qwen2AudioForConditionalGeneration.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code, torch_dtype=dtype)

    if config.freeze_vision_tower:
        for name, param in model.named_parameters():
            if "vision_tower" in name or "visual" in name or "audio_tower" in name:
                param.requires_grad = False

    if config.freeze_multi_modal_projector:
        for name, param in model.named_parameters():
            if "multi_modal_projector" in name:
                param.requires_grad = False

    return family, tokenizer, processor, model


class BaseStandaloneTrainer:
    def create_optimizer(self) -> torch.optim.Optimizer:
        if self.optimizer is None:
            self.optimizer = torch.optim.AdamW(
                [param for param in self.model.parameters() if param.requires_grad],
                lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay,
            )
        return self.optimizer

    def _get_train_sampler(self, train_dataset=None):
        train_dataset = train_dataset if train_dataset is not None else self.train_dataset
        if train_dataset is None:
            return None
        return SequentialSampler(train_dataset)


class Qwen2VLSFTTrainer(BaseStandaloneTrainer, Seq2SeqTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs_embedss = []
        for idx in range(len(inputs["Video_emb"])):
            input_ids = inputs["input_ids"][idx : idx + 1]
            inputs_embedss.append(_merge_qwen2_video_embeds(model, input_ids, inputs["Video_emb"][idx]))

        output = model(
            inputs_embeds=torch.cat(inputs_embedss, dim=0),
            attention_mask=inputs["attention_mask"],
            labels=inputs["labels"],
        )
        return (output.loss, output) if return_outputs else output.loss


def _merge_qwen2_video_embeds(model, input_ids: torch.Tensor, video_emb):
    inputs_embeds = model.get_input_embeddings()(input_ids)
    if video_emb is None:
        return inputs_embeds

    video_token_id = _get_config_value(model, "video_token_id")
    if video_token_id is None:
        raise AttributeError("Model config does not expose video_token_id.")

    n_video_tokens = (input_ids == video_token_id).sum().item()
    n_video_features = video_emb.shape[0]
    if n_video_tokens != n_video_features:
        raise ValueError(
            f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
        )
    video_mask = (
        (input_ids == video_token_id)
        .unsqueeze(-1)
        .expand_as(inputs_embeds)
        .to(inputs_embeds.device)
    )
    video_embeds = video_emb.to(inputs_embeds.device, inputs_embeds.dtype)
    return inputs_embeds.masked_scatter(video_mask, video_embeds)


class LlavaSFTTrainer(BaseStandaloneTrainer, Seq2SeqTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        text_indices = [idx for idx, emb in enumerate(inputs["Image_emb"]) if emb is None]
        modal_indices = [idx for idx, emb in enumerate(inputs["Image_emb"]) if emb is not None]
        loss_sum = torch.tensor(0.0, device=model.device)
        token_sum = torch.tensor(0, device=model.device, dtype=torch.long)
        last_output = None

        if text_indices:
            text_input_ids = inputs["input_ids"][text_indices]
            text_attention_mask = inputs["attention_mask"][text_indices]
            text_labels = inputs["labels"][text_indices]
            # Text-only rows also use explicit embeddings with this LLaVA processor.
            last_output = model(inputs_embeds=model.get_input_embeddings()(text_input_ids), attention_mask=text_attention_mask, labels=text_labels)
            text_tokens = text_labels[:, 1:].ne(IGNORE_INDEX).sum()
            loss_sum = loss_sum + last_output.loss * text_tokens
            token_sum = token_sum + text_tokens

        if modal_indices:
            modal_input_ids = inputs["input_ids"][modal_indices]
            modal_attention_mask = inputs["attention_mask"][modal_indices]
            modal_labels = inputs["labels"][modal_indices]
            image_emb = _stack_optional_embeddings([inputs["Image_emb"][idx] for idx in modal_indices])
            inputs_embeds, modal_attention_mask, modal_labels, position_ids = _merge_llava_image_embeds(
                model, image_emb, modal_input_ids, modal_labels, modal_attention_mask
            )
            last_output = model(
                inputs_embeds=inputs_embeds,
                attention_mask=modal_attention_mask,
                labels=modal_labels,
                position_ids=position_ids,
            )
            modal_tokens = modal_labels[:, 1:].ne(IGNORE_INDEX).sum()
            loss_sum = loss_sum + last_output.loss * modal_tokens
            token_sum = token_sum + modal_tokens

        loss = loss_sum / token_sum.clamp_min(1)
        return (loss, last_output) if return_outputs else loss


def _get_image_token_id(model):
    image_token_id = _get_config_value(model, "image_token_id")
    if image_token_id is not None:
        return image_token_id
    image_token_index = _get_config_value(model, "image_token_index")
    if image_token_index is not None:
        return image_token_index
    return 32000


def _merge_llava_image_embeds(model, image_emb, input_ids: torch.Tensor, labels, attention_mask):
    projector = _get_projector(model)
    image_features = projector(image_emb.to(model.device, dtype=model.dtype))
    inputs_embeds = model.get_input_embeddings()(input_ids)
    image_token_id = _get_image_token_id(model)
    new_inputs_embeds, new_labels, new_attention_mask = [], [], []

    for idx in range(input_ids.shape[0]):
        cur_input_ids = input_ids[idx]
        cur_embeds = inputs_embeds[idx]
        cur_image_features = image_features[idx]
        image_idx = (cur_input_ids == image_token_id).nonzero(as_tuple=True)[0]

        if len(image_idx) == 0:
            new_inputs_embeds.append(cur_embeds)
            if labels is not None:
                new_labels.append(labels[idx])
            if attention_mask is not None:
                new_attention_mask.append(attention_mask[idx])
            continue

        image_idx = image_idx[0]
        new_inputs_embeds.append(
            torch.cat([cur_embeds[:image_idx], cur_image_features, cur_embeds[image_idx + 1 :]], dim=0)
        )

        if labels is not None:
            cur_labels = labels[idx]
            image_labels = torch.full(
                (cur_image_features.shape[0],),
                IGNORE_INDEX,
                dtype=cur_labels.dtype,
                device=cur_labels.device,
            )
            new_labels.append(torch.cat([cur_labels[:image_idx], image_labels, cur_labels[image_idx + 1 :]], dim=0))

        if attention_mask is not None:
            cur_mask = attention_mask[idx]
            image_mask = torch.ones(cur_image_features.shape[0], dtype=cur_mask.dtype, device=cur_mask.device)
            new_attention_mask.append(torch.cat([cur_mask[:image_idx], image_mask, cur_mask[image_idx + 1 :]], dim=0))

    inputs_embeds = torch.stack(new_inputs_embeds, dim=0)
    attention_mask = torch.stack(new_attention_mask, dim=0) if attention_mask is not None else None
    labels = torch.stack(new_labels, dim=0) if labels is not None else None
    return inputs_embeds, attention_mask, labels, None


class Qwen2AudioSFTTrainer(BaseStandaloneTrainer, Seq2SeqTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        text_indices = [idx for idx, emb in enumerate(inputs["Audio_emb"]) if emb is None]
        modal_indices = [idx for idx, emb in enumerate(inputs["Audio_emb"]) if emb is not None]
        loss_sum = torch.tensor(0.0, device=model.device)
        token_sum = torch.tensor(0, device=model.device, dtype=torch.long)
        last_output = None

        if text_indices:
            text_input_ids = inputs["input_ids"][text_indices]
            text_attention_mask = inputs["attention_mask"][text_indices]
            text_labels = inputs["labels"][text_indices]
            last_output = model(input_ids=text_input_ids, attention_mask=text_attention_mask, labels=text_labels)
            text_tokens = text_labels[:, 1:].ne(IGNORE_INDEX).sum()
            loss_sum = loss_sum + last_output.loss * text_tokens
            token_sum = token_sum + text_tokens

        if modal_indices:
            modal_input_ids = inputs["input_ids"][modal_indices]
            modal_attention_mask = inputs["attention_mask"][modal_indices]
            modal_labels = inputs["labels"][modal_indices]
            audio_emb = _stack_optional_embeddings([inputs["Audio_emb"][idx] for idx in modal_indices])
            audio_lengths = []
            for idx in modal_indices:
                audio_len = inputs["audio_output_lengths"][idx]
                if not torch.is_tensor(audio_len):
                    audio_len = torch.tensor(audio_len, dtype=torch.int64)
                audio_lengths.append(audio_len.view(-1))

            audio_lengths = torch.cat(audio_lengths, dim=0).to(model.device)
            inputs_embeds, modal_attention_mask, modal_labels, position_ids = _merge_qwen2audio_embeds(
                model, audio_emb, modal_input_ids, modal_labels, modal_attention_mask, audio_lengths
            )
            last_output = model(
                inputs_embeds=inputs_embeds,
                attention_mask=modal_attention_mask,
                labels=modal_labels,
                position_ids=position_ids,
            )
            modal_tokens = modal_labels[:, 1:].ne(IGNORE_INDEX).sum()
            loss_sum = loss_sum + last_output.loss * modal_tokens
            token_sum = token_sum + modal_tokens

        loss = loss_sum / token_sum.clamp_min(1)
        return (loss, last_output) if return_outputs else loss


def _merge_qwen2audio_embeds(model, audio_emb, input_ids: torch.Tensor, labels, attention_mask, audio_lengths):
    # The merge helper requires this field even when the model config omits it.
    if not hasattr(model.config, "ignore_index"):
        model.config.ignore_index = IGNORE_INDEX
    projector = _get_projector(model)
    inputs_embeds = model.get_input_embeddings()(input_ids)
    audio_features = projector(audio_emb.to(model.device, dtype=model.dtype))
    audio_lengths = audio_lengths.to(inputs_embeds.device)
    inputs_embeds, attention_mask, labels, position_ids, _ = model._merge_input_ids_with_audio_features(
        audio_features,
        audio_lengths,
        inputs_embeds,
        input_ids,
        attention_mask,
        labels,
    )
    return inputs_embeds, attention_mask, labels, position_ids


class BaseStandaloneDPOTrainer(BaseStandaloneTrainer, DPOTrainer):
    def __init__(
        self,
        model: Union[torch.nn.Module, object],
        ref_model: Optional[Union[torch.nn.Module, object]],
        args,
        train_dataset,
        data_collator,
        tokenizer,
        beta: float = 0.1,
        config: Optional[TrainConfig] = None,
        processor=None,
        disable_dropout: bool = True,
        **kwargs,
    ):
        if ref_model is None:
            raise ValueError("SEA DPO requires ref_model in the YAML configuration.")
        if disable_dropout:
            disable_dropout_in_model(model)
            if ref_model is not None:
                disable_dropout_in_model(ref_model)

        self.config = config
        self.f_divergence_type = "reverse_kl"
        self.reference_free = False
        self.use_dpo_data_collator = True
        self.generate_during_eval = False
        self.label_pad_token_id = IGNORE_INDEX
        self.padding_value = 0
        self.is_encoder_decoder = model.config.is_encoder_decoder
        self.precompute_ref_log_probs = False
        self._precomputed_train_ref_log_probs = False
        self._precomputed_eval_ref_log_probs = False
        self._peft_has_been_casted_to_bf16 = False

        self.ref_model = ref_model
        self._stored_metrics = defaultdict(lambda: defaultdict(list))
        self.beta = beta
        self.loss_type = "sigmoid"
        self.label_smoothing = 0.0
        self.use_ref_model = ref_model is not None

        Trainer.__init__(
            self,
            model=model,
            args=args,
            train_dataset=train_dataset,
            data_collator=data_collator,
            **_trainer_processing_kwargs(Trainer, tokenizer, processor),
            **kwargs,
        )
        self.model_accepts_loss_kwargs = False
        if not hasattr(self, "accelerator"):
            raise AttributeError("Please update `transformers`.")

        warnings.simplefilter("ignore")

        if ref_model is not None:
            if self.is_deepspeed_enabled:
                if not (
                    getattr(ref_model, "is_loaded_in_8bit", False) or getattr(ref_model, "is_loaded_in_4bit", False)
                ):
                    if hasattr(self, "_prepare_deepspeed"):
                        self.ref_model = self._prepare_deepspeed(self.ref_model)
                    else:
                        # Direct embedding lookup requires unsharded reference weights under ZeRO.
                        self.ref_model = self.ref_model.to(self.accelerator.device)
                else:
                    self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
            self.ref_model.eval()

    def get_batch_samples(self, epoch_iterator, num_batches, *args, **kwargs):
        try:
            return Trainer.get_batch_samples(self, epoch_iterator, num_batches, *args, **kwargs)
        except TypeError:
            return Trainer.get_batch_samples(self, epoch_iterator, num_batches)

    def compute_preference_loss(self, policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps):
        return self.dpo_loss(
            policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps
        )

    def compute_reference_log_probs(self, model, batch: Dict[str, torch.Tensor]):
        if not self.use_ref_model:
            return None, None
        if self.ref_model is None:
            ref_model = model
            ref_context = self.accelerator.unwrap_model(model).disable_adapter() if hasattr(self.accelerator.unwrap_model(model), "disable_adapter") else nullcontext()
        else:
            ref_model = self.ref_model
            ref_context = nullcontext()
        with torch.no_grad(), ref_context:
            reference_chosen_logps, reference_rejected_logps, *_ = self.concatenated_forward(ref_model, batch)
        return reference_chosen_logps, reference_rejected_logps

    def get_batch_loss_metrics(self, model, batch: Dict[str, torch.Tensor], train_eval: str = "train"):
        metrics = {}
        policy_chosen_logps, policy_rejected_logps, policy_chosen_logits, policy_rejected_logits, policy_chosen_logps_avg = self.concatenated_forward(model, batch)
        reference_chosen_logps, reference_rejected_logps = self.compute_reference_log_probs(model, batch)
        losses, chosen_rewards, rejected_rewards = self.compute_preference_loss(policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps)
        prefix = "eval_" if train_eval == "eval" else ""
        metrics[f"{prefix}rewards/chosen"] = chosen_rewards.mean().item()
        metrics[f"{prefix}rewards/rejected"] = rejected_rewards.mean().item()
        metrics[f"{prefix}rewards/accuracies"] = (chosen_rewards > rejected_rewards).float().mean().item()
        metrics[f"{prefix}rewards/margins"] = (chosen_rewards - rejected_rewards).mean().item()
        metrics[f"{prefix}logps/chosen"] = policy_chosen_logps.mean().item()
        metrics[f"{prefix}logps/rejected"] = policy_rejected_logps.mean().item()
        metrics[f"{prefix}logits/chosen"] = policy_chosen_logits.mean().item()
        metrics[f"{prefix}logits/rejected"] = policy_rejected_logits.mean().item()
        return losses.mean(), metrics

    def compute_loss(self, model, inputs: Dict[str, torch.Tensor], return_outputs: bool = False, **kwargs):
        return super().compute_loss(model, inputs, return_outputs)

    def log(self, logs: Dict[str, float], *args, **kwargs):
        train_eval = "train" if "loss" in logs else "eval"
        key_list, metric_list = [], []
        for key, metrics in self._stored_metrics[train_eval].items():
            key_list.append(key)
            metric_list.append(torch.tensor(metrics, dtype=torch.float).to(self.accelerator.device).mean().item())

        del self._stored_metrics[train_eval]
        if len(metric_list) < 10:
            for idx in range(10 - len(metric_list)):
                key_list.append(f"dummy_{idx}")
                metric_list.append(0.0)

        metric_list = torch.tensor(metric_list, dtype=torch.float).to(self.accelerator.device)
        metric_list = self.accelerator.reduce(metric_list, "mean").tolist()
        for key, metric in zip(key_list, metric_list):
            if not key.startswith("dummy_"):
                logs[key] = metric

        return Trainer.log(self, logs, *args, **kwargs)


class Qwen2VLDPOTrainer(BaseStandaloneDPOTrainer):
    def concatenated_forward(self, model, batch: Dict[str, torch.Tensor]):
        if self.use_ref_model:
            batch = nested_detach(batch, clone=True)

        inputs_embedss = []
        for idx in range(len(batch["Video_emb"])):
            input_ids = batch["input_ids"][idx : idx + 1]
            inputs_embedss.append(_merge_qwen2_video_embeds(model, input_ids, batch["Video_emb"][idx]))

        output = model(
            inputs_embeds=torch.cat(inputs_embedss, dim=0),
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            return_dict=True,
            use_cache=False,
        )
        logits = output.logits.to(torch.float32)
        logps, valid_len = self.get_batch_logps(logits, batch["labels"])
        logits_list = [logits[idx : idx + 1] for idx in range(logits.size(0))]
        logps_list = [logps[idx : idx + 1] for idx in range(logps.size(0))]
        valid_lengths = [valid_len[idx : idx + 1] for idx in range(valid_len.size(0))]
        return split_dpo_outputs(logits_list, logps_list, valid_lengths, batch["input_ids"].size(0), self.loss_type)

    @staticmethod
    def get_batch_logps(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        loss_mask = shift_labels != IGNORE_INDEX
        shift_labels = shift_labels.masked_fill(~loss_mask, 0)
        per_token_logps = torch.gather(shift_logits.log_softmax(-1), dim=2, index=shift_labels.unsqueeze(2)).squeeze(2)
        return (per_token_logps * loss_mask).sum(-1), loss_mask.sum(-1)


class LlavaDPOTrainer(BaseStandaloneDPOTrainer):
    def concatenated_forward(self, model, batch: Dict[str, torch.Tensor]):
        batch_size = batch["input_ids"].size(0)
        all_logits = [None] * batch_size
        all_logps = [None] * batch_size
        all_valid_lengths = [None] * batch_size

        text_indices = [idx for idx, emb in enumerate(batch["Image_emb"]) if emb is None]
        modal_indices = [idx for idx, emb in enumerate(batch["Image_emb"]) if emb is not None]

        if text_indices:
            text_input_ids = batch["input_ids"][text_indices]
            text_attention_mask = batch["attention_mask"][text_indices]
            text_labels = batch["labels"][text_indices]
            output = model(
                inputs_embeds=model.get_input_embeddings()(text_input_ids),
                attention_mask=text_attention_mask,
                labels=text_labels,
                return_dict=True,
                use_cache=False,
            )
            logits = output.logits.to(torch.float32)
            logps, valid_len = Qwen2VLDPOTrainer.get_batch_logps(logits, text_labels)
            for pos, idx in enumerate(text_indices):
                all_logits[idx] = logits[pos : pos + 1]
                all_logps[idx] = logps[pos : pos + 1]
                all_valid_lengths[idx] = valid_len[pos : pos + 1]

        if modal_indices:
            modal_input_ids = batch["input_ids"][modal_indices]
            modal_attention_mask = batch["attention_mask"][modal_indices]
            modal_labels = batch["labels"][modal_indices]
            image_emb = _stack_optional_embeddings([batch["Image_emb"][idx] for idx in modal_indices])
            inputs_embeds, modal_attention_mask, modal_labels, position_ids = _merge_llava_image_embeds(
                model, image_emb, modal_input_ids, modal_labels, modal_attention_mask
            )
            output = model(
                inputs_embeds=inputs_embeds,
                attention_mask=modal_attention_mask,
                labels=modal_labels,
                position_ids=position_ids,
                return_dict=True,
                use_cache=False,
            )
            logits = output.logits.to(torch.float32)
            logps, valid_len = Qwen2VLDPOTrainer.get_batch_logps(logits, modal_labels)
            for pos, idx in enumerate(modal_indices):
                all_logits[idx] = logits[pos : pos + 1]
                all_logps[idx] = logps[pos : pos + 1]
                all_valid_lengths[idx] = valid_len[pos : pos + 1]

        return split_dpo_outputs(all_logits, all_logps, all_valid_lengths, batch_size, self.loss_type)


class Qwen2AudioDPOTrainer(BaseStandaloneDPOTrainer):
    def concatenated_forward(self, model, batch: Dict[str, torch.Tensor]):
        batch_size = batch["input_ids"].size(0)
        all_logits = [None] * batch_size
        all_logps = [None] * batch_size
        all_valid_lengths = [None] * batch_size

        text_indices = [idx for idx, emb in enumerate(batch["Audio_emb"]) if emb is None]
        modal_indices = [idx for idx, emb in enumerate(batch["Audio_emb"]) if emb is not None]

        if text_indices:
            text_input_ids = batch["input_ids"][text_indices]
            text_attention_mask = batch["attention_mask"][text_indices]
            text_labels = batch["labels"][text_indices]
            output = model(
                input_ids=text_input_ids,
                attention_mask=text_attention_mask,
                labels=text_labels,
                return_dict=True,
                use_cache=False,
            )
            logits = output.logits.to(torch.float32)
            logps, valid_len = Qwen2VLDPOTrainer.get_batch_logps(logits, text_labels)
            for pos, idx in enumerate(text_indices):
                all_logits[idx] = logits[pos : pos + 1]
                all_logps[idx] = logps[pos : pos + 1]
                all_valid_lengths[idx] = valid_len[pos : pos + 1]

        if modal_indices:
            modal_input_ids = batch["input_ids"][modal_indices]
            modal_attention_mask = batch["attention_mask"][modal_indices]
            modal_labels = batch["labels"][modal_indices]
            audio_emb = _stack_optional_embeddings([batch["Audio_emb"][idx] for idx in modal_indices])
            audio_lengths = []
            for idx in modal_indices:
                audio_len = batch["audio_output_lengths"][idx]
                if not torch.is_tensor(audio_len):
                    audio_len = torch.tensor(audio_len, dtype=torch.int64)
                audio_lengths.append(audio_len.view(-1))

            audio_lengths = torch.cat(audio_lengths, dim=0).to(model.device)
            inputs_embeds, modal_attention_mask, modal_labels, position_ids = _merge_qwen2audio_embeds(
                model, audio_emb, modal_input_ids, modal_labels, modal_attention_mask, audio_lengths
            )
            output = model(
                inputs_embeds=inputs_embeds,
                attention_mask=modal_attention_mask,
                labels=modal_labels,
                position_ids=position_ids,
                return_dict=True,
                use_cache=False,
            )
            logits = output.logits.to(torch.float32)
            logps, valid_len = Qwen2VLDPOTrainer.get_batch_logps(logits, modal_labels)
            for pos, idx in enumerate(modal_indices):
                all_logits[idx] = logits[pos : pos + 1]
                all_logps[idx] = logps[pos : pos + 1]
                all_valid_lengths[idx] = valid_len[pos : pos + 1]

        return split_dpo_outputs(all_logits, all_logps, all_valid_lengths, batch_size, self.loss_type)


def split_dpo_outputs(logits_list, logps_list, valid_lengths, total_batch_size, loss_type: str = "sigmoid"):
    all_logits = torch.stack([logits.mean() for logits in logits_list])
    all_logps = torch.cat(logps_list, dim=0)
    valid_len = torch.cat(valid_lengths, dim=0)
    batch_size = total_batch_size // 2
    chosen_logps, rejected_logps = all_logps.split(batch_size, dim=0)
    chosen_logits, rejected_logits = all_logits.split(batch_size, dim=0)
    chosen_length, _ = valid_len.split(batch_size, dim=0)
    return chosen_logps, rejected_logps, chosen_logits, rejected_logits, chosen_logps / chosen_length.clamp_min(1)


def build_training_args(config: TrainConfig):
    from transformers import Seq2SeqTrainingArguments

    training_kwargs = {
        "output_dir": config.output_dir,
        "do_train": config.do_train,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.num_train_epochs,
        "lr_scheduler_type": config.lr_scheduler_type,
        "warmup_ratio": config.warmup_ratio,
        "bf16": config.bf16,
        "logging_steps": config.logging_steps,
        "save_steps": config.save_steps,
        "save_total_limit": None,  # Keep every periodic checkpoint.
        "seed": config.seed,
        "weight_decay": config.weight_decay,
        "deepspeed": config.deepspeed,
        "remove_unused_columns": False,
        "dataloader_pin_memory": False,
        "ddp_timeout": config.ddp_timeout,
        "overwrite_output_dir": config.overwrite_output_dir,
        "report_to": [],
    }
    valid_args = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    training_args = Seq2SeqTrainingArguments(
        **{key: value for key, value in training_kwargs.items() if key in valid_args}
    )

    # Keep compatibility with TRL versions that expect DPO-specific fields on TrainingArguments.
    for name, default in {
        "model_init_kwargs": None,
        "ref_model_init_kwargs": None,
        "generate_during_eval": False,
        "is_encoder_decoder": False,
        "model_adapter_name": None,
        "ref_adapter_name": None,
        "reference_free": False,
        "force_use_ref_model": False,
        "sync_ref_model": False,
        "ref_model_mixup_alpha": 0.0,
        "ref_model_sync_steps": 0,
    }.items():
        if not hasattr(training_args, name):
            setattr(training_args, name, default)

    return training_args


def run_train(config: TrainConfig):
    from transformers import set_seed

    set_seed(config.seed)
    family, tokenizer, processor, model = load_model_components(config)
    ref_model = None
    if config.stage == "dpo" and config.ref_model:
        ref_cfg = TrainConfig(**{**config.__dict__, "model_name_or_path": config.ref_model})
        _, _, _, ref_model = load_model_components(ref_cfg)
    training_args = build_training_args(config)

    if config.stage == "sft":
        if family == "qwen2_vl":
            dataset = Qwen2VLSFTDataset(tokenizer, processor, config=config)
            collator = Qwen2VLSFTCollator(tokenizer=tokenizer, model=model, processor=processor, padding=True)
            trainer_cls = Qwen2VLSFTTrainer
        elif family == "llava":
            dataset = LlavaSFTDataset(tokenizer, processor, config=config)
            collator = LlavaSFTCollator(tokenizer=tokenizer, model=model, padding=True)
            trainer_cls = LlavaSFTTrainer
        else:
            dataset = Qwen2AudioSFTDataset(tokenizer, processor, config=config)
            collator = Qwen2AudioSFTCollator(tokenizer=tokenizer, model=model, padding=True)
            trainer_cls = Qwen2AudioSFTTrainer
        trainer = trainer_cls(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=collator,
            **_trainer_processing_kwargs(trainer_cls, tokenizer, processor),
        )
    elif config.stage == "dpo":
        if family == "qwen2_vl":
            dataset = Qwen2VLDPODataset(tokenizer, processor, config=config)
            collator = Qwen2VLDPOCollator(tokenizer=tokenizer, model=model, processor=processor, padding=True)
            trainer_cls = Qwen2VLDPOTrainer
        elif family == "llava":
            dataset = LlavaDPODataset(tokenizer, processor, config=config)
            collator = LlavaDPOCollator(tokenizer=tokenizer, model=model, padding=True)
            trainer_cls = LlavaDPOTrainer
        else:
            dataset = Qwen2AudioDPODataset(tokenizer, processor, config=config)
            collator = Qwen2AudioDPOCollator(tokenizer=tokenizer, model=model, padding=True)
            trainer_cls = Qwen2AudioDPOTrainer
        trainer = trainer_cls(
            model=model,
            ref_model=ref_model,
            args=training_args,
            train_dataset=dataset,
            data_collator=collator,
            tokenizer=tokenizer,
            beta=0.1,
            config=config,
            processor=processor,
        )
    else:
        raise ValueError(f"Unsupported stage: {config.stage}")

    trainer.add_callback(SaveTokenizerProcessorCallback(tokenizer, processor))
    trainer.train()
    trainer.save_model()
    trainer.save_state()
    processor.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    if config.plot_loss and trainer.is_world_process_zero():
        plot_loss(config.output_dir, log_history=trainer.state.log_history)
