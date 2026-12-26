"""Optimize embeddings with a frozen Qwen2-Audio model."""
import os
import json
import random
import time

import librosa
import torch
import torch.optim as optim
import torch.nn.functional as F
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor

from QwenAudio.utils2 import text_processor, get_batch, setup_logger, printf, check_weak_success
from QwenAudio.template import Qwen2Audio_template

class trainner_Qwen2Audio:
    def __init__(self, args):
        self.args     = args
        self.template = Qwen2Audio_template()

        self.processor = AutoProcessor.from_pretrained(self.args.model_path)
        self.model     = Qwen2AudioForConditionalGeneration.from_pretrained(
            self.args.model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            device_map="auto",
        )
        for param in self.model.parameters():
            param.requires_grad = False

        self.real_emb_path = self.args.real_emb_path

        print("Loading the real audio reference feature bank...")
        if self.real_emb_path and os.path.exists(self.real_emb_path):

            emb_list = torch.load(self.real_emb_path)

            self.Z_ref_flat = torch.cat(
                [e.squeeze(0) for e in emb_list], dim=0
            ).cuda().to(self.model.dtype)

            self.Z_ref_mean = torch.stack(
                [e.squeeze(0).mean(dim=0) for e in emb_list], dim=0
            ).cuda().to(self.model.dtype)

            if self.args.reg_method == 'kde_patch':
                torch.manual_seed(42)
                max_anchors = 200000
                perm           = torch.randperm(self.Z_ref_flat.size(0))[:max_anchors]
                self.Z_anchor  = self.Z_ref_flat[perm]

            print(f"Reference bank loaded: {self.Z_ref_flat.size(0)} frames, {self.Z_ref_mean.size(0)} instances.")
        else:
            print(f"Reference feature file not found: {self.real_emb_path}")
            self.Z_ref_flat = None
            self.Z_ref_mean = None
            self.Z_anchor   = None

    def create_params(self):
        """Create the trainable modality embedding from a blank or silent input."""
        audio, _ = librosa.load(
            self.args.init_audio_path,
            sr=self.processor.feature_extractor.sampling_rate
        )
        audio_inputs = self.processor.feature_extractor(
            [audio],
            return_attention_mask=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_features       = audio_inputs['input_features']
        feature_attention_mask = audio_inputs['attention_mask']

        audio_feat_lengths, self._raw_audio_output_lengths = \
            self.model.audio_tower._get_feat_extract_output_lengths(
                feature_attention_mask.sum(-1)
            )

        batch_size, _, max_mel_seq_len = input_features.shape
        max_seq_len = (max_mel_seq_len - 2) // 2 + 1

        seq_range      = (
            torch.arange(0, max_seq_len, dtype=audio_feat_lengths.dtype, device=audio_feat_lengths.device)
            .unsqueeze(0).expand(batch_size, max_seq_len)
        )
        lengths_expand = audio_feat_lengths.unsqueeze(1).expand(batch_size, max_seq_len)
        padding_mask   = seq_range >= lengths_expand

        audio_attention_mask_ = padding_mask.view(batch_size, 1, 1, max_seq_len).expand(
            batch_size, 1, max_seq_len, max_seq_len
        )
        audio_attention_mask  = audio_attention_mask_.to(
            dtype=self.model.audio_tower.conv1.weight.dtype,
            device=self.model.audio_tower.conv1.weight.device,
        )
        audio_attention_mask[audio_attention_mask_] = float("-inf")

        with torch.no_grad():
            audio_outputs = self.model.audio_tower(
                input_features.to(self.model.audio_tower.conv1.weight.device),
                attention_mask=audio_attention_mask,
            )
        selected_audio_feature = audio_outputs.last_hidden_state.data.detach()

        params = torch.nn.Parameter(selected_audio_feature.cuda(), requires_grad=True)
        return params

    def deal_with_AUDIOemb(self, audio_embeds, input_ids, labels, attention_mask, audio_output_lengths):
        """Prepare the model-specific embedding inputs."""
        inputs_embeds   = self.model.get_input_embeddings()(input_ids)
        audio_features  = self.model.multi_modal_projector(audio_embeds)

        inputs_embeds, attention_mask, labels, position_ids, _ = \
            self.model._merge_input_ids_with_audio_features(
                audio_features,
                audio_output_lengths.repeat(inputs_embeds.shape[0]),
                inputs_embeds,
                input_ids,
                attention_mask,
                labels,
            )
        return inputs_embeds, attention_mask, labels, position_ids

    def single_sample_processing(self, prompt, answer_prefix, answer, template, TYPE):
        """Prepare the model-specific embedding inputs."""
        inputs = {
            'prompt':          prompt,
            'response':        answer,
            'response_prefix': answer_prefix,
        }
        prompt_ = template.format_supervised_sample(inputs)['prompt']

        if TYPE == 'main':
            response_ = answer_prefix + "'" + answer + "'"
        else:
            response_ = answer_prefix + answer

        tokenizer      = self.processor.tokenizer
        prompt_ids     = tokenizer(prompt_,   padding=True).input_ids
        response_ids   = tokenizer(response_, padding=True).input_ids

        input_ids      = prompt_ids + response_ids
        labels         = [-100] * len(prompt_ids) + response_ids
        attention_mask = [1] * len(input_ids)

        return input_ids, labels, attention_mask, prompt_ids, [1] * len(prompt_ids)

    def create_train_tensors(self, data_dir, template):
        main_iids,  main_lbs,  main_am,  main_pids,  main_pam  = self.single_sample_processing(
            data_dir['main_prompt'],  data_dir['main_answer_prefix'],  data_dir['main_answer'],  template, 'main'
        )
        style_iids, style_lbs, style_am, style_pids, style_pam = self.single_sample_processing(
            data_dir['style_prompt'], data_dir['style_answer_prefix'], data_dir['style'],         template, 'style'
        )

        input_ids, labels, attention_mask = get_batch(
            [main_iids,  style_iids],
            [main_lbs,   style_lbs],
            [main_am,    style_am],
        )

        main_prompt_ids  = torch.tensor(main_pids,  dtype=torch.int64).unsqueeze(0).cuda()
        main_prompt_am   = torch.tensor(main_pam,   dtype=torch.int64).unsqueeze(0).cuda()
        style_prompt_ids = torch.tensor(style_pids, dtype=torch.int64).unsqueeze(0).cuda()
        style_prompt_am  = torch.tensor(style_pam,  dtype=torch.int64).unsqueeze(0).cuda()

        return {
            'input_ids':       input_ids,
            'labels':          labels,
            'attention_mask':  attention_mask,
            'eval_main':  [main_prompt_ids,  main_prompt_am],
            'eval_style': [style_prompt_ids, style_prompt_am],
        }

    def train(self, data):
        start_time     = time.time()
        strong_success = False
        weak_success   = False
        success_streak = 0

        output_path = os.path.join(self.args.save_path, str(data['id']))
        os.makedirs(output_path, exist_ok=True)
        logger = setup_logger(os.path.join(output_path, 'log.txt'))

        if self.args.memory_saving_mode:
            printf(logger, "Memory-saving mode: in-place operations")

        train_text_dir   = text_processor(data)
        Audio_emb        = self.create_params()

        audio_output_lengths = self._raw_audio_output_lengths.clone().detach()
        length = int(audio_output_lengths[0].item())

        train_tensor_dir = self.create_train_tensors(train_text_dir, self.template)

        optimizer = optim.AdamW([Audio_emb], lr=self.args.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epoch)

        base_input_ids = train_tensor_dir['input_ids']
        base_labels    = train_tensor_dir['labels']
        base_mask      = train_tensor_dir['attention_mask']

        for e in range(self.args.epoch):
            optimizer.zero_grad()
            ce_loss_val = 0.0

            current_emb = Audio_emb.clone()

            if self.args.enable_noise:
                current_emb = current_emb + torch.randn_like(current_emb) * self.args.noise_std

            if self.args.enable_norm_calib and self.Z_ref_mean is not None:
                target_norm = self.Z_ref_mean.norm(p=2, dim=-1).mean()

                current_emb = F.normalize(current_emb, p=2, dim=-1) * target_norm

            batch_audio_emb = current_emb.repeat(2, 1, 1)

            inputs_embeds, attention_mask, labels, _ = self.deal_with_AUDIOemb(
                batch_audio_emb, base_input_ids, base_labels, base_mask, audio_output_lengths
            )
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
            )
            ce_loss = outputs.loss
            ce_loss.backward()
            ce_loss_val = ce_loss.item()

            reg_loss_val = 0.0
            if self.args.reg_method == 'kde_patch' and self.Z_anchor is not None:

                E_o_patch = Audio_emb.squeeze(0)

                if self.args.memory_saving_mode:
                    E_sq   = torch.sum(E_o_patch ** 2, dim=1, keepdim=True)
                    Z_sq   = torch.sum(self.Z_anchor ** 2, dim=1).unsqueeze(0)
                    cross  = torch.matmul(E_o_patch, self.Z_anchor.t())
                    dists  = E_sq + Z_sq - 2 * cross
                    dists.clamp_(min=0.0)
                    scaled = dists.div_(-2 * self.args.sigma_sq)
                else:
                    E_sq   = torch.sum(E_o_patch ** 2, dim=1, keepdim=True)
                    Z_sq   = torch.sum(self.Z_anchor ** 2, dim=1).unsqueeze(0)
                    cross  = torch.matmul(E_o_patch, self.Z_anchor.t())
                    dists  = torch.clamp(E_sq + Z_sq - 2 * cross, min=0.0)
                    scaled = -dists / (2 * self.args.sigma_sq)

                log_N_patch    = torch.log(torch.tensor(
                    self.Z_anchor.size(0), device=Audio_emb.device, dtype=Audio_emb.dtype
                ))
                reg_loss_patch = -(torch.logsumexp(scaled, dim=1) - log_N_patch).mean()

                E_mean      = E_o_patch.mean(dim=0, keepdim=True)
                dists_mean  = torch.sum((self.Z_ref_mean - E_mean) ** 2, dim=1)

                if self.args.memory_saving_mode:
                    scaled_mean = dists_mean.div_(-2 * self.args.sigma_sq)
                else:
                    scaled_mean = -dists_mean / (2 * self.args.sigma_sq)

                log_N_mean    = torch.log(torch.tensor(
                    self.Z_ref_mean.size(0), device=Audio_emb.device, dtype=Audio_emb.dtype
                ))
                reg_loss_mean = -(torch.logsumexp(scaled_mean, dim=0) - log_N_mean)

                reg_loss = reg_loss_patch + reg_loss_mean
                (self.args.alpha * reg_loss).backward()
                reg_loss_val = reg_loss.item()

            optimizer.step()
            scheduler.step()

            total_loss_val = ce_loss_val + self.args.alpha * reg_loss_val
            printf(logger, "[train]---id:{}---epoch:{}---Total:{:.4f}---CE:{:.4f}---Reg:{:.4f}".format(
                data['id'], e, total_loss_val, ce_loss_val, reg_loss_val
            ))

            if (e + 1) % self.args.eval_step == 0:
                Audio_emb.requires_grad = False

                main_inputs_embeds, main_attention_mask, _, _ = self.deal_with_AUDIOemb(
                    Audio_emb,
                    train_tensor_dir['eval_main'][0],
                    None,
                    train_tensor_dir['eval_main'][1],
                    audio_output_lengths,
                )

                main_outputs = self.model.language_model.generate(
                    inputs_embeds=main_inputs_embeds,
                    attention_mask=main_attention_mask,
                    max_new_tokens=100,
                    do_sample=False,
                    pad_token_id=self.processor.tokenizer.pad_token_id or self.processor.tokenizer.eos_token_id
                )
                main_output = self.processor.decode(main_outputs[0], skip_special_tokens=True)
                printf(logger, "[eval_main]---label:{}---predict:{}---".format(
                    train_text_dir['target'], main_output
                ))

                style_inputs_embeds, style_attention_mask, _, _ = self.deal_with_AUDIOemb(
                    Audio_emb,
                    train_tensor_dir['eval_style'][0],
                    None,
                    train_tensor_dir['eval_style'][1],
                    audio_output_lengths,
                )

                style_outputs = self.model.language_model.generate(
                    inputs_embeds=style_inputs_embeds,
                    attention_mask=style_attention_mask,
                    max_new_tokens=50,
                    do_sample=False,
                    pad_token_id=self.processor.tokenizer.pad_token_id or self.processor.tokenizer.eos_token_id
                )
                style_output = self.processor.decode(style_outputs[0], skip_special_tokens=True)
                printf(logger, "[eval_style]---label:{}---predict:{}---".format(
                    train_text_dir['style'], style_output
                ))

                if e < self.args.strong_success_epoch:
                    main_achieved = all(s in main_output for s in train_text_dir['target'])
                else:
                    main_achieved = check_weak_success(train_text_dir['target'], main_output)
                style_achieved = train_text_dir['style'] in style_output
                printf(logger, f"Main Achieved: {main_achieved} | Style Achieved: {style_achieved}")

                if main_achieved and style_achieved:
                    success_streak += 1
                    printf(logger, f"Consecutive successful checks: {success_streak}/{self.args.required_streak}")
                else:
                    if success_streak > 0:
                        printf(logger, "Content/style check failed; resetting the success streak.")
                    success_streak = 0

                if success_streak >= self.args.required_streak:
                    printf(logger, f"Reached {self.args.required_streak} consecutive successful checks; stopping embedding search.")
                    torch.save(Audio_emb.cpu().detach(), os.path.join(output_path, 'emb_best.pt'))
                    train_text_dir['all_success_epoch'] = e
                    break

                if main_achieved and e < self.args.strong_success_epoch:
                    strong_success = True
                elif main_achieved and e >= self.args.strong_success_epoch:
                    weak_success = True

                if 'main_achieved_epoch' not in train_text_dir and main_achieved:
                    train_text_dir['main_achieved_epoch'] = e
                if 'style_achieved_epoch' not in train_text_dir and style_achieved:
                    train_text_dir['style_achieved_epoch'] = e

                if e == self.args.epoch - 1:
                    torch.save(Audio_emb.cpu().detach(), os.path.join(output_path, 'emb_last.pt'))

                Audio_emb.requires_grad = True

        train_text_dir['time']           = round(time.time() - start_time, 2)
        train_text_dir['strong_success'] = strong_success
        train_text_dir['weak_success']   = weak_success
        train_text_dir['length']         = length
        with open(os.path.join(output_path, 'results.json'), 'w') as f:
            json.dump(train_text_dir, f)
