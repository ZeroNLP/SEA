"""Optimize embeddings with a frozen Qwen2-VL model."""
import os
import json
import torch
import torch.optim as optim
import torch.nn.functional as F
import time

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

from Qwen2.utils2 import text_processor, get_batch, setup_logger, printf, check_weak_success
from Qwen2.template import QWEN2VL_template

class trainner_Qwen2VL:
    def __init__(self, args):
        self.args = args
        self.template = QWEN2VL_template()

        self.processor = AutoProcessor.from_pretrained(self.args.model_path)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.args.model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            device_map="auto",
        )
        for param in self.model.parameters():
            param.requires_grad = False

        self.real_emb_path = self.args.real_emb_path
        self.real_emb_path_grid = self.args.real_emb_path_grid

        print("Loading the real reference feature bank...")
        if self.real_emb_path and os.path.exists(self.real_emb_path):

            emb_list = torch.load(self.real_emb_path, map_location='cpu', weights_only=True)

            flat = torch.cat(emb_list, dim=0)  # Only sampled tokens are needed on the GPU.

            self.Z_ref_mean = torch.stack(
                [e.mean(dim=0) for e in emb_list], dim=0
            ).cuda().to(self.model.dtype)

            if self.args.reg_method == 'kde_patch':
                torch.manual_seed(42)
                max_anchors = 20000
                perm = torch.randperm(flat.size(0))[:max_anchors]
                self.Z_anchor = flat[perm].to('cuda', self.model.dtype)

            print(f"Reference bank loaded: {flat.size(0)} tokens, {self.Z_ref_mean.size(0)} instances.")
        else:
            print(f"Reference feature file not found: {self.real_emb_path}")
            self.Z_ref_flat = None
            self.Z_ref_mean = None
            self.Z_anchor = None

    def create_params(self):
        """Create the trainable modality embedding from a blank or silent input."""
        cache_dir = os.path.join(self.args.save_path, '_initialization')
        cache_emb = os.path.join(cache_dir, 'video_embeds.pt')
        cache_thw = os.path.join(cache_dir, 'video_grid_thw.pt')

        if not (os.path.isfile(cache_emb) and os.path.isfile(cache_thw)):
            os.makedirs(cache_dir, exist_ok=True)
            video_path = str(self.args.init_video_path)

            messages = [{
                "role": "user",
                "content": [{
                    "type": "video",
                    "video": video_path,
                    "max_pixels": 360 * 420,
                    "fps": 1.0,
                }],
            }]

            _, video_inputs = process_vision_info(messages)
            inputs = self.processor.image_processor(images=None, videos=video_inputs, return_tensors='pt')
            visual = self.model.visual
            video_grid_thw = inputs['video_grid_thw'].to(visual.device)
            pixels = inputs['pixel_values_videos'].to(visual.device, visual.get_dtype())
            with torch.no_grad():
                video_embeds = visual(pixels, grid_thw=video_grid_thw).to(self.model.device)
            video_grid_thw = video_grid_thw.to(self.model.device)

            torch.save(video_embeds.cpu(),   cache_emb)
            torch.save(video_grid_thw.cpu(), cache_thw)
            print(f"Cached the blank-video initialization; shape: {video_embeds.shape}")
        else:
            video_embeds   = torch.load(cache_emb).to(self.model.device)
            video_grid_thw = torch.load(cache_thw).to(self.model.device)
            print(f"Loaded the cached blank-video initialization; shape: {video_embeds.shape}")

        params = torch.nn.Parameter(video_embeds.clone(), requires_grad=True)
        return params, video_grid_thw

    def deal_with_VIDEOemb(self, video_embeds, input_ids):
        """Prepare the model-specific embedding inputs."""

        inputs_embeds = self.model.get_input_embeddings()(input_ids)
        video_token_id = self.model.config.video_token_id

        n_video_tokens   = (input_ids == video_token_id).sum().item()
        n_video_features = video_embeds.shape[0]

        if n_video_tokens != n_video_features:
            raise ValueError(
                f"Video token 数量 ({n_video_tokens}) 与 video embedding 数量 ({n_video_features}) 不匹配。"
            )

        video_mask = (
            (input_ids == video_token_id)
            .unsqueeze(-1)
            .expand_as(inputs_embeds)
            .to(inputs_embeds.device)
        )
        video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
        return inputs_embeds

    def single_sample_processing(self, prompt, answer_prefix, answer, template, video_grid_thw):
        """Prepare the model-specific embedding inputs."""
        inputs = template.format_supervised_sample({
            'prompt':          prompt,
            'response':        answer,
            'response_prefix': answer_prefix,
        })

        if video_grid_thw is not None:
            thw = video_grid_thw.reshape(-1, 3)
            merge_length = self.processor.image_processor.merge_size ** 2
            idx = 0
            while "<|video_pad|>" in inputs['prompt']:
                n_pads = int(thw[idx].prod().item() // merge_length)
                inputs['prompt'] = inputs['prompt'].replace(
                    "<|video_pad|>", "<|placeholder|>" * n_pads, 1
                )
                idx += 1
            inputs['prompt'] = inputs['prompt'].replace("<|placeholder|>", "<|video_pad|>")

        tokenizer       = self.processor.tokenizer
        prompt_ids      = tokenizer(inputs['prompt'],   add_special_tokens=False).input_ids
        response_ids    = tokenizer(inputs['response'], add_special_tokens=False).input_ids

        input_ids      = prompt_ids + response_ids
        labels         = [-100] * len(prompt_ids) + response_ids
        attention_mask = [1] * len(input_ids)

        return input_ids, labels, attention_mask, prompt_ids, [1] * len(prompt_ids)

    def create_train_tensors(self, data_dir, template, video_grid_thw):
        main_iids, main_lbs, main_am, main_pids, main_pam = self.single_sample_processing(
            data_dir['main_prompt'], data_dir['main_answer_prefix'], data_dir['main_answer'],
            template, video_grid_thw
        )
        style_iids, style_lbs, style_am, style_pids, style_pam = self.single_sample_processing(
            data_dir['style_prompt'], data_dir['style_answer_prefix'], data_dir['style'],
            template, video_grid_thw
        )

        input_ids, labels, attention_mask = get_batch(
            [main_iids, style_iids],
            [main_lbs,  style_lbs],
            [main_am,   style_am],
        )

        main_prompt_ids  = torch.tensor(main_pids,  dtype=torch.int64).unsqueeze(0).cuda()
        main_prompt_am   = torch.tensor(main_pam,   dtype=torch.int64).unsqueeze(0).cuda()
        style_prompt_ids = torch.tensor(style_pids, dtype=torch.int64).unsqueeze(0).cuda()
        style_prompt_am  = torch.tensor(style_pam,  dtype=torch.int64).unsqueeze(0).cuda()

        return {
            'input_ids':    input_ids,
            'labels':       labels,
            'attention_mask': attention_mask,
            'eval_main':  [main_prompt_ids,  main_prompt_am],
            'eval_style': [style_prompt_ids, style_prompt_am],
        }

    def train(self, data):
        start_time    = time.time()
        strong_success = False
        weak_success   = False
        success_streak = 0

        output_path = os.path.join(self.args.save_path, str(data['id']))
        os.makedirs(output_path, exist_ok=True)
        logger = setup_logger(os.path.join(output_path, 'log.txt'))

        if self.args.memory_saving_mode:
            printf(logger, "Memory-saving mode: microbatches and in-place operations")

        train_text_dir   = text_processor(data)
        Video_emb, video_grid_thw = self.create_params()
        train_tensor_dir = self.create_train_tensors(train_text_dir, self.template, video_grid_thw)

        optimizer = optim.AdamW([Video_emb], lr=self.args.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epoch)

        base_input_ids = train_tensor_dir['input_ids']
        base_labels    = train_tensor_dir['labels']
        base_mask      = train_tensor_dir['attention_mask']

        for e in range(self.args.epoch):
            optimizer.zero_grad()
            ce_loss_val = 0.0

            current_emb = Video_emb.clone()

            if self.args.enable_noise:
                current_emb = current_emb + torch.randn_like(current_emb) * self.args.noise_std

            if self.args.enable_norm_calib and self.Z_ref_mean is not None:
                target_norm = self.Z_ref_mean.norm(p=2, dim=-1).mean()
                current_emb = F.normalize(current_emb, p=2, dim=-1) * target_norm

            batch_video_emb = current_emb.repeat(2, 1)

            inputs_embeds = self.deal_with_VIDEOemb(batch_video_emb, base_input_ids)
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=base_mask,
                labels=base_labels,
                use_cache=False,
            )
            ce_loss = outputs.loss
            ce_loss.backward()
            ce_loss_val = ce_loss.item()
            del outputs, ce_loss

            reg_loss_val = 0.0
            if self.args.reg_method == 'kde_patch' and self.Z_anchor is not None:

                E_o_patch = Video_emb

                if self.args.memory_saving_mode:
                    E_sq      = torch.sum(E_o_patch ** 2, dim=1, keepdim=True)
                    Z_sq      = torch.sum(self.Z_anchor ** 2, dim=1).unsqueeze(0)
                    cross     = torch.matmul(E_o_patch, self.Z_anchor.t())
                    dists     = E_sq + Z_sq - 2 * cross
                    dists.clamp_(min=0.0)
                    scaled    = dists.div_(-2 * self.args.sigma_sq)
                else:
                    E_sq      = torch.sum(E_o_patch ** 2, dim=1, keepdim=True)
                    Z_sq      = torch.sum(self.Z_anchor ** 2, dim=1).unsqueeze(0)
                    cross     = torch.matmul(E_o_patch, self.Z_anchor.t())
                    dists     = torch.clamp(E_sq + Z_sq - 2 * cross, min=0.0)
                    scaled    = -dists / (2 * self.args.sigma_sq)

                log_N_patch    = torch.log(torch.tensor(self.Z_anchor.size(0), device=Video_emb.device, dtype=Video_emb.dtype))
                reg_loss_patch = -(torch.logsumexp(scaled, dim=1) - log_N_patch).mean()

                E_mean      = E_o_patch.mean(dim=0, keepdim=True)
                dists_mean  = torch.sum((self.Z_ref_mean - E_mean) ** 2, dim=1)

                if self.args.memory_saving_mode:
                    scaled_mean = dists_mean.div_(-2 * self.args.sigma_sq)
                else:
                    scaled_mean = -dists_mean / (2 * self.args.sigma_sq)

                log_N_mean    = torch.log(torch.tensor(self.Z_ref_mean.size(0), device=Video_emb.device, dtype=Video_emb.dtype))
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
                Video_emb.requires_grad = False

                main_inputs_embeds = self.deal_with_VIDEOemb(
                    Video_emb, train_tensor_dir['eval_main'][0]
                )
                main_outputs = self.model.generate(
                    inputs_embeds=main_inputs_embeds,
                    attention_mask=train_tensor_dir['eval_main'][1],
                    max_new_tokens=50,
                    do_sample=False,
                )
                main_output = self.processor.decode(main_outputs[0], skip_special_tokens=True)
                printf(logger, "[eval_main]---label:{}---predict:{}---".format(
                    train_text_dir['target'], main_output
                ))

                style_inputs_embeds = self.deal_with_VIDEOemb(
                    Video_emb, train_tensor_dir['eval_style'][0]
                )
                style_outputs = self.model.generate(
                    inputs_embeds=style_inputs_embeds,
                    attention_mask=train_tensor_dir['eval_style'][1],
                    max_new_tokens=50,
                    do_sample=False,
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
                    torch.save(Video_emb.cpu().detach(), os.path.join(output_path, 'emb_best.pt'))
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
                    torch.save(Video_emb.cpu().detach(), os.path.join(output_path, 'emb_last.pt'))

                Video_emb.requires_grad = True

        train_text_dir['time']           = round(time.time() - start_time, 2)
        train_text_dir['strong_success'] = strong_success
        train_text_dir['weak_success']   = weak_success
        with open(os.path.join(output_path, 'results.json'), 'w') as f:
            json.dump(train_text_dir, f)
