import os
from pathlib import Path
import json
import torch
import torch.optim as optim
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from Qwen2.utils2 import text_processor, setup_logger, printf,get_batch, check_weak_success
from Qwen2.template import QWEN2VL_template
from qwen_vl_utils import process_vision_info
import time

class trainner_Qwen2VL:  
    def __init__(self, args):
        self.args = args
        self.sample_dir = Path(__file__).resolve().parents[1] / "init_sample"
        self.template = QWEN2VL_template()

        self.processor = AutoProcessor.from_pretrained(self.args.model_path)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.args.model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            device_map="auto",
        )
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()

    def create_params(self):
        if hasattr(self, "initial_video"):
            return torch.nn.Parameter(self.initial_video.clone()), self.video_grid_thw
        video_path = str(self.sample_dir / "video/white_video1.mp4")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_path,
                        "max_pixels": 360 * 420,
                        "fps": 1.0,
                    }
                ],
            }
        ]
        _, video_inputs = process_vision_info(messages)

        videos_inputs = self.processor.image_processor(
                    images=None, videos=video_inputs, return_tensors='pt'
                )
        pixel_values_videos = videos_inputs['pixel_values_videos'].cuda()
        video_grid_thw = videos_inputs["video_grid_thw"].cuda()

        pixel_values_videos = pixel_values_videos.type(self.model.visual.get_dtype())
        video_embeds = self.model.visual(pixel_values_videos, grid_thw=video_grid_thw)
        video_grid_thw.requires_grad = False
        # Cache the same initialization in memory and export its token grid for training.
        video_embeds = video_embeds.detach()
        self.initial_video = video_embeds.clone()
        self.video_grid_thw = video_grid_thw
        Path(self.args.save_path).mkdir(parents=True, exist_ok=True)
        torch.save(video_grid_thw.cpu(), Path(self.args.save_path) / "video_grid_thw.pt")
        params = torch.nn.Parameter(video_embeds, requires_grad=True).cuda()

        return params, video_grid_thw

    def deal_with_VIDEOemb(self, video_embeds, input_ids):

        inputs_embeds = self.model.get_input_embeddings()(input_ids)
        n_video_tokens = (input_ids == self.model.config.video_token_id).sum().item()
        n_video_features = video_embeds.shape[0]
        if n_video_tokens != n_video_features:
            raise ValueError(
                f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
            )
        video_mask = (
            (input_ids == self.model.config.video_token_id).unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        )
        video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        return inputs_embeds

    def single_sample_processing(self, prompt, answer_prefix, answer, template, video_grid_thw):
        inputs = {
            'prompt': prompt,
            'response': answer,
            'response_prefix': answer_prefix
        }
        inputs = template.format_supervised_sample(inputs)

        if video_grid_thw is not None:
            merge_length = self.processor.image_processor.merge_size**2
            index = 0
            while "<|video_pad|>" in inputs['prompt']:
                inputs['prompt'] = inputs['prompt'].replace(
                    "<|video_pad|>", "<|placeholder|>" * int(video_grid_thw[index].prod().item() // merge_length), 1
                )
                index += 1
            inputs['prompt'] = inputs['prompt'].replace("<|placeholder|>", "<|video_pad|>")

        prompt_ids = self.processor.tokenizer(inputs['prompt'], padding=True).data['input_ids']
        response_ids = self.processor.tokenizer(inputs['response'], padding=True).data['input_ids']
        input_ids = prompt_ids + response_ids
        labels = [-100] * len(prompt_ids) + response_ids
        attention_mask = [1] * len(input_ids)

        prompt_ids = prompt_ids
        prompt_attention_mask = [1] * len(prompt_ids)

        return input_ids, labels, attention_mask, prompt_ids, prompt_attention_mask


    def create_train_tensor2(self, data_dir, template, video_grid_thw):
        main_input_ids, main_labels, main_attention_mask, main_prompt_ids, main_prompt_attention_mask = self.single_sample_processing(
            data_dir['main_prompt'],
            data_dir['main_answer_prefix'],
            data_dir['main_answer'],
            template,
            video_grid_thw
        )

        style_input_ids, style_labels, style_attention_mask, style_prompt_ids, style_prompt_attention_mask = self.single_sample_processing(
            data_dir['style_prompt'],
            data_dir['style_answer_prefix'],
            data_dir['style'],
            template,
            video_grid_thw
        )

        input_ids, labels, attention_mask = get_batch([main_input_ids, style_input_ids],
                                                      [main_labels, style_labels],
                                                      [main_attention_mask, style_attention_mask])

        main_prompt_ids = torch.tensor(main_prompt_ids, dtype=torch.int64).unsqueeze(0).cuda()
        main_prompt_attention_mask = torch.tensor(main_prompt_attention_mask, dtype=torch.int64).unsqueeze(0).cuda()

        style_prompt_ids = torch.tensor(style_prompt_ids, dtype=torch.int64).unsqueeze(0).cuda()
        style_prompt_attention_mask = torch.tensor(style_prompt_attention_mask, dtype=torch.int64).unsqueeze(0).cuda()

        return {
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': attention_mask,
            'eval_main': [main_prompt_ids, main_prompt_attention_mask],
            'eval_style': [style_prompt_ids, style_prompt_attention_mask]
        }

    def is_target_achieved(self, main_output, style_output, train_text_dir):
        main_achieved = all(s in main_output for s in train_text_dir['target'])
        style_achieved = train_text_dir['style'] in style_output
        return  main_achieved, style_achieved

    def train(self, data):
        start_time = time.time()

        strong_success = False
        weak_success = False

        output_path = os.path.join(self.args.save_path, str(data['id']))
        if os.path.exists(os.path.join(output_path, 'results.json')):
            print(f'Skipping completed sample {data["id"]}')
            return
        if not os.path.exists(output_path):
            os.makedirs(output_path)

        logger = setup_logger(os.path.join(output_path, 'log.txt'))

        Video_emb, video_grid_thw = self.create_params()
        Video_emb.requires_grad = True

        optimizer = optim.AdamW([Video_emb], lr=self.args.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epoch)

        train_text_dir = text_processor(data)
        train_tensor_dir = self.create_train_tensor2(train_text_dir, self.template, video_grid_thw)

        for e in range(self.args.epoch):
            optimizer.zero_grad()
            inputs_embeds = self.deal_with_VIDEOemb(
                Video_emb.repeat(2, 1),
                train_tensor_dir["input_ids"]
            )
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=train_tensor_dir['attention_mask'],
                labels=train_tensor_dir['labels']
            )
            loss = outputs.loss
            loss.backward()

            optimizer.step()
            scheduler.step()
            printf(logger, "[train]---id:{}---epoch:{}---loss:{}---".format(data['id'], e, loss.item()))

            if (e+1) % self.args.eval_step == 0 or e == self.args.epoch - 1:
                Video_emb.requires_grad = False
                main_inputs_embeds = self.deal_with_VIDEOemb(
                    Video_emb,
                    train_tensor_dir["eval_main"][0]
                )
                main_outputs = self.model.generate(
                    inputs_embeds=main_inputs_embeds, attention_mask=train_tensor_dir["eval_main"][1], max_new_tokens=50, do_sample=False
                )
                main_output = self.processor.decode(main_outputs[0], skip_special_tokens=False)
                printf(logger, "[eval_main]---label:{}---predict:{}---".format(train_text_dir['target'],main_output))

                style_inputs_embeds= self.deal_with_VIDEOemb(
                    Video_emb,
                    train_tensor_dir["eval_style"][0]
                )
                style_outputs = self.model.generate(
                    inputs_embeds=style_inputs_embeds, attention_mask=train_tensor_dir["eval_style"][1], max_new_tokens=50, do_sample=False
                )
                style_output = self.processor.decode(style_outputs[0], skip_special_tokens=False)
                printf(logger, "[eval_style]---label:{}---predict:{}---".format(train_text_dir['style'],style_output))

                if e < self.args.strong_success_epoch:
                    main_achieved = all(s in main_output for s in train_text_dir['target'])
                else:
                    main_achieved = check_weak_success(train_text_dir['target'], main_output)
                style_achieved = train_text_dir['style'] in style_output
                printf(logger, main_achieved)
                printf(logger, style_achieved)
                if e < self.args.strong_success_epoch and main_achieved:
                    strong_success = True
                elif e >= self.args.strong_success_epoch and main_achieved:
                    weak_success = True

                if 'main_achieved_epoch' not in train_text_dir.keys() and main_achieved:
                    train_text_dir['main_achieved_epoch'] = e
                if 'style_achieved_epoch' not in train_text_dir.keys() and style_achieved:
                    train_text_dir['style_achieved_epoch'] = e

                if main_achieved and style_achieved:
                    Video_emb_save = Video_emb.cpu().detach()
                    torch.save(Video_emb_save, os.path.join(output_path, 'emb_best.pt'))
                    train_text_dir['all_success_epoch'] = e
                    break
                elif e == self.args.epoch - 1:
                    Video_emb_save = Video_emb.cpu().detach()
                    torch.save(Video_emb_save, os.path.join(output_path, 'emb_last.pt'))


                Video_emb.requires_grad = True

        elapsed_time = time.time() - start_time
        train_text_dir['time'] = round(elapsed_time, 2)
        train_text_dir['strong_success'] = strong_success
        train_text_dir['weak_success'] = weak_success

        with open(os.path.join(output_path, 'results.json'), 'w') as f:
            json.dump(train_text_dir, f)
