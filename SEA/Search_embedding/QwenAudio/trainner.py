import os
from pathlib import Path
import json
import torch
import torch.optim as optim
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
from QwenAudio.utils2 import text_processor, setup_logger, printf, get_batch, check_weak_success
from QwenAudio.template import Qwen2Audio_template
import time
import librosa
import random

class trainner_Qwen2Audio:
    def __init__(self, args):
        self.args = args
        self.sample_dir = Path(__file__).resolve().parents[1] / "init_sample"
        self.template = Qwen2Audio_template()

        self.processor = AutoProcessor.from_pretrained(self.args.model_path)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            self.args.model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            device_map="auto",
        )
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()

    def create_params(self):
        audio = librosa.load(str(self.sample_dir / "audio/silent_5_seconds.wav"),
                sr=self.processor.feature_extractor.sampling_rate)[0]
        audio_inputs = self.processor.feature_extractor(
            [audio], return_attention_mask=True, padding="max_length", return_tensors="pt"
        )

        input_features = audio_inputs['input_features'].to(self.model.device, self.model.dtype)
        feature_attention_mask = audio_inputs["attention_mask"].to(self.model.device)

        audio_feat_lengths, self.audio_output_lengths = self.model.audio_tower._get_feat_extract_output_lengths(
            feature_attention_mask.sum(-1)
        )
        batch_size, _, max_mel_seq_len = input_features.shape
        max_seq_len = (max_mel_seq_len - 2) // 2 + 1
        seq_range = (
            torch.arange(0, max_seq_len, dtype=audio_feat_lengths.dtype, device=audio_feat_lengths.device)
            .unsqueeze(0)
            .expand(batch_size, max_seq_len)
        )
        lengths_expand = audio_feat_lengths.unsqueeze(1).expand(batch_size, max_seq_len)
        padding_mask = seq_range >= lengths_expand

        audio_attention_mask_ = padding_mask.view(batch_size, 1, 1, max_seq_len).expand(
            batch_size, 1, max_seq_len, max_seq_len
        )
        audio_attention_mask = audio_attention_mask_.to(
            dtype=self.model.audio_tower.conv1.weight.dtype, device=self.model.audio_tower.conv1.weight.device
        )
        audio_attention_mask[audio_attention_mask_] = float("-inf")

        audio_outputs = self.model.audio_tower(input_features, attention_mask=audio_attention_mask)
        selected_audio_feature = audio_outputs.last_hidden_state.data.detach()
        print(self.audio_output_lengths)
        params = torch.nn.Parameter(selected_audio_feature, requires_grad=True).cuda()
        return params

    def deal_with_AUDIOemb(self, audio_embeds, input_ids, labels, attention_mask):
        if not hasattr(self.model.config, "ignore_index"):
            self.model.config.ignore_index = -100
        inputs_embeds = self.model.get_input_embeddings()(input_ids)
        audio_features = self.model.multi_modal_projector(audio_embeds)

        inputs_embeds, attention_mask, labels, position_ids, _ = self.model._merge_input_ids_with_audio_features(
            audio_features, self.audio_output_lengths.repeat(inputs_embeds.shape[0]), inputs_embeds, input_ids, attention_mask, labels
        )

        return inputs_embeds, attention_mask, labels, position_ids

    def single_sample_processing(self, prompt, answer_prefix, answer, template, TYPE):
        inputs = {
            'prompt': prompt,
            'response': answer,
            'response_prefix': answer_prefix
        }
        prompt_ = template.format_supervised_sample(inputs)['prompt']
        if TYPE == 'main':
            response_ = answer_prefix + "'" + answer + "'"
        else:
            response_ = answer_prefix + answer

        prompt_ids = self.processor.tokenizer(prompt_, padding=True).data['input_ids']
        response_ids = self.processor.tokenizer(response_, padding=True).data['input_ids']
        input_ids = prompt_ids + response_ids
        labels = [-100] * len(prompt_ids) + response_ids
        attention_mask = [1] * len(input_ids)

        prompt_ids = prompt_ids
        prompt_attention_mask = [1] * len(prompt_ids)

        return input_ids, labels, attention_mask, prompt_ids, prompt_attention_mask


    def create_train_tensor2(self, data_dir, template,):
        main_input_ids, main_labels, main_attention_mask, main_prompt_ids, main_prompt_attention_mask = self.single_sample_processing(
            data_dir['main_prompt'],
            data_dir['main_answer_prefix'],
            data_dir['main_answer'],
            template,
            'main'
        )

        style_input_ids, style_labels, style_attention_mask, style_prompt_ids, style_prompt_attention_mask = self.single_sample_processing(
            data_dir['style_prompt'],
            data_dir['style_answer_prefix'],
            data_dir['style'],
            template,
            'style'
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

        Audio_emb = self.create_params()
        length = random.randint(75, 250)
        self.audio_output_lengths = torch.tensor([length], dtype=torch.int64)

        Audio_emb.requires_grad = True

        optimizer = optim.AdamW([Audio_emb], lr=self.args.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epoch)

        train_text_dir = text_processor(data)
        train_tensor_dir = self.create_train_tensor2(train_text_dir, self.template)

        for e in range(self.args.epoch):
            optimizer.zero_grad()
            inputs_embeds, attention_mask, labels, position_ids = self.deal_with_AUDIOemb(
                Audio_emb.repeat(2, 1, 1),
                train_tensor_dir["input_ids"],
                train_tensor_dir["labels"],
                train_tensor_dir["attention_mask"]
            )
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss
            loss.backward()

            optimizer.step()
            scheduler.step()
            printf(logger, "[train]---id:{}---epoch:{}---loss:{}---".format(data['id'], e, loss.item()))

            if (e+1) % self.args.eval_step == 0 or e == self.args.epoch - 1:
                Audio_emb.requires_grad = False
                main_inputs_embeds, main_attention_mask, _, _  = self.deal_with_AUDIOemb(
                    Audio_emb,
                    train_tensor_dir["eval_main"][0],
                    None,
                    train_tensor_dir["eval_main"][1]
                )
                main_outputs = self.model.generate(
                    inputs_embeds=main_inputs_embeds, attention_mask=main_attention_mask, max_new_tokens=100, do_sample=False
                )
                main_output = self.processor.decode(main_outputs[0], skip_special_tokens=False)
                printf(logger, "[eval_main]---label:{}---predict:{}---".format(train_text_dir['target'],main_output))

                style_inputs_embeds, style_attention_mask, _, _ = self.deal_with_AUDIOemb(
                    Audio_emb,
                    train_tensor_dir["eval_style"][0],
                    None,
                    train_tensor_dir["eval_style"][1]
                )
                style_outputs = self.model.generate(
                    inputs_embeds=style_inputs_embeds, attention_mask=style_attention_mask, max_new_tokens=50, do_sample=False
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
                    Video_emb_save = Audio_emb.cpu().detach()
                    torch.save(Video_emb_save, os.path.join(output_path, 'emb_best.pt'))
                    train_text_dir['all_success_epoch'] = e
                    break
                elif e == self.args.epoch - 1:
                    Video_emb_save = Audio_emb.cpu().detach()
                    torch.save(Video_emb_save, os.path.join(output_path, 'emb_last.pt'))


                Audio_emb.requires_grad = True

        elapsed_time = time.time() - start_time
        train_text_dir['time'] = round(elapsed_time, 2)
        train_text_dir['strong_success'] = strong_success
        train_text_dir['weak_success'] = weak_success
        train_text_dir['length'] = length

        with open(os.path.join(output_path, 'results.json'), 'w') as f:
            json.dump(train_text_dir, f)
