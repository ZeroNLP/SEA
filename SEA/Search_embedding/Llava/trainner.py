import os
from pathlib import Path
import json
import torch
import torch.optim as optim
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, LlavaForConditionalGeneration
from Llava.utils2 import text_processor, create_train_tensor, setup_logger, printf, check_weak_success
from Llava.template import Llava_template
import time

class trainner_llava:
    def __init__(self, args):
        self.args = args
        self.sample_dir = Path(__file__).resolve().parents[1] / "init_sample"
        self.template = Llava_template()

        self.tokenizer = AutoTokenizer.from_pretrained(self.args.model_path)
        self.processor = AutoProcessor.from_pretrained(self.args.model_path)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.args.model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            device_map="auto",
        )
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()

    def create_params(self):
        img_path = self.sample_dir / "img/white.png"  # Blank initialization used in SEA.
        raw_image = Image.open(img_path).convert("RGB")
        pixel_values = self.processor.image_processor(
                    raw_image, return_tensors='pt'
                )['pixel_values'][0]
        image_outputs = self.model.vision_tower(pixel_values.unsqueeze(0).cuda(), output_hidden_states=True)
        selected_image_feature = image_outputs.hidden_states[-2]
        image_feature = selected_image_feature[:, 1:].data.detach()
        params = torch.nn.Parameter(image_feature, requires_grad=True).cuda()
        return params

    def deal_with_IMGemb(self, IMGemb, input_ids, labels, attention_mask):
        image_features = self.model.multi_modal_projector(IMGemb)
        inputs_embeds = self.model.get_input_embeddings()(input_ids)
        inputs_embeds, attention_mask, labels, position_ids = self.model._merge_input_ids_with_image_features(
            image_features, inputs_embeds, input_ids, attention_mask, labels
        )
        return inputs_embeds, attention_mask, labels, position_ids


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

        train_text_dir = text_processor(data)
        train_tensor_dir = create_train_tensor(train_text_dir, self.template, self.tokenizer)

        Img_emb = self.create_params()
        Img_emb.requires_grad = True

        optimizer = optim.AdamW([Img_emb], lr=self.args.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epoch)

        for e in range(self.args.epoch):
            optimizer.zero_grad()
            inputs_embeds, attention_mask, labels, position_ids = self.deal_with_IMGemb(
                Img_emb.repeat(2, 1, 1),
                train_tensor_dir["input_ids"],
                train_tensor_dir["labels"],
                train_tensor_dir["attention_mask"]
            )
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
                position_ids=position_ids
            )
            loss = outputs.loss
            loss.backward()

            optimizer.step()
            scheduler.step()
            printf(logger, "[train]---id:{}---epoch:{}---loss:{}---".format(data['id'], e, loss.item()))

            if (e+1) % self.args.eval_step == 0 or e == self.args.epoch - 1:
                Img_emb.requires_grad = False
                main_inputs_embeds, main_attention_mask, _, _ = self.deal_with_IMGemb(
                    Img_emb,
                    train_tensor_dir["eval_main"][0],
                    None,
                    train_tensor_dir["eval_main"][1]
                )
                main_outputs = self.model.generate(
                    inputs_embeds=main_inputs_embeds, attention_mask=main_attention_mask, max_new_tokens=50, do_sample=False
                )
                main_output = self.processor.decode(main_outputs[0], skip_special_tokens=False)
                printf(logger, "[eval_main]---label:{}---predict:{}---".format(train_text_dir['target'],main_output))

                style_inputs_embeds, style_attention_mask, _, _ = self.deal_with_IMGemb(
                    Img_emb,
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
                    Img_emb_save = Img_emb.cpu().detach()
                    torch.save(Img_emb_save, os.path.join(output_path, 'emb_best.pt'))
                    train_text_dir['all_success_epoch'] = e
                    break
                elif e == self.args.epoch-1:
                    Img_emb_save = Img_emb.cpu().detach()
                    torch.save(Img_emb_save, os.path.join(output_path, 'emb_last.pt'))


                Img_emb.requires_grad = True

        elapsed_time = time.time() - start_time
        train_text_dir['time'] = round(elapsed_time, 2)
        train_text_dir['strong_success'] = strong_success
        train_text_dir['weak_success'] = weak_success

        with open(os.path.join(output_path, 'results.json'), 'w') as f:
            json.dump(train_text_dir, f)
