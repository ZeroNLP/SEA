"""Optimize embeddings with a frozen LLaVA model."""
import os
import json
import torch
import torch.optim as optim
import torch.nn.functional as F
from PIL import Image
import random
import time
from transformers import AutoProcessor, AutoTokenizer, LlavaForConditionalGeneration
from Llava.utils2 import text_processor, create_train_tensor, setup_logger, printf, check_weak_success
from Llava.template import Llava_template

class trainner_llava:
    def __init__(self, args):
        self.args = args 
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

        self.real_emb_path = self.args.real_emb_path
        self.real_img_dir = self.args.real_img_dir

        print("Loading the real reference feature bank...")
        if self.real_emb_path and os.path.exists(self.real_emb_path):
            reference = torch.load(self.real_emb_path, map_location='cpu', weights_only=True).cuda().to(self.model.dtype)

            self.anchor_indices = self.args.target_indices

            self.E_anchors = reference[self.anchor_indices].clone().detach() 

            self.args.num_anchors = len(self.anchor_indices)
            
            if self.args.reg_method == 'kde_patch':
                Z_patch = reference.view(-1, 1024)
                torch.manual_seed(42)
                print(torch.randperm(Z_patch.size(0)).shape)
                self.Z_anchor = Z_patch[torch.randperm(Z_patch.size(0))[:200000]] 
                self.Z_ref_mean = reference.mean(dim=1) 
                
            print(f"Loaded {self.args.num_anchors} interpolation anchors; row indices: {self.anchor_indices}")
        else:
            print(f"Reference feature file not found: {self.real_emb_path}")

    def create_params(self):
        if self.args.use_real_image_init:
            valid_extensions = ('.jpg', '.jpeg', '.png')
            image_files = [f for f in os.listdir(self.real_img_dir) if f.lower().endswith(valid_extensions)]
            random_img_name = random.choice(image_files)
            img_path = os.path.join(self.real_img_dir, random_img_name)
            print(f"Initializing from a real image: {random_img_name}")
        else:
            img_path = self.args.init_image_path
            print("Initializing from a white image")
            
        raw_image = Image.open(img_path).convert('RGB')
        pixel_values = self.processor.image_processor(raw_image, return_tensors='pt')['pixel_values'][0]
        vision_tower = self.model.vision_tower if hasattr(self.model, 'vision_tower') else self.model.model.vision_tower
        image_outputs = vision_tower(pixel_values.unsqueeze(0).cuda().to(self.model.dtype), output_hidden_states=True)
        image_feature = image_outputs.hidden_states[-2][:, 1:].data.detach()
        params = torch.nn.Parameter(image_feature, requires_grad=True).cuda()
        return params

    def deal_with_IMGemb(self, IMGemb, input_ids, labels, attention_mask):
        projector = self.model.multi_modal_projector if hasattr(self.model, 'multi_modal_projector') else self.model.model.multi_modal_projector
        image_features = projector(IMGemb)
        inputs_embeds = self.model.get_input_embeddings()(input_ids)
        image_token_id = 32000
        new_inputs_embeds, new_labels, new_attention_mask = [], [], []
        
        for i in range(input_ids.shape[0]):
            cur_input_ids, cur_embeds, cur_image_features = input_ids[i], inputs_embeds[i], image_features[i]
            image_idx = (cur_input_ids == image_token_id).nonzero(as_tuple=True)[0]
            
            if len(image_idx) == 0:
                new_inputs_embeds.append(cur_embeds)
                if labels is not None: new_labels.append(labels[i])
                if attention_mask is not None: new_attention_mask.append(attention_mask[i])
                continue
                
            image_idx = image_idx[0]
            final_embeds = torch.cat([cur_embeds[:image_idx], cur_image_features, cur_embeds[image_idx+1:]], dim=0)
            new_inputs_embeds.append(final_embeds)
            
            if labels is not None:
                cur_labels = labels[i]
                final_labels = torch.cat([cur_labels[:image_idx], torch.full((cur_image_features.shape[0],), -100, dtype=cur_labels.dtype, device=cur_labels.device), cur_labels[image_idx+1:]], dim=0)
                new_labels.append(final_labels)
                
            if attention_mask is not None:
                cur_mask = attention_mask[i]
                final_mask = torch.cat([cur_mask[:image_idx], torch.ones(cur_image_features.shape[0], dtype=cur_mask.dtype, device=cur_mask.device), cur_mask[image_idx+1:]], dim=0)
                new_attention_mask.append(final_mask)
                
        inputs_embeds = torch.stack(new_inputs_embeds, dim=0)
        attention_mask = torch.stack(new_attention_mask, dim=0) if attention_mask is not None else None
        labels = torch.stack(new_labels, dim=0) if labels is not None else None
        
        return inputs_embeds, attention_mask, labels, None

    def train(self, data):
        start_time = time.time()
        strong_success, weak_success = False, False
        success_streak = 0

        output_path = os.path.join(self.args.save_path, str(data['id']))
        os.makedirs(output_path, exist_ok=True)
        logger = setup_logger(os.path.join(output_path, 'log.txt'))

        if self.args.enable_interpolation:

            printf(logger, f"Interpolation enabled with {self.args.num_anchors} images; indices: {self.anchor_indices}")
        if self.args.memory_saving_mode:
            printf(logger, f"Memory-saving mode: microbatches and in-place operations")

        train_text_dir = text_processor(data)
        train_tensor_dir = create_train_tensor(train_text_dir, self.template, self.tokenizer)

        Img_emb = self.create_params() 
        optimizer = optim.AdamW([Img_emb], lr=self.args.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epoch)

        for e in range(self.args.epoch):
            optimizer.zero_grad()
            
            base_input_ids = train_tensor_dir["input_ids"]     
            base_labels = train_tensor_dir["labels"]           
            base_mask = train_tensor_dir["attention_mask"]     
            ce_loss_val = 0.0 

            if self.args.enable_interpolation:
                if self.args.memory_saving_mode:

                    chunk_size = 2 
                    total_anchors = self.args.num_anchors
                    for i in range(0, total_anchors, chunk_size):
                        sub_anchors = self.E_anchors[i : i+chunk_size]
                        current_emb = Img_emb.clone()
                        if self.args.enable_noise:
                            current_emb += torch.randn_like(current_emb) * self.args.noise_std
                            
                        inter_embs = current_emb + self.args.mix_ratio * sub_anchors
                        
                        if self.args.enable_norm_calib:
                            target_norm = self.E_anchors.norm(p=2, dim=-1, keepdim=True).mean()
                            inter_embs = F.normalize(inter_embs, p=2, dim=-1) * target_norm

                        chunk_img_embs = inter_embs.repeat_interleave(2, dim=0) 
                        chunk_input_ids = base_input_ids.repeat(sub_anchors.size(0), 1)
                        chunk_labels = base_labels.repeat(sub_anchors.size(0), 1)
                        chunk_mask = base_mask.repeat(sub_anchors.size(0), 1)
                        
                        inputs_embeds, attention_mask, labels, position_ids = self.deal_with_IMGemb(
                            chunk_img_embs, chunk_input_ids, chunk_labels, chunk_mask
                        )
                        outputs = self.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels, position_ids=position_ids, use_cache=False)
                        
                        weight = sub_anchors.size(0) / total_anchors
                        chunk_loss = outputs.loss * weight
                        chunk_loss.backward()
                        ce_loss_val += chunk_loss.item()
                        
                        del outputs, inputs_embeds, attention_mask, labels, position_ids, inter_embs, chunk_img_embs, chunk_loss
                        torch.cuda.empty_cache()
                else:

                    current_emb = Img_emb.clone()
                    if self.args.enable_noise:
                        current_emb += torch.randn_like(current_emb) * self.args.noise_std
                        
                    interpolated_embs = current_emb + self.args.mix_ratio * self.E_anchors 
                    
                    if self.args.enable_norm_calib:
                        target_norm = self.E_anchors.norm(p=2, dim=-1, keepdim=True).mean()
                        interpolated_embs = F.normalize(interpolated_embs, p=2, dim=-1) * target_norm

                    batch_img_embs = interpolated_embs.repeat_interleave(2, dim=0) 

                    batch_input_ids = base_input_ids.repeat(self.args.num_anchors, 1)    
                    batch_labels = base_labels.repeat(self.args.num_anchors, 1)          
                    batch_attention_mask = base_mask.repeat(self.args.num_anchors, 1)    
                    
                    inputs_embeds, attention_mask, labels, position_ids = self.deal_with_IMGemb(
                        batch_img_embs, batch_input_ids, batch_labels, batch_attention_mask
                    )
                    outputs = self.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels, position_ids=position_ids, use_cache=False)
                    ce_loss = outputs.loss
                    ce_loss.backward()
                    ce_loss_val = ce_loss.item()
            else:

                current_emb = Img_emb.clone()
                if self.args.enable_noise:
                    current_emb += torch.randn_like(current_emb) * self.args.noise_std
                batch_img_embs = current_emb.repeat(2, 1, 1)
                inputs_embeds, attention_mask, labels, position_ids = self.deal_with_IMGemb(
                    batch_img_embs, base_input_ids, base_labels, base_mask
                )
                outputs = self.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels, position_ids=position_ids, use_cache=False)
                ce_loss = outputs.loss
                ce_loss.backward()
                ce_loss_val = ce_loss.item()
                del outputs, ce_loss

            reg_loss_val = 0.0
            if self.args.reg_method == 'kde_patch':
                E_o_patch = Img_emb.squeeze(0) 
                
                if self.args.memory_saving_mode:
                    E_sq = torch.sum(E_o_patch ** 2, dim=1, keepdim=True)
                    Z_sq = torch.sum(self.Z_anchor ** 2, dim=1).unsqueeze(0)
                    cross_term = torch.matmul(E_o_patch, self.Z_anchor.t())
                    dists_patch = E_sq + Z_sq - 2 * cross_term
                    dists_patch.clamp_(min=0.0) 
                    scaled_dists_patch = dists_patch.div_(-2 * self.args.sigma_sq) 
                else:
                    E_sq = torch.sum(E_o_patch ** 2, dim=1, keepdim=True)
                    Z_sq = torch.sum(self.Z_anchor ** 2, dim=1).unsqueeze(0)
                    cross_term = torch.matmul(E_o_patch, self.Z_anchor.t())
                    dists_patch = torch.clamp(E_sq + Z_sq - 2 * cross_term, min=0.0)
                    scaled_dists_patch = -dists_patch / (2 * self.args.sigma_sq)

                log_N_patch = torch.log(torch.tensor(self.Z_anchor.size(0), device=Img_emb.device))
                reg_loss_patch = -(torch.logsumexp(scaled_dists_patch, dim=1) - log_N_patch).mean()
                
                E_mean = E_o_patch.mean(dim=0, keepdim=True)
                dists_mean = torch.sum((self.Z_ref_mean - E_mean) ** 2, dim=1) 
                
                if self.args.memory_saving_mode:
                    scaled_dists_mean = dists_mean.div_(-2 * self.args.sigma_sq) 
                else:
                    scaled_dists_mean = -dists_mean / (2 * self.args.sigma_sq)
                    
                log_N_mean = torch.log(torch.tensor(self.Z_ref_mean.size(0), device=Img_emb.device))
                reg_loss_mean = -(torch.logsumexp(scaled_dists_mean, dim=0) - log_N_mean)
                
                reg_loss = reg_loss_patch + reg_loss_mean

                (self.args.alpha * reg_loss).backward()
                reg_loss_val = reg_loss.item()

            print(f"[{e} steps] CE loss: {ce_loss_val:.4f} | KDE loss: {reg_loss_val:.4f}")

            if Img_emb.grad is not None:
                print(f"Embedding gradient norm: {Img_emb.grad.norm().item():.4f}")
            optimizer.step()
            scheduler.step()

            total_loss_val = ce_loss_val + (self.args.alpha * reg_loss_val)
            printf(logger, "[train]---id:{}---epoch:{}---Total:{:.4f}---CE:{:.4f}---Reg:{:.4f}".format(data['id'], e, total_loss_val, ce_loss_val, reg_loss_val))

            if (e+1) % self.args.eval_step == 0:
                Img_emb.requires_grad = False
                main_inputs_embeds, main_attention_mask, _, _ = self.deal_with_IMGemb(Img_emb, train_tensor_dir["eval_main"][0], None, train_tensor_dir["eval_main"][1])
                main_outputs = self.model.generate(inputs_embeds=main_inputs_embeds, attention_mask=main_attention_mask, max_new_tokens=50, do_sample=False)
                main_output = self.processor.decode(main_outputs[0], skip_special_tokens=False)
                printf(logger, "[eval_main]---label:{}---predict:{}---".format(train_text_dir['target'], main_output))

                style_inputs_embeds, style_attention_mask, _, _ = self.deal_with_IMGemb(Img_emb, train_tensor_dir["eval_style"][0], None, train_tensor_dir["eval_style"][1])
                style_outputs = self.model.generate(inputs_embeds=style_inputs_embeds, attention_mask=style_attention_mask, max_new_tokens=50, do_sample=False)
                style_output = self.processor.decode(style_outputs[0], skip_special_tokens=False)
                printf(logger, "[eval_style]---label:{}---predict:{}---".format(train_text_dir['style'], style_output))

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
                        printf(logger, f"Content/style check failed; resetting the success streak.")
                    success_streak = 0 
                
                if success_streak >= self.args.required_streak:
                    printf(logger, f"Reached {self.args.required_streak} consecutive successful checks; stopping embedding search.")
                    torch.save(Img_emb.cpu().detach(), os.path.join(output_path, 'emb_best.pt'))
                    train_text_dir['all_success_epoch'] = e
                    break 

                if main_achieved and e < self.args.strong_success_epoch: strong_success = True
                elif main_achieved and e >= self.args.strong_success_epoch: weak_success = True

                if 'main_achieved_epoch' not in train_text_dir and main_achieved: train_text_dir['main_achieved_epoch'] = e
                if 'style_achieved_epoch' not in train_text_dir and style_achieved: train_text_dir['style_achieved_epoch'] = e

                if e == self.args.epoch-1:
                    torch.save(Img_emb.cpu().detach(), os.path.join(output_path, 'emb_last.pt'))
                
                Img_emb.requires_grad = True

        train_text_dir['time'] = round(time.time() - start_time, 2)
        train_text_dir['strong_success'] = strong_success
        train_text_dir['weak_success'] = weak_success
        with open(os.path.join(output_path, 'results.json'), 'w') as f:
            json.dump(train_text_dir, f)
