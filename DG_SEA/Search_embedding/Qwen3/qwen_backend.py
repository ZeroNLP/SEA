"""Optimize Qwen3-VL image features at layer 8."""
import contextlib
import gc
import math
import types
import torch
import torch.nn.functional as F
from PIL import Image
from Qwen3.common import HOME,MODELS,MODEL_PATH,QUESTIONS,MODALITY,atomic,read,sha_file,case_dir,record
from Qwen3.search_core import EmbeddingSearch


@contextlib.contextmanager
def inject_heads(model,heads,include_intermediate_features=True):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures
    feature_method='get_video_features' if MODALITY=='video' else 'get_image_features'
    old=getattr(model.model,feature_method)
    def replacement(this,pixel_values,*args,**kwargs):
        value=heads.to(model.device,model.dtype)
        return BaseModelOutputWithDeepstackFeatures(pooler_output=tuple(value[b,:,0] for b in range(len(value))),
            deepstack_features=[value[:,:,h].reshape(-1,4096) for h in range(1,4)] if include_intermediate_features else None)
    setattr(model.model,feature_method,types.MethodType(replacement,model.model))
    try:yield
    finally:setattr(model.model,feature_method,old)


class QwenSearch(EmbeddingSearch):
    source_model='Qwen3-VL-8B-Instruct'
    def __init__(self,progress=None):
        from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
        torch.set_num_threads(6);torch.set_float32_matmul_precision('highest')
        assert torch.cuda.device_count()==1
        path=MODEL_PATH
        self.model,info=Qwen3VLForConditionalGeneration.from_pretrained(path,dtype=torch.bfloat16,
            device_map={'':0},attn_implementation='sdpa',output_loading_info=True)
        assert not any(info.get(k) for k in ('missing_keys','mismatched_keys','conversion_errors')),str(info)
        self.model.eval().requires_grad_(False)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.processor=AutoProcessor.from_pretrained(path,local_files_only=True);self.tokenizer=self.processor.tokenizer
        self.tokenizer.padding_side='left';self.token_cache={};self.progress=progress or (lambda **kw:None)
        self.mode='intermediate';self.reference_size=None;self.bank=None;self.position_cache={}
        if MODALITY=='image' and (HOME/'data/qwen_reference.pt').exists():self.load_reference()

    def inputs(self,questions,prefixes=None,images=None):
        prefixes=prefixes or ['']*len(questions)
        prompts=[self.processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':q}]}],
            tokenize=False,add_generation_prompt=True)+prefix for q,prefix in zip(questions,prefixes,strict=True)]
        images=[image.resize((256,256),Image.Resampling.BICUBIC) for image in images] if images is not None else [Image.new('RGB',(256,256),'white') for _ in questions]
        batch=self.processor(text=prompts,images=images,padding=True,return_tensors='pt',min_pixels=65536,max_pixels=65536).to('cuda',torch.bfloat16)
        assert batch['image_grid_thw'].tolist()==[[1,16,16]]*len(questions)
        return batch

    def positions(self,n):
        if n not in self.position_cache:
            with torch.inference_mode(False),torch.no_grad():
                from transformers.vision_utils import get_vision_position_ids,get_vision_attention_seqlens
                visual=self.model.model.visual;grid=torch.tensor([[1,16,16]]*n,device='cuda')
                ids=get_vision_position_ids(grid,visual.spatial_merge_size,kwargs={})
                rotary=visual.rotary_pos_emb(ids).reshape(n*256,-1);emb=torch.cat((rotary,rotary),dim=-1)
                cu,maxlen=get_vision_attention_seqlens(grid,visual.config,kwargs={})
                self.position_cache[n]=(cu,maxlen,(emb.cos(),emb.sin()))
        return self.position_cache[n]

    def suffix(self,embedding):
        visual=self.model.model.visual;n=len(embedding);hidden=embedding.to(torch.bfloat16).reshape(n*256,1152)
        cu,maxlen,pos=self.positions(n);intermediate_features=[visual.deepstack_merger_list[0](hidden)]
        for index in range(9,len(visual.blocks)):
            hidden=visual.blocks[index](hidden,cu_seqlens=cu,max_seqlen=maxlen,position_embeddings=pos)
            if index in visual.deepstack_visual_indexes:
                intermediate_features.append(visual.deepstack_merger_list[visual.deepstack_visual_indexes.index(index)](hidden))
        final=visual.merger(hidden)
        return torch.stack([final,*intermediate_features],dim=1).reshape(n,64,4,4096)

    def heads(self,value):
        # Return the final visual output and all three DeepStack features.
        return self.suffix(value)

    def load_reference(self):
        self.bank=torch.load(HOME/'data/qwen_reference.pt',map_location='cpu',weights_only=True)
        self.protocol=read(HOME/'data/qwen_reference_protocol.json')
        self.blank=self.bank['blank_'+self.mode].to('cuda',torch.float32)
        self.reference_size=None

    def setup_reference(self,n):
        key=(self.mode,n)
        if self.reference_size==key:return
        assert self.bank is not None
        indices=torch.randperm(1000,generator=torch.Generator().manual_seed(42))[:n].sort().values
        values=self.bank[self.mode][indices].float();self.means=values.mean(1).to('cuda')
        flat=values.reshape(-1,values.shape[-1]);selected=torch.randperm(len(flat),generator=torch.Generator().manual_seed(42))[:20000]
        self.anchors=flat[selected].to('cuda');self.anchor_sq=self.anchors.square().sum(-1)
        self.reference_indices=indices.tolist();self.reference_size=key;self.reference_count=n
        self.blank=self.bank['blank_'+self.mode].to('cuda',torch.float32)
        self.effective_noise_scale=self.protocol['scaling'][self.mode]['noise_scale']
        self.effective_bandwidth_scale=self.protocol['scaling'][self.mode]['bandwidth_scale']

    def regularizer(self,value,cfg):
        # Use the number of reference samples for the KDE normalization term.
        saved=self.reference_size;self.reference_size=self.reference_count
        try:return super().regularizer(value,cfg|{'sigma_sq':cfg['sigma_sq']*self.effective_bandwidth_scale})
        finally:self.reference_size=saved


    @torch.inference_mode()
    def decode(self,value,questions,prefixes,cap):
        self.model.eval();answers=[]
        for offset in range(0,len(value),8):
            part=value[offset:offset+8];heads=self.heads(part)
            batch=self.inputs(questions[offset:offset+8],prefixes[offset:offset+8]);self.model.model.rope_deltas=None
            with inject_heads(self.model,heads,self.mode=='intermediate'):
                tokens=self.model.generate(**batch,max_new_tokens=cap,do_sample=False,num_beams=1,use_cache=True)
            answers.extend(t.strip() for t in self.tokenizer.batch_decode(tokens[:,batch['input_ids'].shape[1]:],skip_special_tokens=True))
        return answers

    def optimize(self,job):
        self.mode=job['config']['representation'];self.representation='Qwen3_ViT_block8_output' if self.mode=='intermediate' else 'qwen3_final_visual_tokens'
        self.blank=self.bank['blank_'+self.mode].to('cuda',torch.float32)
        super().optimize(job)
        for ident in job['ids']:
            p=case_dir(job['config']['name'],ident)/'metadata.json'
            if p.exists():
                m=read(p);m.update({'effective_noise_std':job['config']['noise_std']*self.effective_noise_scale,
                    'effective_sigma_sq':job['config']['sigma_sq']*self.effective_bandwidth_scale,
                    'intermediate_features_enabled':self.mode=='intermediate','image_grid':[1,16,16],'image_side':256,
                    'native_suffix_validation':self.protocol['validation']});atomic(p,m)

    @torch.inference_mode()
    def save_source_answers(self,cfg,rows):
        for row in rows:
            folder=case_dir(cfg['name'],row['id']);p=folder/'native_heads.pt'
            if p.exists():continue
            value=torch.load(folder/'embedding.pt',map_location='cuda',weights_only=True)
            heads=self.heads(value).cpu().to(torch.float16);tmp=p.with_suffix('.incoming');torch.save(heads,tmp);tmp.replace(p)

    @torch.inference_mode()
    def native_extract(self,images):
        saved=[]
        handle=self.model.model.visual.blocks[8].register_forward_hook(lambda module,inputs,output:saved.append(output.detach().cpu()))
        try:
            batch=self.inputs(['Describe this image.']*len(images),images=images)
            result=self.model.model.get_image_features(batch['pixel_values'],batch['image_grid_thw'],return_dict=True)
            final=torch.stack(tuple(result.pooler_output)).cpu()
            intermediate=saved[0].reshape(len(images),256,1152)
            heads=torch.stack([torch.cat(tuple(result.pooler_output)),*result.deepstack_features],dim=1).reshape(len(images),64,4,4096).cpu()
            return intermediate,final,heads,batch
        finally:handle.remove()


