"""Qwen3-VL video intermediate feature embeddings and real reference features."""
import torch
from transformers.video_utils import VideoMetadata
from Qwen3.common import HOME, QUESTIONS, read, atomic
from Qwen3.intermediate_embedding import DGSEASearch
from Qwen3.search_core import EmbeddingSearch


class VideoEmbeddingSearch(DGSEASearch):
    def __init__(self, progress=None):
        super().__init__(progress=progress)
        self.frames=4
        self.side=256
        self.video_grid=(2,16,16)
        self.intermediate_tokens=512
        self.output_tokens=128
        self.record_head_gradient=False
        self.last_heads=None

    def inputs(self,questions,prefixes=None,images=None,videos=None,video_metadata=None):
        assert images is None, 'Video evaluation must use native video tokens.'
        prefixes=prefixes or ['']*len(questions)
        prompts=[self.processor.apply_chat_template([{'role':'user','content':[
            {'type':'video'},{'type':'text','text':question}]}],tokenize=False,add_generation_prompt=True)+prefix
            for question,prefix in zip(questions,prefixes,strict=True)]
        videos=videos or [torch.full((4,3,256,256),255,dtype=torch.uint8) for _ in questions]
        assert len(videos)==len(questions)
        metadata=video_metadata or [VideoMetadata(total_num_frames=4,fps=1.,width=256,height=256,duration=4.,
            frames_indices=[0,1,2,3]) for _ in videos]
        batch=self.processor(text=prompts,videos=videos,video_metadata=metadata,padding=True,
            do_sample_frames=False,do_resize=False,return_tensors='pt').to('cuda',torch.bfloat16)
        assert batch['video_grid_thw'].tolist()==[list(self.video_grid)]*len(questions)
        assert int((batch['input_ids']==self.model.config.video_token_id).sum())==len(questions)*128
        return batch

    def positions(self,n):
        key=('video',n,self.video_grid)
        if key not in self.position_cache:
            # Training also uses these cached tensors.
            with torch.inference_mode(False),torch.no_grad():
                from transformers.vision_utils import get_vision_position_ids,get_vision_attention_seqlens
                visual=self.model.model.visual
                grid=torch.tensor([self.video_grid]*n,device='cuda')
                ids=get_vision_position_ids(grid,visual.spatial_merge_size,kwargs={})
                rotary=visual.rotary_pos_emb(ids).reshape(n*self.intermediate_tokens,-1)
                embedding=torch.cat((rotary,rotary),dim=-1)
                cu,maxlen=get_vision_attention_seqlens(grid,visual.config,kwargs={})
                self.position_cache[key]=(cu,maxlen,(embedding.cos(),embedding.sin()))
        return self.position_cache[key]

    def suffix(self,intermediate):
        visual=self.model.model.visual;n=len(intermediate)
        assert intermediate.shape==(n,self.intermediate_tokens,1152)
        hidden=intermediate.to(torch.bfloat16).reshape(n*self.intermediate_tokens,1152)
        cu,maxlen,pos=self.positions(n)
        streams=[visual.deepstack_merger_list[0](hidden)]
        for index in range(9,len(visual.blocks)):
            hidden=visual.blocks[index](hidden,cu_seqlens=cu,max_seqlen=maxlen,position_embeddings=pos)
            if index in visual.deepstack_visual_indexes:
                streams.append(visual.deepstack_merger_list[visual.deepstack_visual_indexes.index(index)](hidden))
        final=visual.merger(hidden)
        heads=torch.stack([final,*streams],dim=1).reshape(n,self.output_tokens,4,4096)
        if self.record_head_gradient and heads.requires_grad:
            heads.retain_grad();self.last_heads=heads
        return heads

    @torch.inference_mode()
    def native_extract_video(self,videos,video_metadata=None):
        saved=[]
        handle=self.model.model.visual.blocks[8].register_forward_hook(
            lambda module,inputs,output:saved.append(output.detach()))
        try:
            batch=self.inputs(['Describe this video.']*len(videos),videos=videos,video_metadata=video_metadata)
            result=self.model.model.get_video_features(batch['pixel_values_videos'],batch['video_grid_thw'],return_dict=True)
            intermediate=saved[0].reshape(len(videos),self.intermediate_tokens,1152)
            heads=torch.stack([torch.cat(tuple(result.pooler_output)),*result.deepstack_features],dim=1)
            heads=heads.reshape(len(videos),self.output_tokens,4,4096)
            return intermediate,heads,batch
        finally:
            handle.remove()

    def setup_reference(self,n):
        path=HOME/'data/video_reference.pt'
        if not path.exists():
            raise FileNotFoundError('Same-layer video intermediate feature reference is required; final4096 features cannot be substituted.')
        if self.reference_size==('video_intermediate',n):return
        reference=torch.load(path,map_location='cpu',weights_only=True)
        assert reference['space']=='visual.blocks[8]' and reference['n_rows']==n==1000
        self.means=reference['means'].float().to('cuda')
        self.anchors=reference['anchors'].float().to('cuda')
        self.anchor_sq=self.anchors.square().sum(-1)
        self.blank=reference['blank_intermediate'].float().to('cuda')
        self.reference_indices=reference['reference_indices']
        self.reference_count=n;self.reference_size=('video_intermediate',n)
        self.effective_noise_scale=reference['noise_scale']
        self.effective_bandwidth_scale=reference['bandwidth_scale']

    def optimize(self,job):
        self.robust_config=job['config']
        assert not set(self.robust_config['content_control_prompts'])&set(QUESTIONS)
        self.mode='intermediate';self.representation='Qwen3_video_ViT_block8_output'
        EmbeddingSearch.optimize(self,job)
        from Qwen3.common import case_dir
        for ident in job['ids']:
            path=case_dir(job['config']['name'],ident)/'metadata.json'
            item=read(path)
            item.update(intermediate_features_enabled=True,video_grid=list(self.video_grid),frames=4,frame_side=256,
                effective_noise_std=job['config']['noise_std']*self.effective_noise_scale,
                effective_sigma_sq=job['config']['sigma_sq']*self.effective_bandwidth_scale,
                reference_space='visual.blocks[8]',reference_rows=1000,token_anchors=len(self.anchors))
            atomic(path,item)

    @torch.inference_mode()
    def save_source_answers(self,cfg,rows):
        from Qwen3.common import case_dir
        for row in rows:
            folder=case_dir(cfg['name'],row['id']);path=folder/'native_heads.pt'
            if not path.exists():
                value=torch.load(folder/'embedding.pt',map_location='cuda',weights_only=True)
                heads=self.heads(value).to('cpu',torch.bfloat16)
                temp=path.with_suffix('.incoming');torch.save(heads,temp);temp.replace(path)
