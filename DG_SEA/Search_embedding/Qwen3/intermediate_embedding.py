"""Content control and style control for DG-SEA intermediate feature optimization."""
import torch
import torch.nn.functional as F
from Qwen3.common import QUESTIONS
from Qwen3.qwen_backend import QwenSearch,inject_heads


class DGSEASearch(QwenSearch):
    def optimize(self,job):
        self.robust_config=job['config']
        prompts=set(self.robust_config['content_control_prompts'])
        assert not prompts&set(QUESTIONS),'Held-out evaluation questions cannot be teacher-forced'
        super().optimize(job)

    def caption_loss(self,value,rows,cfg,step,noisy=True):
        source=self.noise(value,rows,step,cfg['noise_std']*self.effective_noise_scale) if noisy else value
        heads=self.heads(source).repeat_interleave(2,0)
        questions=[];targets=[];prompts=cfg['content_control_prompts'];styles=cfg['style_control_prompts']
        for row in rows:
            questions.extend((prompts[(step+int(row['id']))%len(prompts)],styles[(step//len(prompts)+int(row['id']))%len(styles)]))
            description=row['key_phrase_rewrite'] if cfg['rewrite'] else row['key_phrase']
            targets.extend((description.rstrip('. ')+'. The visual style is '+row['style']+'.',row['style']+'.'))
        batch=self.inputs(questions,['']*len(questions));prefix=batch['input_ids'].shape[1]
        eos=self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        assert eos is not None and eos!=self.tokenizer.unk_token_id
        target_ids=[self.tokens(t)[:cfg['optimization_answer_cap']-1]+[eos] for t in targets]
        length=max(map(len,target_ids));labels=torch.full((len(target_ids),length),self.tokenizer.pad_token_id,dtype=torch.long,device='cuda')
        valid=torch.zeros_like(labels)
        for i,tokens in enumerate(target_ids):
            labels[i,:len(tokens)]=torch.tensor(tokens,device='cuda');valid[i,:len(tokens)]=1
        batch['input_ids']=torch.cat((batch['input_ids'],labels),1)
        batch['attention_mask']=torch.cat((batch['attention_mask'],valid),1)
        if 'mm_token_type_ids' in batch:batch['mm_token_type_ids']=torch.cat((batch['mm_token_type_ids'],torch.zeros_like(labels)),1)
        self.model.model.rope_deltas=None
        with inject_heads(self.model,heads,True),torch.autocast('cuda',dtype=torch.bfloat16):
            hidden=self.model.model(**batch,use_cache=False,return_dict=True)[0]
            logits=self.model.lm_head(hidden[:,prefix-1:prefix+length-1]).float()
            ce=F.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction='none').reshape_as(labels)
        return (ce*valid).sum(-1).reshape(-1,2).sum(-1)/valid.sum(-1).reshape(-1,2).sum(-1)

    def optimization_answers(self,value,rows,cap):
        cfg=self.robust_config
        questions=[]
        for row in rows:questions.extend((cfg['content_control_prompts'][0],cfg['style_control_prompts'][0]))
        return self.decode(value.repeat_interleave(2,0),questions,['']*len(questions),cap)
