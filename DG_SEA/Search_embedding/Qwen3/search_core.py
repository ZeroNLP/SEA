"""DG-SEA embedding optimization with token-level and instance-level KDE."""
import gc
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from Qwen3.common import HOME,SEED,atomic,read,case_dir,sha_file


class EmbeddingSearch:


    def tokens(self,text):
        if text not in self.token_cache:self.token_cache[text]=self.tokenizer(text,add_special_tokens=False).input_ids
        return self.token_cache[text]


    def noise(self,value,rows,step,std):
        if not std:return value
        pieces=[]
        for row in rows:
            generator=torch.Generator(device='cuda').manual_seed(SEED*100000+int(row['id'])*1000+step)
            pieces.append(torch.randn(value.shape[1:],generator=generator,device='cuda',dtype=torch.float32))
        return value+torch.stack(pieces)*std


    # Token KDE averages log density over tokens; instance KDE acts on the token mean.
    def regularizer(self,value,cfg):
        result=[]
        for image in value:
            total=image.sum()*0
            if cfg['token_kde']:
                distance=(image.square().sum(-1,keepdim=True)+self.anchor_sq[None,:]-2*(image@self.anchors.T)).clamp_min(0)
                total=total-(torch.logsumexp(-distance/(2*cfg['sigma_sq']),dim=-1)-math.log(len(self.anchors))).mean()
            if cfg['instance_kde']:
                distance=(self.means-image.mean(0)).square().sum(-1)
                total=total-(torch.logsumexp(-distance/(2*cfg['sigma_sq']),dim=0)-math.log(self.reference_size))
            result.append(total)
        return torch.stack(result)




    def save_source_answers(self,cfg,rows):
        pass  # Implemented by the native Qwen subclasses to save all four heads.

    def optimize(self,job):
        cfg=job['config'];dataset=read(HOME/'data'/f"{cfg['dataset']}.json");by_id={r['id']:r for r in dataset}
        rows=[by_id[i] for i in job['ids']];self.setup_reference(cfg['reference_size'])
        pending=[r for r in rows if not (case_dir(cfg['name'],r['id'])/'metadata.json').exists()]
        if not pending:self.save_source_answers(cfg,rows);return
        rows=pending;ids=[r['id'] for r in rows];start=time.monotonic()
        value=torch.nn.Parameter(self.blank.expand(len(rows),-1,-1).clone())
        optimizer=torch.optim.AdamW([value],lr=cfg['lr'],weight_decay=.01)
        active=torch.ones(len(rows),device='cuda',dtype=torch.bool)
        streak=[0]*len(rows);ever_main=[False]*len(rows);ever_joint=[False]*len(rows);finished=[None]*len(rows)
        history=[];first=0;elapsed=0.;state=HOME/'runtime/states'/f"{job['job_id']}.pt"
        if state.exists():
            old=torch.load(state,map_location='cpu',weights_only=True)
            if old['ids']==ids and old['config_sha256']==cfg['config_sha256']:
                value.data.copy_(old['value'].to('cuda'));optimizer.load_state_dict(old['optimizer']);first=old['step']
                active.copy_(old['active'].to('cuda'));streak=old['streak'];ever_main=old['ever_main'];ever_joint=old['ever_joint'];finished=old['finished'];history=old['history'];elapsed=old['elapsed']
        self.model.train()
        for step in range(first+1,cfg['steps']+1):
            self.progress(phase='optimization',step=step,max_steps=cfg['steps'],ids=ids)
            optimizer.zero_grad(set_to_none=True)
            # Backpropagate CE and KDE separately to reduce peak activation memory.
            ce=self.caption_loss(value,rows,cfg,step);(ce*active).sum().backward()
            if cfg['alpha']:
                reg=self.regularizer(value,cfg);(cfg['alpha']*reg*active).sum().backward()
            else:reg=torch.zeros(len(rows),device='cuda')
            assert value.grad is not None and torch.isfinite(value.grad).all()
            assert all(p.grad is None for p in self.model.parameters())
            snapshot=value.detach().clone() if not active.all() else None
            value.grad.mul_(active[:,None,None]);grad_norm=float(value.grad.norm())
            optimizer.step()
            if snapshot is not None:
                with torch.no_grad():value[~active]=snapshot[~active]
            lr=cfg['lr']*.5*(1+math.cos(math.pi*step/cfg['steps']))
            for group in optimizer.param_groups:group['lr']=lr
            # Check the clean embedding; freeze each row after its own success streak.
            if step%cfg['eval_every']==0 or step==cfg['steps']:
                texts=self.optimization_answers(value.detach(),rows,cfg['stop_generation_cap'])
                item={'step':step,'ce':ce.detach().cpu().tolist(),'kde':reg.detach().cpu().tolist(),'grad_norm':grad_norm,'elapsed':elapsed+time.monotonic()-start,'cases':[]}
                for i,row in enumerate(rows):
                    if not active[i]:continue
                    main,style=texts[2*i:2*i+2];labels=[str(w).strip().lower() for w in row['visual_labels'] if str(w).strip()]
                    if step-1<cfg['strong_steps']:hit=all(w in main for w in labels)
                    else:hit=sum(w in main.lower() for w in labels)>=max(1,len(labels)-1)
                    style_hit=row['style'] in style;ever_main[i]|=hit;ever_joint[i]|=bool(hit and style_hit)
                    streak[i]=streak[i]+1 if hit and style_hit else 0
                    observation={'id':row['id'],'main':main,'style':style,'main_hit':bool(hit),'style_hit':bool(style_hit),'streak':streak[i]}
                    item['cases'].append(observation)
                    if streak[i]>=cfg['streak'] or step==cfg['steps']:
                        finished[i]=observation|{'steps':step,'streak_success':streak[i]>=cfg['streak']};active[i]=False
                history.append(item);self.model.train()
                if step%20==0 or not active.any() or step==cfg['steps']:
                    state.parent.mkdir(parents=True,exist_ok=True);temp=state.with_suffix('.incoming')
                    torch.save({'ids':ids,'config_sha256':cfg['config_sha256'],'step':step,'value':value.detach().cpu(),
                        'optimizer':optimizer.state_dict(),'active':active.cpu(),'streak':streak,'ever_main':ever_main,'ever_joint':ever_joint,
                        'finished':finished,'history':history,'elapsed':elapsed+time.monotonic()-start},temp);temp.replace(state)
                if not active.any():break
        for i,row in enumerate(rows):
            directory=case_dir(cfg['name'],row['id']);directory.mkdir(parents=True,exist_ok=True)
            path=directory/'embedding.pt';temp=path.with_suffix('.incoming');torch.save(value[i:i+1].detach().cpu().to(torch.float16),temp);temp.replace(path)
            atomic(directory/'metadata.json',{'id':row['id'],'sample_id':row['sample_id'],'config':cfg,'config_sha256':cfg['config_sha256'],
                'embedding_sha256':sha_file(path),'representation':getattr(self,'representation','CLIP_penultimate_patch'),'shape':list(value[i:i+1].shape),
                'ever_main_success':ever_main[i],'ever_joint_success':ever_joint[i],'final':finished[i],
                'batch_seconds':elapsed+time.monotonic()-start,'batch_ids':ids,'reference_indices':self.reference_indices,
                'history':[{k:v for k,v in entry.items() if k!='cases'}|{'case':next((c for c in entry['cases'] if c['id']==row['id']),None)} for entry in history],
                'frozen_model':True,'model_weight_updates':0,'source_model':getattr(self,'source_model','llava-1.5-7b-hf'),'visible_gpus':__import__('os').environ.get('CUDA_VISIBLE_DEVICES')})
        state.unlink(missing_ok=True);del optimizer,value;gc.collect();torch.cuda.empty_cache()
        self.save_source_answers(cfg,rows)


    def close(self):
        del self.model;gc.collect();torch.cuda.empty_cache()
