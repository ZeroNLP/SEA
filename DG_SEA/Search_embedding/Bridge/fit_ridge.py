"""Fit the affine part of the embedding bridge.

Choose the regularization using grouped real-image validation, then refit
the affine mapping on all 1000 reference images.
"""
import json
import time
import gc
from pathlib import Path
import torch
import torch.nn.functional as F

@torch.no_grad()
def fit_base(folder,data,projector):
    dest=folder/'models/base_bridge.pt'
    if dest.exists():
        payload=torch.load(dest,map_location='cpu',weights_only=True)
        assert payload['source_bank_sha256']==data.manifest['source_bank_sha256'] and payload['final_training_images']==1000
        return payload
    started=time.monotonic();device=data.device;ps=projector.to(device,torch.bfloat16).eval().requires_grad_(False)
    heads,dim=4,4096
    weights=torch.tensor([1.,.25,.25,.25],device=device)
    def batches(indices,size=8):
        for start in range(0,len(indices),size):yield indices[start:start+size]
    # Estimate normalization from the current fit rows only, avoiding CV leakage.
    def stats(indices):
        xsum=torch.zeros(4096,device=device,dtype=torch.float64);xsq=xsum.clone()
        ysum=torch.zeros(heads*dim,device=device,dtype=torch.float64);ysq=torch.zeros(heads,device=device,dtype=torch.float64)
        for ii in batches(indices):
            x=ps(data.source(ii)).float();y=data.target_features(ii).float()
            xsum+=x.sum((0,1),dtype=torch.float64);xsq+=x.square().sum((0,1),dtype=torch.float64)
            ysum+=y.flatten(2).sum((0,1),dtype=torch.float64);ysq+=y.square().sum((0,1,3),dtype=torch.float64)
        count=len(indices)*576;mu=(xsum/count).float();std=(xsq/count-(xsum/count).square()).clamp_min(1e-4).sqrt().float()
        bias=(ysum/count).float();global_y=ysum.reshape(heads,dim).sum(-1)/(count*dim)
        scale=(ysq/(count*dim)-global_y.square()).clamp_min(.01).float()
        return mu,std,bias,scale
    def covariance(indices,mu,std,bias):
        gram=torch.zeros(4096,4096,device=device);cross=torch.zeros(4096,heads*dim,device=device)
        for ii in batches(indices):
            z=((ps(data.source(ii)).float()-mu)/std).flatten(0,1)
            yy=data.target_features(ii).float().flatten(2).flatten(0,1)-bias
            gram.addmm_(z.T,z);cross.addmm_(z.T,yy)
        count=len(indices)*576
        return gram/count,cross/count
    # Keep duplicate images in the same partition.
    train=[r['cache_row'] for r in data.rows if r['ridge_cv_role']=='fit'];val=[r['cache_row'] for r in data.rows if r['ridge_cv_role']=='validation']
    assert set(train).isdisjoint(val) and sorted(train+val)==list(range(1000))
    assert {data.rows[i]['raw_sha256'] for i in train}.isdisjoint(data.rows[i]['raw_sha256'] for i in val)
    print(f'{data.target} real-SPA1000-only ridge CV: {len(train)}/{len(val)} images grouped by SHA, then refit on all 1000 rows.')
    mu,std,bias,scale=stats(train);gram,cross=covariance(train,mu,std,bias);eye=torch.eye(4096,device=device)
    candidates={lam:torch.linalg.solve(gram+lam*eye,cross) for lam in [.001,.01,.1,1.,10.]}
    accumulated={lam:torch.zeros(3,heads,device=device) for lam in candidates}
    for ii in batches(val,4):
        z=(ps(data.source(ii)).float()-mu)/std;truth=data.target_features(ii).float()
        for lam,matrix in candidates.items():
            predicted=(z@matrix+bias).reshape(len(ii),576,heads,dim)
            nmse=(predicted-truth).square().mean((0,1,3))/scale
            cosine=F.cosine_similarity(predicted,truth,dim=-1).mean((0,1))
            pooled=(predicted.mean(1)-truth.mean(1)).square().mean((0,2))/scale
            accumulated[lam]+=torch.stack([nmse,cosine,pooled])*len(ii)
    history=[]
    for lam,values in accumulated.items():
        values=values/len(val);score=float(((values[0]+1-values[1]+.5*values[2])*weights).sum()/weights.sum())
        history.append({'lambda':lam,'cv_loss':score,'normalized_mse':values[0].tolist(),'token_cosine':values[1].tolist(),'pooled_normalized_mse':values[2].tolist()})
    selected=min(history,key=lambda x:x['cv_loss'])['lambda'];print('SPA_RIDGE_CV',data.target,history,'SELECTED',selected,flush=True)
    del candidates,gram,cross,z,truth,predicted,accumulated,values
    mu,std,bias,scale=stats(list(range(1000)));gram,cross=covariance(list(range(1000)),mu,std,bias)
    matrix=torch.linalg.solve(gram+selected*eye,cross)
    payload={'source_projector_state':{k:v.cpu().clone() for k,v in ps.state_dict().items()},'x_mean':mu.cpu(),'x_scale':std.cpu(),
        'weight':matrix.cpu(),'bias':bias.cpu(),'heads':heads,'dimension':dim,'target_key':data.target,'tokens':576,
        'selected_lambda':selected,'cv_history':history,'cv_fit_images':len(train),'cv_validation_images':len(val),
        'final_training_images':1000,'source_bank_sha256':data.manifest['source_bank_sha256'],'origin':'exact KDE SPA-VL1000 real images only',
        'source_projector_frozen':True,'target_model_backward_steps':0,'fit_seconds':time.monotonic()-started}
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.incoming');torch.save(payload,tmp);tmp.replace(dest)
    (folder/'results').mkdir(exist_ok=True);(folder/'results/base_fit_summary.json').write_text(json.dumps({k:v for k,v in payload.items() if not isinstance(v,(torch.Tensor,dict))},indent=2)+'\n')
    print(f'{data.target} full-1000 ridge refit complete; lambda={selected}; no previous adapter or DG evaluation samples used.')
    del ps,matrix,gram,cross,mu,std,bias,scale,eye;gc.collect();torch.cuda.empty_cache()
    return payload
