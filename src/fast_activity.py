"""Optional, locally calibrated CPU approximate VideoMAE inference.

The original checkpoint and tuned classifier are kept unchanged on disk. A
sparse patch projection preserves original positions and the first token;
fused attention and dynamic INT8 weight quantization reduce CPU work. This is
an approximate inference profile, never a newly trained/validated detector.
"""
import json
import os
import platform
from importlib.metadata import version as package_version
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import activity_model as ai

ROOT=Path(__file__).resolve().parents[1]
PROFILE=ROOT/'runtime'/'cpu_profile.json'
REPORT=ROOT/'reports'/'EdgeVision_CPU_optimization.json'
IMPLEMENTATION='sparse-qkv-int8-v1'
PROFILES=(
    {'id':'motion32','grid':2,'selection':'motion'},
    {'id':'pool72','grid':3,'selection':'pool'},
    {'id':'motion72','grid':3,'selection':'motion'},
    {'id':'grid128','grid':4,'selection':'grid'},
    {'id':'motion128','grid':4,'selection':'motion'},
    {'id':'pool128','grid':4,'selection':'pool'},
    {'id':'pool200','grid':5,'selection':'pool'},
    {'id':'grid392','grid':7,'selection':'grid'},
    {'id':'dense1568','grid':14,'selection':'grid'},
)


def identity():
    return {'implementation':IMPLEMENTATION,'model':ai.HASHES['model.safetensors'],
            'head':ai.HEAD_HASH,'machine':platform.machine(),
            'processor':platform.processor(),'logical_cpus':os.cpu_count(),'torch':package_version('torch')}


def profile(allow_experimental=False):
    """Only profiles saved by the local calibration are automatically selected."""
    try:
        data=json.loads(PROFILE.read_text(encoding='utf-8'))
        if data.get('identity')!=identity() or (data.get('approved') is not True and not allow_experimental):
            return None
        if not any(all(data.get(k)==p[k] for k in ('id','grid','selection')) for p in PROFILES):
            return None
        if data.get('quantized') not in (True,False) or not 1<=int(data['threads'])<=max(1,os.cpu_count() or 1):
            return None
        if not ai.ROOT.joinpath('model.safetensors').is_file() or not ai.ROOT.joinpath('head.safetensors').is_file():return None
        return data
    except (OSError,ValueError,TypeError,KeyError):
        return None


def profile_key(p):
    if not p:return 'dense-v1'
    return f"{IMPLEMENTATION}-{p['id']}-{'int8' if p['quantized'] else 'fp32'}-{p.get('engine') or 'native'}"


def label(p):
    if not p:return 'VideoMAE V1 + tuned head · full precision'
    return f"VideoMAE CPU {('INT8' if p['quantized'] else 'FP32')} · {min(1568,p['grid']*p['grid']*8+1)} max tokens · approximate"


def load_original(threads):
    import torch
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
    ai.verify();head=ai.verify_head()
    torch.set_num_threads(int(threads))
    processor=VideoMAEImageProcessor.from_pretrained(str(ai.ROOT),local_files_only=True)
    model,info=VideoMAEForVideoClassification.from_pretrained(str(ai.ROOT),local_files_only=True,use_safetensors=True,output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise ValueError('Incomplete checkpoint load')
    if abs(sum(p.numel() for p in model.parameters())-303870000)>100000:
        raise ValueError('Unexpected checkpoint size')
    model.classifier.load_state_dict({'weight':torch.from_numpy(head['weight'].copy()),
                                      'bias':torch.from_numpy(head['bias'].copy())},strict=True)
    return processor,model.eval()


def fuse_attention(model):
    """Use a fused QKV matmul and SDPA. Fused QKV is safe for dynamic quantization.

    Transformers 4.55 VideoMAE uses functional linear calls on q/k/v weights,
    so directly quantizing its original modules would break the forward pass.
    """
    import torch
    from torch import nn
    from torch.nn import functional as F
    class FusedAttention(nn.Module):
        def __init__(self, old):
            super().__init__()
            self.num_heads=old.num_attention_heads
            self.head_dim=old.attention_head_size
            hidden=old.query.in_features
            out=old.query.out_features
            self.qkv=nn.Linear(hidden,3*out,bias=True)
            with torch.no_grad():
                self.qkv.weight.copy_(torch.cat([old.query.weight,old.key.weight,old.value.weight],dim=0))
                z=torch.zeros(out,dtype=old.query.weight.dtype)
                self.qkv.bias.copy_(torch.cat([old.q_bias if old.q_bias is not None else z,z,
                                               old.v_bias if old.v_bias is not None else z]))
        def forward(self,hidden_states,head_mask=None,output_attentions=False):
            if head_mask is not None or output_attentions:
                raise ValueError('CPU profile supports inference without attention inspection')
            b,n,_=hidden_states.shape
            q,k,v=self.qkv(hidden_states).reshape(b,n,3,self.num_heads,self.head_dim).permute(2,0,3,1,4).unbind(0)
            x=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=False)
            return (x.transpose(1,2).reshape(b,n,self.num_heads*self.head_dim),)
    for layer in model.videomae.encoder.layer:
        layer.attention.attention=FusedAttention(layer.attention.attention)
    return model.eval()


def quantize(model,engine=None):
    import torch
    supported=torch.backends.quantized.supported_engines
    engine=engine or next((e for e in ('x86','fbgemm','onednn') if e in supported),None)
    if engine not in supported or engine in (None,'none'):
        raise RuntimeError('No supported Intel CPU dynamic quantization backend')
    torch.backends.quantized.engine=engine
    torch.ao.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8,inplace=True)
    return model.eval(),engine


def patch_tokens(model,pixels,grid,selection):
    """Project only selected/merged original patch pixels, retaining their original positions."""
    import torch
    from torch.nn import functional as F
    emb=model.videomae.embeddings
    pe=emb.patch_embeddings
    tube=pe.tubelet_size;ph,pw=pe.patch_size
    b,t,c,h,w=pixels.shape
    if b!=1 or t%tube or h%ph or w%pw:
        raise ValueError('Unexpected video patch shape')
    nt,nh,nw=t//tube,h//ph,w//pw
    if grid>min(nh,nw):raise ValueError('Grid too large for source patch lattice')
    if grid==nh==nw and selection=='grid':return emb(pixels,None)
    # [B, temporal patch, y, x, C, tube, ph, pw]. This is an unfolded view.
    patches=pixels.permute(0,2,1,3,4).unfold(2,tube,tube).unfold(3,ph,ph).unfold(4,pw,pw).permute(0,2,3,4,1,5,6,7)
    # Keep the original first token exactly, since this checkpoint pools token 0.
    ids=[0];vectors=[patches[0,0,0,0].reshape(-1)]
    ey=np.linspace(0,nh,grid+1,dtype=int)
    ex=np.linspace(0,nw,grid+1,dtype=int)
    if selection=='motion':
        # Low-cost motion saliency guides which patch to keep; it never labels an incident.
        g=pixels[0].mean(1)
        intra=(g[1::2]-g[::2]).abs()
        cross=(g[2::2]-g[1:-1:2]).abs()
        motion=intra.clone()
        if nt>1:motion[1:]+=cross
        sal=motion.reshape(nt,nh,ph,nw,pw).mean((2,4))
    for it in range(nt):
        for iy in range(grid):
            for ix in range(grid):
                y0,y1=int(ey[iy]),int(ey[iy+1]);x0,x1=int(ex[ix]),int(ex[ix+1])
                yy,xx=(y0+y1-1)//2,(x0+x1-1)//2
                if selection=='motion':
                    cell=sal[it,y0:y1,x0:x1]
                    k=int(cell.argmax())
                    yy,xx=y0+k//(x1-x0),x0+k%(x1-x0)
                idx=it*nh*nw+yy*nw+xx
                if idx==0 and selection!='pool':continue
                if selection=='pool':
                    vec=patches[0,it,y0:y1,x0:x1].mean((0,1)).reshape(-1)
                else:
                    vec=patches[0,it,yy,xx].reshape(-1)
                ids.append(idx);vectors.append(vec)
    vecs=torch.stack(vectors).unsqueeze(0)
    projection=pe.projection
    tokens=F.linear(vecs,projection.weight.flatten(1),projection.bias)
    pos=emb.position_embeddings[:,ids].to(dtype=tokens.dtype,device=tokens.device)
    return tokens+pos


def sparse_logits(model,pixels,p):
    hidden=patch_tokens(model,pixels,int(p['grid']),p['selection'])
    encoded=model.videomae.encoder(hidden,head_mask=[None]*len(model.videomae.encoder.layer),
                                  output_attentions=False,output_hidden_states=False,return_dict=True)[0]
    if model.videomae.layernorm is not None:encoded=model.videomae.layernorm(encoded)
    feature=model.fc_norm(encoded.mean(1)) if model.fc_norm is not None else encoded[:,0]
    return model.classifier(feature),feature


def pixels_for(processor,frames):
    pix=processor([cv2.cvtColor(x,cv2.COLOR_BGR2RGB) for x in frames],return_tensors='pt').pixel_values
    if tuple(pix.shape)!=(1,16,3,224,224):raise ValueError('Unexpected input shape')
    return pix


def predict_with(processor,model,frames,p=None,embedding=False):
    import torch
    start=time.perf_counter()
    with torch.inference_mode():
        pixels=pixels_for(processor,frames)
        if p:
            logits,feature=sparse_logits(model,pixels,p)
        else:
            logits=model(pixel_values=pixels).logits
            feature=None
        scores=logits.float().softmax(-1)[0].cpu().numpy()
        feature=feature[0].float().cpu().numpy() if embedding and feature is not None else None
    if scores.shape!=(8,) or not np.isfinite(scores).all() or not np.isclose(scores.sum(),1,atol=1e-4):
        raise ValueError('Invalid model scores')
    return scores,feature,time.perf_counter()-start


@lru_cache(maxsize=1)
def _runtime(key,threads,quantized,engine,weights_version):
    processor,model=load_original(threads)
    fuse_attention(model)
    if quantized:model,_=quantize(model,engine)
    return processor,model


def load_runtime(p):
    return _runtime(profile_key(p),int(p['threads']),bool(p['quantized']),p.get('engine'),ai.version())


def predict_runtime(p,frames,*,embedding=False):
    processor,model=load_runtime(p)
    return predict_with(processor,model,frames,p,embedding)
