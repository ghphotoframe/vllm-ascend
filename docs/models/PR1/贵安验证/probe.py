import tests.ut.conftest
import torch
import vllm.model_executor.models.bailing_moe_v3 as b
from vllm.model_executor.layers.rotary_embedding.bailing_mrope import BailingMRotaryEmbedding
from vllm_ascend.attention import mla_v1 as m
from vllm_ascend.worker.v2.attn_utils import _reshape_combined_mla_kv_cache as reshape
from vllm_ascend.models import get_mla_output_size
from types import SimpleNamespace as NS
from unittest.mock import patch
torch.manual_seed(1217)
torch.set_num_threads(2)
from vllm.model_executor.custom_op import CustomOp
with patch.object(CustomOp, "dispatch_forward", lambda self, **kw:self.forward_native):
    r=BailingMRotaryEmbedding(head_size=64,rotary_dim=64, max_position_embeddings=4096,base=6000000., is_neox_style=False, dtype=torch.float32, mrope_section=[8,12,12])
print('rope', r, r.cos_sin_cache.shape)
def gate_run(H,D,arch,nd,nt,dtype):
    impl=object.__new__(m.AscendMLAImpl)
    model=NS(architecture=arch)
    width=get_mla_output_size(model,D,H,128)
    assert H*128==width
    impl.__dict__.update(num_heads=H,v_head_dim=128,kv_lora_rank=512,use_output_gate=False,use_pcp=False,use_dcp=False,is_pcp_decode_sharded=False,enable_mlapo=False,fa_quant_layer=False,use_mla_rope=True,enable_kv_nz=False, _cache_requires_prolog_v3_writer=lambda cache:False,_uses_strided_kv_adapter=lambda:False)
    meta=NS(num_actual_tokens=nt,num_decodes=nd,num_prefills=int(nt>nd),num_decode_tokens=nd,external_flashmla=None)
    hidden=torch.randn(nt,D,dtype=dtype)
    # Causal attention for one synthetic sequence, split to test row placement only.
    q,k=torch.randn(2,H,nt,192)
    v=torch.randn(H,nt,128)
    scores=(q@k.transpose(1,2)) / (192**0.5)
    p=scores.masked_fill(torch.ones(nt,nt,dtype=torch.bool).triu(1),float('-inf')).softmax(-1)
    head=(p@v).transpose(0,1).contiguous().to(dtype)
    gate=torch.randn(H,D)/(D**0.5)
    dense=torch.randn(D,width)/(width**0.5)
    raw=(hidden.float()@gate.T).to(dtype)
    reference=torch.cat([head[:,h,:]*raw.float().sigmoid().to(dtype)[:,h,None] for h in range(H)],dim=-1).float()@dense.T
    d=object() if nd else None
    pf=NS(q_nope=None,q_pe=None,k_nope=None,k_pe=None,value=None) if nt>nd else None
    impl._mla_preprocess=lambda *args:(d,pf,None)
    impl._forward_decode=lambda *args:head[:nd].flatten(1)
    impl._forward_prefill=lambda *args:head[nd:].flatten(1)
    impl.o_proj=b._IdentityProjection()
    cache=torch.empty(1,128,1,512)
    def wrapper(pos,x):
        out=x.new_empty(nt,width)
        with patch.object(m,'_EXTRA_CTX',NS(num_tokens=nt)),patch.object(m,'maybe_save_kv_layer_to_connector'):
            result=impl.forward("layer",x,(cache,cache),meta,out)
        assert torch.equal(head.flatten(1),result)
        return result
    layer=NS(mla_attn=wrapper,g_proj=lambda x:((x.float()@gate.T).to(dtype),),replicate_g_proj=False,num_local_heads=H,v_head_dim=128,gated_attention_proj_granularity_type='head_wise',dense=lambda x:(x.float()@dense.T,))
    actual=b.BailingMoeV3MLAAttention.forward(layer,hidden,torch.arange(nt))
    assert actual.shape==(nt,D)
    torch.testing.assert_close(actual,reference,atol=0,rtol=0)
    return (actual-reference).abs().max().item()
for H,D,arch in [(4,2560,'BailingMoeV3ForCausalLM'),(8,4096,'BailingMoeV3ForCausalLM'),(8,4096,'BailingMoeV3VLForConditionalGeneration')]:
    errs=[gate_run(H,D,arch,nd,nt,dt) for dt in (torch.float32,torch.bfloat16) for nd,nt in [(0,13),(3,3),(2,13)]]
    print("PR1.3",arch,"heads",H,"cases",len(errs),"max_abs",max(errs))
def rotary():
    builder=NS(mrope=r,cos_cache=torch.empty(512,1,1,64),sin_cache=torch.empty(512,1,1,64))
    t=torch.tensor([0,1,2,127,128,129,255,4095])
    positions=torch.stack([t,torch.tensor([-3,2,-5,0,-11,3,127,768]),torch.tensor([4,-5,5,0,-127,1,2,17])])
    for pos in (positions,t):
        vals=torch.randn(t.numel(),8,64)
        key=torch.randn(t.numel(),1,64)
        refq,refk=r.forward_native(pos,vals,key)
        for use_cache in (False,True):
            cos,sin=m.AscendMLAMetadataBuilder._get_cos_and_sin(builder,pos,use_cache=use_cache)
            assert cos.shape==sin.shape==(8,1,1,64)
            torch.testing.assert_close(cos[...,32:],cos[...,:32])
            torch.testing.assert_close(sin[...,32:],sin[...,:32])
            axes=torch.tensor([1,2]*12+[0]*8)
            phase=(pos[axes,:].T if pos.ndim==2 else pos[:,None])*(1.0/(6000000.0**(torch.arange(32,dtype=torch.float32)/32)))
            cc,ss=cos[:,0,0,:32],sin[:,0,0,:32]
            dc=(phase.cos()-cc).abs().max().item()
            ds=(phase.sin()-ss).abs().max().item()
            assert dc<1e-6 and ds<1e-6
            def rotate(x):
                e,o=x[...,::2],x[...,1::2]
                return torch.stack((e*cc[:,None,:]-o*ss[:,None,:],o*cc[:,None,:]+e*ss[:,None,:]),dim=-1).flatten(-2)
            dq=(rotate(vals)-refq).abs().max().item()
            dk=(rotate(key)-refk).abs().max().item()
            assert dq<1.e-6 and dk<1.e-6
            print('PR1.4 axes',3 if pos.ndim==2 else 1,'buffer',use_cache,'max abs cos sin Q K',dc,ds,dq,dk)
rotary()
def write_pages():
    impl=object.__new__(m.AscendMLAImpl)
    H=4; eps=1e-6; gamma=torch.rand(512).bfloat16()
    impl.__dict__.update(q_lora_rank=None,kv_lora_rank=512,qk_rope_head_dim=64,dtype=torch.bfloat16,
          use_mla_rope=True,kv_a_layernorm=NS(weight=gamma,variance_epsilon=eps),num_kv_heads=1,fa_quant_layer=False,enable_kv_nz=False,
          use_pcp=False,use_dcp=False,is_pcp_decode_sharded=False,is_draft_model=False,support_fp8_attention=False,
          kv_a_proj_with_mqa=object(), fused_qkv_a_proj=None,q_a_layernorm=None,use_quant_flashmla=False,
          vllm_config=NS(model_config=NS(is_hybrid=True),cache_config=NS(block_size=128),
          scheduler_config=NS(max_num_batched_tokens=4096),compilation_config=NS(cudagraph_capture_sizes=[])))
    impl._prepare_strided_kv_workspace()
    npage,page_size=6,128
    page_bytes=3*1536*2+4*128*128*4
    shape=(npage,page_size,1)
    raw=torch.full((page_bytes*npage,),-42,dtype=torch.int8)
    views=reshape(raw,shape+(512,),shape+(64,),torch.bfloat16,page_bytes)
    expected=raw.clone()
    assert all(not t.is_contiguous() for t in views)
    def fake_writer(x,g,c,s,idx,rope,nope,**kw):
        n=x.shape[0]
        assert torch.equal(idx,torch.arange(n))
        assert rope.is_contiguous() and nope.is_contiguous()
        assert rope.size(0)==nope.size(0)==(n+127)//128
        latent=x.view(n,576)[:,:512].float()
        kv=(latent*torch.rsqrt(latent.square().mean(1,keepdim=True)+kw['epsilon']))*g.float()
        vec=x.view(n,576)[:,512:].float()
        a,b=vec[:,0::2],vec[:,1::2]
        co,si=c[:,:32],s[:,:32]
        key=torch.stack((a*co-b*si,b*co+a*si),dim=-1).flatten(1)
        nope.view(-1,512)[:n].copy_(kv)
        rope.view(-1,64)[:n].copy_(key)
    def scatter(key,value,key_cache,value_cache,slot_mapping):
        valid=slot_mapping>=0
        a,b=slot_mapping[valid]//128,slot_mapping[valid]%128
        key_cache[a,b]=key[valid]
        value_cache[a,b]=value[valid]
    # Sequence mapped to non-monotonic blocks 4, 2, 5, then 3 padding slots.
    slots=torch.tensor([4*128+i for i in range(128)]+[2*128+i for i in range(128)]+[5*128+i for i in range(5)]+[-1]*3,dtype=torch.int64)
    x=torch.randn(slots.numel(),576).bfloat16()
    cos,sin=r.select_cos_sin(torch.arange(len(slots)))
    refq,refk=r.forward_native(torch.arange(len(slots)),x[:,512:].float(),x[:,512:].float())
    refl=torch.nn.functional.rms_norm(x[:,:512].float(),(512,),gamma.float(),eps)
    values=torch.cat((refl,refk),dim=-1).bfloat16()
    for i,slot in enumerate(slots.tolist()):
        if slot<0:continue
        block,t=divmod(slot,128)
        dest=expected.view(torch.bfloat16).view(npage,-1)[block]
        dest[t*512:(t+1)*512]=values[i,:512]
        dest[128*512+t*64:128*512+(t+1)*64]=values[i,512:]
    tests=[[(264,'prefill')],[(125,'prefill'),(132,'prefill'),(1,'decode'),(1,'decode'),(1,'decode'),(4,'decode')],[(127,'prefill'),(1,'decode'),(1,'decode'),(127,'prefill'),(8,'decode')]]
    with patch.object(m.torch_npu,'npu_kv_rmsnorm_rope_cache',side_effect=fake_writer),patch.object(m.DeviceOperator,'reshape_and_cache',side_effect=scatter):
        for cases in tests:
            raw.fill_(-42)
            t=0
            for n,fn in cases:
                sl=slice(t,t+n)
                out=getattr(impl,'exec_kv_'+fn)(x[sl],cos[sl].repeat(1,2),sin[sl].repeat(1,2),views,slots[sl])
                if fn=='prefill':
                    current=torch.cat((out[1].reshape(n,512),out[0].reshape(n,64)),dim=1)
                    torch.testing.assert_close(current,values[sl],atol=0,rtol=0)
                else:
                    assert out[0] is views[1] and out[1] is views[0]
                t+=n
            print('PR1.5',cases,'rows',t,'bytes checked',expected.numel(),'different bytes',(expected!=raw).sum().item())
            assert t==len(slots) and torch.equal(expected,raw)
write_pages()
