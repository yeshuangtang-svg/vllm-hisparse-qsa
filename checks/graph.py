"""Integration check on synthetic data. No model weights or serving process required."""
import json
from collections import defaultdict
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from vllm.models.qwen4_exp.nvidia import qsa_hisparse as hs
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _topk
from vllm.v1.hisparse.runtime import HiSparseForwardState, HiSparseRuntime

torch.manual_seed(42)
n, page, size = 4, 272, 544
spec = dict(device="cuda", dtype=torch.int32)
dtype = torch.bfloat16
slots = torch.arange(n, **spec)
req = slots.roll(1)
hbt = torch.arange(1, 1+n*8, **spec).view(n,8)
dbt = hbt.clone()
first = 1 + n*8
hotbt = torch.arange(first,first+n*2,**spec).view(n,2)
host = torch.randn(first*page, 4*256, dtype=dtype).pin_memory()
q = torch.randn(n,8,64,device="cuda",dtype=dtype)
gate = torch.randn_like(q)
ws=torch.empty(1024**2,device="cuda",dtype=torch.uint8)

def build():
    rt = HiSparseRuntime.__new__(HiSparseRuntime)
    cache = torch.zeros((first+2*n,page,4*256),device="cuda",dtype=dtype)
    cache[:first].copy_(host.view(first,page,-1))
    rt.hot_units=cache.view(-1,4*256)
    rt.row_width=256
    rt.hot=NS(block_size=page*4)
    rt.residency_hot=NS(cache=cache,block_size=page,attention_block_stride=page)
    rt.residency_host_cache=host
    rt.hot_block_table=hotbt
    rt.cache_ops=torch.ops._C_cache_ops
    rt._swap_step=defaultdict(int)
    rt._swap_staged=defaultdict(bool)
    rt._layer_ready_events=defaultdict(torch.cuda.Event)
    rt.hot_buffer_stride=size
    rt.max_union_rows=513
    rt.rows_per_unit=4
    rt.request_state_indices=slots
    rt.is_group_leader=True
    buf=lambda: torch.full((n,513),-1,**spec)
    sh=NS(device_topk_rows=buf(),physical_topk_indices=buf(),swap_host_physical_rows=buf(),
            swap_device_physical_rows=buf(),swap_counts=torch.zeros(n,**spec))
    g=NS(leader=rt,followers=[],shared_topk=sh,copy_stream=torch.cuda.Stream(),
         logical_topk_ready=None,device_global_indices=torch.full((n,size),-1,**spec),
         lru_slots=torch.arange(size,device='cuda',dtype=torch.int16).repeat(n,1),
         swap_stats=torch.zeros(2,device='cuda',dtype=torch.uint64))
    rt.index_group=g
    ch=NS(runtime=rt,view=rt.hot,block_table=dbt,host_block_table=hbt,draft_layer=False,
          forward=HiSparseForwardState(decode_batch=True),all_context_pages_on_device=False)
    def standard(r,b,t,**kw):
        return rt.resolve_residency(device_handle=ch,req_id_per_token=r,block_table=b,logical_topk_indices=t,**kw)
    ch.resolve_residency=standard
    gr=NS(cache=lambda i: ch,logical_topk_indices=buf(),set_logical_topk_ready=lambda i:None)
    return gr

def attend(layer, rows, kv, md, use_prefill_config, block_table=None):
    k,v=kv.split(64,dim=-1)
    y=qsa_sparse_paged_attention(rows.query,k,v,rows.block_indices,
       md.block_table if block_table is None else block_table,rows.token_to_req,
       use_prefill_config=False, output_gate=rows.output_gate,positions=rows.positions,compress_ratio=4)
    rows.output.copy_(y)

def run(gr,flag,top,lens,mode):
    c=gr.cache(0)
    rt=c.runtime
    rt._swap_step.clear()
    v=hs.QSADecodeRows.empty(n,512,torch.device("cuda"))
    rows=hs.QSAPagedRows(q,top,lens[req.long()].long()-1,req,torch.empty_like(q),gate)
    md=hs.Qwen4ExpQSAHiSparseMetadata(num_actual_tokens=n,max_query_len=1,block_table=dbt,
        slot_mapping=slots,num_decodes=n,num_decode_tokens=n,flashinfer_prefill=None,
        seq_lens=lens,num_reqs=n,block_size=page*4,req_id_per_token=req,
        query_start_loc=torch.arange(n+1,**spec),prefill=None,decode_rows=v)
    impl=NS(kv_cache_dtype="auto",is_nvfp4=False,attend_paged=attend,kv_view=lambda t:t.view(-1,4,2,128))
    layer=NS(impl=impl,index_group=gr,indexer=NS(compress_ratio=4))
    g=rt.index_group
    c.draft_layer=mode=="draft"
    g.followers=[None] if mode=="shared" else []
    graph=hs.CUDAGraphMode.FULL if mode=="full" else hs.CUDAGraphMode.PIECEWISE
    with patch.object(hs,"_FUSED",flag),patch.object(hs,"is_forward_context_available",return_value=True),patch.object(hs,"get_forward_context",return_value=NS(cudagraph_runtime_mode=graph)),patch.object(hs,"relabel_qsa_decode_rows",wraps=hs.relabel_qsa_decode_rows) as orig:
        hs.run_hisparse_qsa_attention(impl,gr,layer,rows,md,False)
        assert orig.call_count==int(not flag or mode!="regular"),(mode,orig.call_count)
    if not torch.cuda.is_current_stream_capturing():
        assert torch.isfinite(rows.output).all()
    return (rows.output,g.shared_topk.physical_topk_indices,g.lru_slots,g.device_global_indices,rt.hot_units,g.swap_stats,v.positions,v.seq_lens,v.block_indices)


# Capture just the fused QSA segment. Stream/event control stays outside.
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    for place in ("host","mixed","device"):
        dbt.copy_(hbt)
        if place=="host": dbt.zero_()
        if place=="mixed": dbt[:,::2]=0
        a,b=build(),build()
        lens=slots+2052
        top=torch.arange(512,**spec).repeat(n,1)
        for j in range(3):
            x=run(a,False,top,lens,"regular")
            y=run(b,True,top,lens,"regular")
            assert all(torch.equal(u,v) for u,v in zip(x,y))
        graph=torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph,stream=stream):
            out=run(b,True,top,lens,"regular")
        for j in range(32):
            lens.copy_(slots+2052+j*83)
            visible=lens[req.long()]//4
            scores=torch.randn(n,1200,device="cuda")
            scores.masked_fill_(torch.arange(1200,device="cuda")>=visible[:,None],-torch.inf)
            _topk(scores,visible,2048,4,top,ws,"persistent",False)
            x=run(a,False,top,lens,"regular")
            graph.replay()
            for k,(u,v) in enumerate(zip(x,out)):
                assert torch.equal(u,v),(place,j,k)
        print(json.dumps(dict(placement=place,cuda_graph_replays=32,matched_rows=128,stats=x[5].tolist())),flush=True)
