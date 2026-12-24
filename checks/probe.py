"""Isolate persistent Top-K from HiSparse using identical, immutable scores."""
import hashlib
import json

import torch
import vllm._C
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _topk

def digest(x):
    return hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()

def main():
    gen = torch.Generator().manual_seed(28)
    workspace = torch.empty(1024**2, device="cuda", dtype=torch.uint8)
    for n in (512, 513, 768, 2048, 4096, 8192):
        for tied in (False, True):
            vals = torch.stack([torch.randperm(n, generator=gen) for _ in range(8)])
            scores = ((vals+13)//32 if tied else vals).float().cuda()
            logits = torch.nn.functional.pad(scores, (0, -n % 4), value=-torch.inf)
            valid = torch.full((8,), n, device="cuda", dtype=torch.int32)
            results = torch.empty((64, 8, 512), device="cuda", dtype=torch.int32)
            original = digest(logits)
            for out in results.unbind():
                _topk(logits,valid,2048,4,out,workspace,"persistent",False)
            assert digest(logits)==original
            ref = scores.argsort(descending=True,stable=True)[:,:512]
            assert all(torch.equal(ref,scores.argsort(descending=True,stable=True)[:,:512]) for _ in range(8))
            y=results.cpu().long()
            ordered=y.sort(dim=-1).values
            assert (y>=0).all() and (y<n).all() and (ordered.diff(dim=-1)>0).all()
            selected=scores.cpu().expand(64,-1,-1).gather(-1,y).sort(dim=-1).values
            correct=scores.gather(-1,ref).sort(dim=-1).values.cpu()
            assert (selected==correct).all()
            hashes=[digest(v) for v in y]
            sets=[digest(v) for v in ordered]
            print(json.dumps(dict(visible=n,ties=tied,inputs=original,repeats=len(y),
              orders=len(set(hashes)),sets=len(set(sets)),all_scores_correct=True,
              rows_order_changed=int((y[1:]!=y[0]).any(-1).sum()),
              rows_set_changed=int((ordered[1:]!=ordered[0]).any(-1).sum()),
              comparisons=63*8,stable_control=True,order_sha=hashes,set_sha=sets)),flush=True)

if __name__=="__main__":
    main()
