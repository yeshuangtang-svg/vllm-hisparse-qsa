# HiSparse QSA decode fusion for vLLM

**One fewer kernel launch per eligible QSA layer.** On Qwen4-35B-A3B with BF16 HiSparse, the opt-in patch reduced paired batch time by **3.84%** and time per output token by **4.91%** across 384 three-way groups. First-token latency barely changed.

[vLLM Draft PR #77517](https://github.com/vllm-project/vllm/pull/77517) · [Patch](hisparse-qsa-decode.patch) · [Full results](EVIDENCE.md) · [Reproduction](REPRODUCE.md) · [Per-batch data](results/batches.csv) · [Matched comparisons](results/paired.csv)

## How it works

QSA selects up to 512 complete four-token blocks per query. Upstream relabels them, accounts for the open tail, then stores a logical ID row for the CUDA residency resolver. With one token per request and one consumer, the resolver can derive the IDs as it loads the selection. It also emits the virtual block IDs, positions and sequence lengths used by paged attention.

```mermaid
flowchart TD
    top["Native QSA Top-512"]
    subgraph original["Upstream HiSparse"]
        triton["Triton relabel + tail"] --> tmp["Write and reread logical IDs in HBM"]
        tmp --> resolve["CUDA residency lookup + LRU"]
    end
    subgraph optimized["Fusion enabled"]
        fused["One CUDA kernel<br/>Relabel + tail + residency lookup + LRU"]
    end
    top --> triton
    top --> fused
    resolve --> gather["Existing compact KV gather on misses"]
    fused --> gather
    gather --> attn["Paged QSA attention"]
    style tmp fill:#ffe9d9,stroke:#b44813,color:#532101
    style fused fill:#dcf6ec,stroke:#148368,color:#0d493b
```

The selector still runs at every step. Both paths retain the original eviction policy and fetch missing KV. Mixed batches, shared groups, multi-row speculative verification, draft layers, microbatches, quantized KV and FULL graphs keep the original path. Set `VLLM_QSA_FUSE_RESOLVE=1` before starting a freshly built patched worker. The default is off.

## Serving results

Three independent A800 80 GB workers shared one host. Each used TP=1, BF16 weights, KV and index cache, disk-backed PLE, asynchronous scheduling and PIECEWISE graphs. We rotated all six assignments at each of two scheduler watermarks. Each assignment used two warmups and four timed batches for each of eight workloads.

| Reference → candidate | Median batch time | Batch saved | TPOT saved | TTFT saved | Faster |
|---|---:|---:|---:|---:|---:|
| Upstream → fusion enabled | 12.335 → 11.714 s | **3.84%** | **4.91%** | 0.33% | 252/384 |
| Upstream → fusion disabled | 12.335 → 12.409 s | −0.33% | −0.37% | 0.30% | 196/384 |
| Fusion disabled → enabled | 12.409 → 11.714 s | 4.16% | 5.26% | 0.03% | 260/384 |

Each row reuses the same 384 groups. Savings use the geometric mean of the matched candidate/reference ratios. Medians describe the time distributions separately. Across four balanced rotations, batch savings vs upstream ranged from 2.83% to 5.59%.

![Paired batch and output-token savings for eight workloads](figures/serving.svg)

For eight 8,192-token requests generating 64 tokens each, TPOT increased 0.44%. This workload showed no consistent benefit. Shared-host variability remains a limitation.

## CUDA trace

![Summed GPU time for relabel and residency resolution in a separate 16-step profile](figures/trace.svg)

The standalone relabel count fell from 160 to zero. All three services recorded 160 residency calls, 160 compact gathers and 672 graph launches. Total summed GPU kernel time stayed near 126.28 ms. The trace verifies which launches disappeared. Overall savings come from the separate end-to-end measurements.

## Correctness and scope

- With canonical Top-K ordering, 224/224 output tokens and 255/255 BF16 logits tensors matched across 12 prompts. With one speculative token, 80/80 tokens and 57/57 tensors matched between switch settings.
- Same-step comparisons found no differences over 3,170 layer calls covering 150,729 cache misses. All 84 new operator cases passed. See [test limits and earlier matched failures](EVIDENCE.md#validation-commands-exact-results-and-hardware-limits).
- **Native Top-K can vary.** Upstream vs enabled matched 1,161/2,256 full sequences. Upstream vs disabled matched 1,173/2,256. Fixed-selection checks isolate the resolver. End-to-end determinism and model-wide quality equivalence remain unproven.
- The [prototype](history/) used a different upstream revision. Its 4.77% saving is historical and cannot be added to the final result.

## Inspect the data

```bash
python results/recompute.py
python figures/render.py
```

Both commands use the Python standard library. [Reproduction notes](REPRODUCE.md) include build revisions, server commands, the client and hardware limits. The independent evidence bundle is licensed under [Apache-2.0](LICENSE). The patch modifies [vLLM](https://github.com/vllm-project/vllm). AI assistance was used in development, analysis and documentation.
