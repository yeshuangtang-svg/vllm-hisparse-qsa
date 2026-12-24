# QSA decode fusion · detailed results

## Results on Qwen4-35B-A3B

With fusion enabled, **batch wall time fell by 3.84% and time per output token (TPOT) by 4.91%** relative to unmodified vLLM HiSparse at `b279cf7c8569d3ac85256a5d38aac2dae352a472`. Time to first token (TTFT) changed little. The same patch with fusion disabled provides a second control.

| Reference → candidate | Median batch time | Batch time saved | TPOT saved | TTFT saved | Candidate faster |
|---|---:|---:|---:|---:|---:|
| Upstream → fusion enabled | 12.335 → 11.714 s | **3.84%** | **4.91%** | 0.33% | 252/384 |
| Upstream → fusion disabled | 12.335 → 12.409 s | −0.33% | −0.37% | 0.30% | 196/384 |
| Fusion disabled → enabled | 12.409 → 11.714 s | 4.16% | 5.26% | 0.03% | 260/384 |

All rows use the **same 384 matched groups**. Each group ran three independent streaming servers simultaneously on three A800 80 GB GPUs, one GPU per server. Each workload contributed 48 groups. We rotated the three builds/settings through all six GPU assignments at each of two scheduler watermarks. Across four balanced three-assignment cycles, batch savings vs upstream ranged from 2.83% to 5.59%.

Savings are `100 × (1 − geometric mean(candidate / reference))` over pairs. The time columns show each implementation’s median separately. Per-batch TPOT and TTFT use the median across requests. Negative savings indicate a slowdown.

**Where it helps.** One 16,392-token request generating 224 tokens saved 6.02% in batch time. For eight 8,192-token requests generating only 64 tokens each, batch savings were 0.29% and TPOT increased by 0.44%. The latter workload showed no consistent benefit.

### What changed in the CUDA trace?

In a separate 16-step decode window after an 8,192-token prompt, the final patch removed **160 standalone launches** across ten QSA layers. The fused CUDA specialization ran on every eligible layer. The compact gather and graph replay counts stayed the same.

| Operation, 16 steps | Upstream | Fusion disabled | Fusion enabled |
|---|---:|---:|---:|
| Standalone relabel launches | 160 | 160 | **0** |
| Residency resolver launches | 160 | 160 | 160 |
| Compact gather launches | 160 | 160 | 160 |
| CUDA graph launches | 672 | 672 | 672 |
| All GPU kernel launches | 17,440 | 17,440 | 17,280 |
| Summed relabel + resolver GPU time | 1.467 ms | 1.450 ms | 1.017 ms |

Total summed GPU kernel time was nearly unchanged (126.282 ms upstream and 126.284 ms with fusion). The trace verifies the removed launches. It cannot attribute the entire wall-time gain to GPU execution. All serving timings used separate processes with profiling and validation hooks off.

### Correctness and fallback

With a stable Top-K tie-break and canonical block order, upstream and the enabled patch produced **224/224 matching token IDs** and **255/255 bitwise-identical BF16 logits tensors** across 12 prompts of 255–32,736 tokens. The comparison on the patched build with the switch off vs on gave the same result. The tensor count includes intermediate prefill calls.

| Check | Observed result |
|---|---|
| Live decode, same selections and initial cache state | 3,170 layer comparisons, 150,729 cache misses counted, zero differences in attention output, row metadata, residency, LRU or counters |
| One speculative token (MTP), fusion off vs on, stable selection | 80/80 tokens and 57/57 logits tensors matched. Multi-row verification kept the original path. Eligible single-row calls still fused. |
| Fallback and recovery | FP8 tiny-model startup took the original path. All three diagnostic services accepted a new request after the client disconnected mid-stream. |
| Identical native Top-K tensor supplied to both paths | 36/36 synthetic attention steps matched, including 27 fused steps and 9 fallback checks for draft layers, shared groups and FULL graph dispatch |
| Explicitly captured segment vs eager reference | 96/96 replays matched over 384 rows |
| New GPU operator tests | 84/84 passed. The broader regression and SM80 limits are detailed below. This study used local validation. |

**Native Top-K can vary across independent runs.** In timed serving, upstream and fusion agreed on the first token for 2,231/2,256 requests and on the entire sequence for 1,161/2,256. Even upstream vs fusion disabled agreed on only 1,173/2,256 complete sequences. The fixed-selection checks isolate the resolver. They do not establish deterministic generation or model-wide quality equivalence.



## Final patch by workload, scheduler watermark and GPU rotation

Three single-GPU A800 services shared one host. Each used BF16 weights, KV and index cache, TP=1, SSD PLE, asynchronous scheduling, PIECEWISE graphs, 1,408 MiB GPU KV memory and a 16 GiB host pool. The context limit was 32,768 tokens with a 2,048-token batch budget and up to eight sequences. We disabled prefix caching, used fixed code token IDs and requested greedy, fixed-length streaming generation. Each assignment ran two warmups and four timed batches per workload, for 1,152 timed batches and 576 warmups overall.

Each row compares unmodified upstream with the final patch enabled. Input ranges show the shortest and longest prompt in a batch. Output length is per request.

| Requests × input tokens | Output | Upstream | Fusion enabled | Batch time saved | TPOT saved | Fusion faster |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 16,392 | 224 | 10.527 s | 9.925 s | 6.02% | 7.26% | 34/48 |
| 4 × 96–768 | 144 | 6.013 s | 5.830 s | 4.19% | 4.50% | 29/48 |
| 8 × 528–11,776 | 96 | 12.502 s | 11.927 s | 4.57% | 5.28% | 31/48 |
| 6 × 9,216 | 144 | 14.260 s | 13.480 s | 2.20% | 2.94% | 28/48 |
| 4 × 8,192–14,336 | 192 | 13.211 s | 12.300 s | 5.86% | 8.54% | 35/48 |
| 8 × 512–16,000 (staggered) | 112 | 16.517 s | 15.779 s | 4.14% | 7.05% | 38/48 |
| 8 × 512 | 96 | 4.717 s | 4.445 s | 3.33% | 3.83% | 32/48 |
| 8 × 8,192 | 64 | 13.426 s | 13.555 s | 0.29% | −0.44% | 25/48 |

| Scheduler watermark | Batch time saved | TPOT saved | Faster groups | Preemptions per implementation |
|---|---:|---:|---:|---:|
| 0.2 | 4.22% | 5.11% | 131/192 | 0 |
| 0 | 3.46% | 4.70% | 121/192 | 336 |

With watermark zero, batch time increased 0.09% on 8 × 512 and 0.41% on 8 × 8,192. All measurements, including preemptions, are retained. Rotation mitigates fixed GPU bias, but the services still share a host. The disabled control does not rule out a small overhead.



## Earlier prototype vs its own upstream baseline

The earlier implementation issued the lower-level call directly from QSA. The current patch routes it through the HiSparse runtime. These studies used the same eight workloads but different upstream revisions, third arms and sample counts. There was no head-to-head run between the two implementations.

| Implementation vs its own upstream | Base | Pairs | Batch time saved | TPOT saved | TTFT saved |
|---|---|---:|---:|---:|---:|
| Earlier prototype | `ae8da82e9` | 768 | 4.77% | 5.83% | 0.18% |
| Final patch | `b279cf7c8` | 384 | 3.84% | 4.91% | 0.33% |

The prototype’s separate trace also removed 160 launches, reducing combined relabel and resolution GPU time from 1.465 to 1.065 ms. Its same-step serving checks found zero mismatches in 6,290 calls, including host misses.

Historical median batch times and savings against upstream `ae8da82e94a485c85f0cf3fa6baefc18d2d2a649` follow.

| Requests × input tokens | Output | Upstream HiSparse | Fused prototype | Batch time saved | TPOT saved | Fusion faster |
|---|---:|---:|---:|---:|---:|---:|
| **All eight workloads** | **Varies** | **12.760 s** | **12.247 s** | **4.77%** | **5.83%** | **564/768** |
| 1 × 16,392 | 224 | 10.838 s | 10.145 s | 7.15% | 8.81% | 73/96 |
| 4 × 96–768 | 144 | 6.280 s | 5.663 s | 8.82% | 9.32% | 79/96 |
| 8 × 528–11,776 | 96 | 12.825 s | 12.212 s | 4.91% | 5.24% | 75/96 |
| 6 × 9,216 | 144 | 14.756 s | 13.999 s | 4.44% | 5.83% | 75/96 |
| 4 × 8,192–14,336 | 192 | 13.431 s | 13.013 s | 3.76% | 5.63% | 66/96 |
| 8 × 512–16,000 (staggered) | 112 | 16.767 s | 16.071 s | 3.43% | 5.30% | 73/96 |
| 8 × 512 | 96 | 4.761 s | 4.497 s | 3.13% | 3.94% | 61/96 |
| 8 × 8,192 | 64 | 13.689 s | 13.210 s | 2.34% | 2.36% | 62/96 |

The historical crossover study comprised 980 groups and 2,940 timed batches, excluding warmups. It included 768 primary groups, 180 switch controls and 32 groups with three unmodified services. At each watermark we tested all six assignments of the three implementations to the GPUs. The variant with extra tensor-view reuse was 0.51% slower than fusion alone in a direct paired comparison, so we left that change out.

| Primary study | Pairs | Batch time saved | TPOT saved | Preemptions per implementation |
|---|---:|---:|---:|---:|
| Watermark 0.2 | 384 | 4.79% | 5.89% | 0 |
| Watermark 0 | 384 | 4.75% | 5.76% | 672 |

With watermark zero, the fused prototype was **0.20% slower** on 8 × 512. Across four balanced rotation cycles, pooled batch savings ranged from 3.55% to 5.94%. The median spread between fastest and slowest unmodified services was 15.26% at the start and 12.58% at the end. Rotation reduces fixed GPU bias, but shared-host noise remains.

The three comparisons below use the same 180 control groups. All time savings are relative to the named reference.

| Reference | Compared implementation | Batch time saved | TPOT saved | Compared implementation faster |
|---|---|---:|---:|---:|
| Upstream HiSparse | Patched, fusion disabled | 0.34% | 0.70% | 88/180 |
| Upstream HiSparse | Patched, fusion enabled | 4.60% | 5.72% | 125/180 |
| Patched, fusion disabled | Patched, fusion enabled | 4.28% | 5.05% | 122/180 |

The disabled path was 2.30% slower in the first half and 2.90% faster in the second. This control cannot establish zero overhead. In an earlier sequential-launch experiment, the fused prototype was 1.29% slower in a load-matched subset of 63 pairs. Host load drift motivated the simultaneous crossover design.



## Where did the savings come from? Earlier ablations and same-engine tests

These development experiments report the **median of paired percentage savings**. The crossover study above uses geometric means. The studies used different revisions and workloads, so their percentages cannot be added.

In 13 scenarios, each row below uses 126 pairs across the same scenarios and compares against both optimizations disabled. Bootstrap intervals resample scenarios, then pairs within each scenario.

| Change enabled | Batch time saved | Bootstrap interval | TPOT saved | Faster pairs |
|---|---:|---:|---:|---:|
| Metadata and slice reuse only | 1.27% | −0.23% to 2.28% | 1.52% | 76/126 |
| Relabel and residency fusion only | **2.98%** | **1.10% to 4.11%** | **3.50%** | **89/126** |
| Both changes | 3.46% | 2.10% to 4.94% | 4.20% | 94/126 |

Fusion alone produced a measurable improvement. Adding metadata reuse to fusion saved another 0.94% in a direct comparison, with an interval spanning −0.81% to 1.80%. The full serving improvement also includes changes to launch and stream handling.

In separate runs, we alternated the optimization on and off between batches within one engine.

| Workload | Batch time saved | TPOT saved | Faster pairs |
|---|---:|---:|---:|
| 12 serving scenarios | 2.29% | 3.64% | 136/144 |
| High-load repeat | 5.16% | 6.24% | 32/40 |
| Watermark 0.2 repeat | 5.11% | 7.23% | 41/50 |
| Held-out workloads, earlier variant with a direct split-K call | 3.77% | 4.72% | 67/70 |
| Earlier prototype, synchronous scheduling | 0.55% | 0.21% | 32/60 |
| Earlier prototype, one speculative token | −0.83% | −1.04% | 19/40 |

The synchronous and speculative tests did not establish a reliable benefit. The fast path excludes multi-row speculative verification.



## Microbenchmark by host-page fraction

CUDA events timed relabeling, resolution and compact gather together on synthetic inputs. Each placement used 216 pairs covering 1, 4 and 8 query rows and sequence lengths of 2,051, 8,193 and 16,385. Host-page fraction describes the target placement. The observed miss rate can differ. Time is the median per invocation.

```text
Target host pages      Time per invocation (█ ≈ 10 µs)
  0%   Upstream  ███████████                      113.92 µs
       Fused     █████                             51.71 µs
 50%   Upstream  ███████████████████              189.78 µs
       Fused     █████████████████                168.87 µs
100%   Upstream  ███████████████████████████████  312.92 µs
       Fused     █████████████████████████████    292.95 µs
```

The median paired savings were 54.03%, 10.02% and 6.13%, respectively. Both paths still fetch missing KV. The benefit shrinks as more of the timed work goes into gather. These figures apply only to the measured segment.



## Native Top-K variability, generation agreement and a minimal reproducer

The final serving run used the native selector for all three timing arms.

| Independent services, final study | First token matched | Complete sequence matched |
|---|---:|---:|
| Upstream vs fusion enabled | 2,231/2,256 | 1,161/2,256 |
| Upstream vs fusion disabled | 2,225/2,256 | 1,173/2,256 |
| Fusion disabled vs enabled | 2,230/2,256 | 1,183/2,256 |

For the separate fixed-selection check, stable descending score order breaks ties by block ID. Selected IDs are then sorted by block ID before attention. We hashed the full logits tensors (248,320 vocabulary entries per row) and compared shape, finiteness, token IDs and chosen-token log probabilities. The maximum selected-token log-probability difference was zero. The serving shadow check used native selections and restored cache mappings, LRU and counters before running the reference on the same rows.

The resolver preserves the order it receives. We isolated the unmodified persistent Top-K operator on SM80 and ran it 64 times per fixed batch of eight rows. Each entry counts distinct ordered ID tensors and distinct tensors after sorting the IDs within each row.

| Visible complete blocks | Scores | Upstream orders / sets | Earlier patched build orders / sets | Final patched build orders / sets |
|---:|---|---:|---:|---:|
| 512 | Distinct | 1 / 1 | 1 / 1 | 1 / 1 |
| 513 | Distinct | 62 / 1 | 62 / 1 | 62 / 1 |
| 513 | Ties at cutoff | 59 / 3 | 61 / 3 | 63 / 3 |
| 2,048 | Distinct | 64 / 1 | 64 / 1 | 64 / 1 |
| 2,048 | Ties at cutoff | 64 / 63 | 64 / 62 | 64 / 64 |

At 513 complete blocks, the same 512 IDs came back in different orders even with distinct scores. This can change the order of floating-point reductions. With ties at the cutoff, different blocks can be selected. Across six widths from 512 to 8,192, every row returned 512 distinct in-range IDs with the correct score multiset. Stable sorting was used only for validation.

| Historical serving comparison | First token matched | Complete sequence matched |
|---|---:|---:|
| Upstream vs fused prototype, all eight workloads | 4,466/4,512 | 2,316/4,512 |
| Upstream vs fused prototype, four shared workloads | 2,194/2,208 | 1,211/2,208 |
| Upstream vs upstream, same four workloads | 544/552 | 309/552 |
| Separate staggered 16K test, native selection | 60/64 | 26/64 |
| Same staggered 16K test, fixed selection | 64/64 | 64/64 |

The upstream control reuses requests in pairwise comparisons. The separate 16K test used stable selection with a canonical block order for the fixed run. These observations identify a source of variation before residency resolution. They do not explain every serving difference or establish full-vocabulary quality equivalence.

**Minimal order probe on an unpatched SM80 build.** Counts vary by run. To introduce ties at the cutoff, replace the scores with `((scores + 13) // 32).float()` before padding.

```python
import torch
import vllm._C

gen = torch.Generator().manual_seed(28)
scores = torch.stack([torch.randperm(513, generator=gen) for _ in range(8)]).float()
x = torch.nn.functional.pad(scores, (0, 3), value=-torch.inf).cuda()
lengths = torch.full((8,), 513, dtype=torch.int32, device="cuda")
out = torch.empty((64, 8, 512), dtype=torch.int32, device="cuda")
workspace = torch.empty(1024**2, dtype=torch.uint8, device="cuda")
for ids in out.unbind():
    torch.ops._C.persistent_topk(x, lengths, ids, workspace, 512, x.size(1))
y = out.cpu().long()
assert ((y >= 0) & (y < 513)).all()
assert (y.sort(-1).values.diff(dim=-1) > 0).all()
got = scores.expand(64, -1, -1).gather(2, y).sort(-1).values
assert (got == scores.topk(512).values.flip(-1)).all()
print(y.unique(dim=0).size(0), y.sort(-1).values.unique(dim=0).size(0))
```


## Validation commands, exact results and hardware limits

The added tests cover three consecutive steps with host, GPU and mixed placement, shuffled request and slot maps, open tails and invalid arguments. They check virtual metadata, physical indices, valid swap entries, cache contents, counters and LRU state. The patch registers them in the Qwen4Exp NVIDIA Buildkite job.

From a source build with the patched CUDA extension, run the following on an A800 (SM80). For the clean upstream build, skip the new-file-only command, remove `"$f"` from the suite and unset the flag.

```bash
export VLLM_QSA_FUSE_RESOLVE=1
f=tests/models/qwen4_exp/test_hisparse_fused_resolve.py
python -m pytest -q -rs --disable-warnings --maxfail=6 "$f"
python -m pytest -q -rs --disable-warnings --maxfail=6 -k hisparse \
    tests/models/qwen4_exp/test_qsa_reference.py \
    tests/v1/attention/test_sparse_mla_backends.py \
    tests/v1/kv_connector/unit/test_hisparse_stats.py \
    tests/v1/kv_connector/unit/test_hisparse_connector.py \
    tests/v1/core/test_prefix_caching.py "$f"
VLLM_QSA_FUSE_RESOLVE=0 python -m pytest -q -rs --disable-warnings --maxfail=6 \
    -k 'test_qsa_decode_selection_correctness or test_qsa_hisparse_decode_relabel_matches_paged_attention or test_qsa_split_selection_correctness' \
    tests/models/qwen4_exp/test_qsa_reference.py
```

```text
New cases, final acceptance on b279cf7c8
84 passed in 51.22s

Earlier matched regression runs follow.

HiSparse regression, upstream
2 failed, 180 passed, 8 skipped, 2504 deselected, 2 xfailed, 26 warnings in 324.14s (0:05:24)
HiSparse regression, patched
2 failed, 264 passed, 8 skipped, 2504 deselected, 2 xfailed, 26 warnings in 411.08s (0:06:51)

Additional QSA selection tests, upstream
5 failed, 10 passed, 129 deselected, 23 warnings in 31.38s
Additional QSA selection tests, patched
5 failed, 10 passed, 129 deselected, 27 warnings in 34.95s
```

The full-model serving, profiler, new operator tests, FP8 dispatch, native Top-K probe and segment checks used the final base. We reused the linked SM80 extensions from `87ed82ecf` after verifying that only a GLM recipe and PaddleOCR code changed upstream and that the patch was byte-identical. The broader regression started on `76789fe9b6193ef4d24b2fbe0c941066d6548b11` using an incremental build. The relevant sources and tests are identical on the final base. An unrelated MiniMax object was still cached for that run. The patched selection comparison and BF16 startup were also repeated after the final link. The full shared suite was not repeated on the last two unrelated upstream changes.

Both builds failed the same two HiSparse cases. The FP8 startup test requested 72.91 GiB with 10.05 GiB free. Its tiny model passed separately on both builds with in-process execution and a 0.08 GPU memory fraction. The BF16 tiny model entered the fused path and FP8 stayed on the fallback. Passing the one-token MTP serving check does not cover the existing `long_mtp` case, which needs 170,020 bytes of shared memory per block, above the A800 limit of 166,912.

Five additional FP8 selection cases failed to compile on both builds because Triton lacks `fp8e4nv` support on SM80. These checks still need a dedicated GPU with sufficient shared memory and native FP8 support. Local pre-commit checks and `git apply --check` passed.
