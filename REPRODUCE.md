# Reproduce the QSA decode comparison

## 1. Inspect the measured run

The harness used Qwen4-35B-A3B BF16 with disk-backed PLE on three NVIDIA A800-SXM4 80 GB GPUs, one per independent service. Python 3.14.10, PyTorch 2.14.0+cu126, CUDA toolkit 12.8, SM80. The measurement base was [b279cf7c8](https://github.com/vllm-project/vllm/commit/b279cf7c8569d3ac85256a5d38aac2dae352a472). The publication branch starts from `7e83be08f8a027f7f3ada144ba403fb658e74424`. The nine-file diff is identical. The published base was checked for applicability, with no second timing run.

From this repository, run `python results/recompute.py` to verify the matched tables. The 1,728 rows in [batches.csv](results/batches.csv) include 576 warmup batches (negative repetition numbers). The three contrasts in [paired.csv](results/paired.csv) share 384 groups. Group by period, workload and repetition. Batch duration is in seconds. TTFT and TPOT are per-batch medians of request latencies in milliseconds. P95 ITL is the median of per-request P95 token intervals. [Logit digests](results/logit_checks.jsonl) exclude raw logits and prompt data.

## 2. Build independent vLLM environments

Use a fresh, CUDA-compatible development environment per checkout. See [vLLM source build instructions](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/). Rebuild the CUDA extension in the patched checkout. A stock wheel lacks the optional resolver arguments.

```bash
export LAB="$PWD"
export BASE=b279cf7c8569d3ac85256a5d38aac2dae352a472
export ROOT="$(mktemp -d)"
git clone --filter=blob:none https://github.com/vllm-project/vllm.git "$ROOT/upstream"
git -C "$ROOT/upstream" checkout --detach "$BASE"
git -C "$ROOT/upstream" worktree add --detach "$ROOT/patched" "$BASE"
git -C "$ROOT/patched" apply --check "$LAB/hisparse-qsa-decode.patch"
git -C "$ROOT/patched" apply "$LAB/hisparse-qsa-decode.patch"
sha256sum "$LAB/hisparse-qsa-decode.patch"
# b3ce31f7bda753b7e73bad67c7b001287bc6917f82e60736c5b87c756c109b24
```

Use the matching vLLM build and test dependencies. One source-build route with compatible Torch and CUDA installed is `uv pip install --no-build-isolation -e .` from each checkout. Verify that `python -c 'import vllm._C; print(vllm._C.__file__)'` resolves to the intended extension. In the patched checkout run

```bash
export VLLM_QSA_FUSE_RESOLVE=1
python -m pytest -q -rs --disable-warnings --maxfail=6 tests/models/qwen4_exp/test_hisparse_fused_resolve.py
# 84 passed in 51.22s
export PYTHONPATH="$PWD"
python "$LAB/checks/replay.py"
python "$LAB/checks/graph.py"
python "$LAB/checks/probe.py"
VLLM_ENABLE_V1_MULTIPROCESSING=0 python "$LAB/checks/tiny.py" fp8_e4m3
```

The synthetic fixtures use real CUDA operators, with test-only forward contexts for dispatch. The graph check explicitly captures a segment. The FP8 tiny-model check verifies fallback dispatch only. The [extended report](EVIDENCE.md) records earlier common regression failures and the limits of SM80.

## 3. Run the serving crossover

Set `MODEL` to the local BF16 checkpoint configured for vLLM disk-backed PLE. Keep the checkpoint, storage, GPU assignment and CPU allocation consistent. For the first placement, run each command in a separate terminal using the indicated environment.

```bash
# Upstream environment, GPU 0
python "$LAB/bench/serve.py" "$MODEL" 0 0
# Patched environment with fusion on, GPU 2
python "$LAB/bench/serve.py" "$MODEL" 0 2
# Patched environment with fusion off, GPU 3
python "$LAB/bench/serve.py" "$MODEL" 0 3
```

Append `--print-only` to inspect the full CLI and required build before each launch. The second positional argument is the zero-based period. The third is the logical GPU slot. The launcher sets the switch before worker startup. Choose the unmodified or rebuilt environment separately for every slot in [schedule.json](bench/schedule.json). The `--gpu` and `--port` options remap hardware and local endpoints. The raw [serve arguments](bench/serve_args.json) omit a machine-specific handoff worker that coordinated service restarts. Timing used no validation hooks or profiler.

After all services become healthy, use a fourth terminal.

```bash
python "$LAB/bench/stream.py" "$ROOT/upstream" 0 > period-00.jsonl
```

For the full study repeat periods 1 through 11, restarting all three services after each complete period according to the schedule. Each case lists prompt lengths, output tokens per request and spacing in seconds. The client reconstructs the token stream from public vLLM source commit `ddb0e20caec42a5946b7555d264f674bf84dbe35` and validates both source and token hashes. If needed, fetch that commit in the upstream checkout. The client sends greedy streaming completion requests with explicit IDs and no prefix caching.

These portable launch and replay scripts reproduce the workload specification. They replace the original host-specific process handoff, CPU pinning and monitoring. The replay client uses a local thread barrier in place of three coordinated client processes. The final timings came from the original harness. The portable client does not reproduce machine load or validation instrumentation. Pair runs before computing savings.

## 4. Inspect profiling and accuracy

For a separate profiling service add `--profiler-config` with a writable local trace directory, using the Torch profiler with frontend profiling and stack recording disabled. Warm up on 4,096 input and 18 output tokens, call `POST /start_profile` with `{"delay_iterations":5,"max_iterations":16}`, request 8,192 input and 32 output tokens, then call `POST /stop_profile`. [Trace counts](results/trace.csv) report GPU kernels separately from CPU and CUDA runtime events. Never add host time to GPU time.

For the fixed-selection comparison, break equal scores by ascending block ID, sort the selected IDs into canonical order, and compare the raw contiguous BF16 logits bytes for each call including intermediate prefill. The serving shadow comparison used the same native Top-K rows and restored cache mappings, LRU and counters before the reference pass. The portable streaming client measures latency only. See [fixed selection](results/fixed.csv), [same-step results](results/shadow.csv) and [native Top-K](results/native_topk.csv).
