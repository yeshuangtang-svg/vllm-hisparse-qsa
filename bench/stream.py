"""Run one rotation with three already-started local vLLM services."""
import argparse
import concurrent.futures
import hashlib
import json
import math
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = "ddb0e20caec42a5946b7555d264f674bf84dbe35"
FILES = {
    "vllm/v1/hisparse/coordinator.py": "c00ad4f02fe47e590793c63e227bfa40b68ba79f185f9e2589ae05401f5514f7",
    "vllm/v1/hisparse/runtime.py": "89e2598b0376d842330ce3523795ae3b68011731559dac910ded155bc6bcfeb6",
    "csrc/hisparse_kernels.cu": "c94bc2e3480c068ebcdeb27e2cac05a05713a66aad54d55d16c7a05fd8f0c72f",
}
EXPECTED = "e602f4fb4bc6cde861f1b8460b9b7900bc3cbdf62824f07f318568f7abf8bcff"


def post(url, obj):
    return urllib.request.Request(url, data=json.dumps(obj).encode(),
                                  headers={"Content-Type": "application/json"})


def prompts(repo, url):
    ids = []
    for name, expected in FILES.items():
        raw = subprocess.check_output(["git", "-C", repo, "show", f"{SOURCE}:{name}"])
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"source mismatch for {name}")
        text = raw.decode()
        for start in range(0, len(text), 24576):
            req = post(url + "/tokenize", dict(model="lab", add_special_tokens=False,
                                               prompt=text[start:start + 24576]))
            with urllib.request.urlopen(req, timeout=60) as res:
                ids.extend(json.load(res)["tokens"])
    if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != EXPECTED:
        raise ValueError("tokenizer mismatch with the measured prompt stream")
    return ids


def request(url, prompt, output, delay, barrier):
    req = post(url + "/v1/completions", dict(
        model="lab", prompt=prompt, temperature=0, ignore_eos=True, max_tokens=output,
        return_token_ids=True, stream=True, stream_options={"include_usage": True}))
    barrier.wait(timeout=60)
    if delay:
        time.sleep(delay)
    start = time.perf_counter()
    events, result = [], []
    usage = {}
    with urllib.request.urlopen(req, timeout=360) as res:
        for line in res:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            item = json.loads(line[6:])
            if item.get("usage"):
                usage = item["usage"]
            for choice in item.get("choices", []):
                tokens = choice.get("token_ids") or []
                if tokens:
                    events.append((time.perf_counter(), len(tokens)))
                    result.extend(tokens)
    end = time.perf_counter()
    if len(result) != output or usage.get("prompt_tokens") != len(prompt):
        raise RuntimeError("unexpected generation length or missing final usage")
    first = events[0][0]
    gaps = sorted(1000 * (t - events[j - 1][0]) / n
                  for j, (t, n) in enumerate(events) if j)
    return dict(start=start, end=end, ttft=1000*(first-start),
                tpot=1000*(end-first)/(output-1),
                p95itl=gaps[math.ceil(.95*len(gaps))-1] if gaps else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="vLLM git checkout containing the prompt source commit")
    parser.add_argument("period", type=int, choices=range(12))
    parser.add_argument("--ports", nargs=3, type=int, default=[18000, 18002, 18003])
    args = parser.parse_args()
    plan = json.loads((ROOT/"schedule.json").read_text())
    spec = plan["blocks"][args.period]
    urls = {k: f"http://127.0.0.1:{port}" for k, port in zip(plan["order"], args.ports)}
    ids = prompts(args.repo, urls["0"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        for name in spec["scenes"]:
            lens, output, gap = plan["cases"][name]
            for rep in range(-spec["warmups"], spec["reps"]):
                barrier = threading.Barrier(len(urls)*len(lens))
                jobs = {k: [pool.submit(request, url, ids[i*511:i*511+n],
                                        output, gap*i, barrier) for i, n in enumerate(lens)]
                        for k, url in urls.items()}
                for k, futures in jobs.items():
                    rows = [future.result() for future in futures]
                    duration = max(r["end"] for r in rows) - min(r["start"] for r in rows)
                    metrics = {m: statistics.median(r[m] for r in rows)
                               for m in ("ttft", "tpot", "p95itl")}
                    print(json.dumps(dict(period=spec["block"], slot=k,
                                          mode=spec["placement"][k], workload=name,
                                          rep=rep, seconds=duration, **metrics)), flush=True)


if __name__ == "__main__":
    main()
