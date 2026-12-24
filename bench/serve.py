"""Launch a single service in a pre-built vLLM environment."""
import argparse
import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint")
parser.add_argument("period", type=int, choices=range(12))
parser.add_argument("slot", choices=["0", "2", "3"])
parser.add_argument("--gpu", type=int)
parser.add_argument("--port", type=int)
parser.add_argument("--print-only", action="store_true")
args = parser.parse_args()
schedule = json.loads((root / "schedule.json").read_text())
spec = schedule["blocks"][args.period]
mode = spec["placement"][args.slot]
cmd = json.loads((root / "serve_args.json").read_text())
cmd[0] = sys.executable
cmd[cmd.index("CHECKPOINT")] = args.checkpoint
cmd[cmd.index("--port")+1] = str(args.port or 18000 + int(args.slot))
cmd[cmd.index("--watermark")+1] = spec["wm"]
env = os.environ.copy()
env["CUDA_VISIBLE_DEVICES"] = str(args.gpu if args.gpu is not None else args.slot)
env["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
env["OMP_NUM_THREADS"] = "1"
env.pop("VLLM_QSA_FUSE_RESOLVE", None)
if mode != "Upstream":
    env["VLLM_QSA_FUSE_RESOLVE"] = str(int(mode == "Fusion enabled"))
print(json.dumps({"required_build": mode, "gpu": env["CUDA_VISIBLE_DEVICES"],
                  "VLLM_QSA_FUSE_RESOLVE": env.get("VLLM_QSA_FUSE_RESOLVE"),
                  "argv": cmd}), flush=True)
if not args.print_only:
    os.execve(cmd[0], cmd, env)
