"""Re-run the upstream tiny QSA startup case with a limited memory fraction."""
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pytest import MonkeyPatch
from tests.conftest import VllmRunner
from tests.models.qwen4_exp.test_qsa_reference import (
    test_qsa_hisparse_starts_with_automatic_cache_layout as check,
)
from vllm.v1.hisparse.runtime import HiSparseRuntime
import sys, os

observed = []
original = HiSparseRuntime.resolve_residency

def counted(self, **kw):
    observed.append(bool(kw.get("qsa_relabel")))
    return original(self, **kw)

with TemporaryDirectory() as d, MonkeyPatch.context() as mp, patch.object(
    HiSparseRuntime, "resolve_residency", counted
):
    check(Path(d),partial(VllmRunner,gpu_memory_utilization=0.08),mp,sys.argv[1])
print("Fused calls",sum(observed),"total",len(observed))
expect = sys.argv[1]=="bfloat16" and os.getenv("VLLM_QSA_FUSE_RESOLVE")=="1"
assert observed and any(observed)==expect,observed
print("PASS",sys.argv[1])
