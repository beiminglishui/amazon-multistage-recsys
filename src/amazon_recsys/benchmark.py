"""Wall-clock measurements for serial warm-cache requests."""

import os
import platform
import shutil
import subprocess
import time
from collections import defaultdict

import numpy as np
import psutil
import torch

from .common import dump, timer
from .pipeline import stages
from .retrieval import fuse, truncate


def resources():
    proc = psutil.Process()
    if os.name == "nt":
        peak = proc.memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    gpu = None
    if torch.cuda.is_available() and shutil.which("nvidia-smi"):
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    return dict(
        cpu=platform.processor() or platform.machine(),
        cores=psutil.cpu_count(),
        memory=psutil.virtual_memory().total,
        peak_rss_bytes=peak,
        gpu_snapshot=gpu,
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        cuda_peak_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
    )


def benchmark(d, rows, index, c, models, choice, out):
    result = {}
    raw = defaultdict(list)
    qs = [d.request(r) for r in rows[: c["bench"]]]
    for mode in ("direct", "coarse100", "coarse50", "rrf100", "rrf50"):
        if c["device"].startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        cpu = time.process_time()
        start = time.perf_counter()
        for j, q in enumerate([qs[i % len(qs)] for i in range(c["warmup"])] + qs):
            if j == c["warmup"]:
                cpu = time.process_time()
                start = time.perf_counter()
            ms = {}
            with timer(ms, "total", c["device"]):
                with timer(ms, "retrieval", c["device"]):
                    routes, trace = next(index.batch([q], controls=False))
                    routes = truncate(routes, c)
                with timer(ms, "rrf"):
                    pool = fuse(routes, choice["weights"], c["rrf_k"])
                stages(q, index, routes, pool, models, c, choice["lam"], mode, clock=ms)
            ms.update(trace["ms"])
            if j >= c["warmup"]:
                raw[mode].append(dict(rid=q.rid, length=len(q.hist), pool=len(pool), ms=ms))
        elapsed = time.perf_counter() - start
        result[mode] = dict(
            qps=len(qs) / elapsed,
            cpu_percent=100 * (time.process_time() - cpu) / elapsed,
            percentiles_ms={
                key: np.percentile([v["ms"][key] for v in raw[mode]], [50, 95, 99]) for key in ms
            },
            **resources(),
        )
    dump(out / "latency.json", raw)
    dump(
        out / "benchmark.json",
        dict(
            modes=result,
            concurrency=1,
            request_batch=1,
            threads=c["threads"],
            warmup=c["warmup"],
            n=len(qs),
            candidate_block=c["chunk"],
            cache="warm in-memory",
        ),
    )
    return result
