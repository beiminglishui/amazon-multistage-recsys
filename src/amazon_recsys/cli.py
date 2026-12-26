from __future__ import annotations

import argparse
import gzip
import json
import platform
import subprocess
import sys
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .benchmark import benchmark, resources
from .common import digest, dump, seed
from .data import Data
from .evaluation import Evaluation, choose_weights, validate
from .metrics import popular_audit
from .retrieval import Retriever
from .synthetic import generate
from .training import train


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def execute(action, root, out, c, synthetic=False):
    from .report import render

    if action == "report":
        return render(out)
    out.mkdir(exist_ok=True, parents=True)
    if action == "demo" and not (out / "manifest.json").exists():
        if root.exists() and any(root.iterdir()):
            raise ValueError("demo input directory already contains files; choose a new --out")
        generate(root)
    if c["content"] not in ("train", "all") or c["ann"] not in ("flat", "hnsw"):
        raise ValueError("unknown index protocol")
    if c["rebuild"] and c["rolling"]:
        raise ValueError("rebuild and rolling are separate protocols")
    if 0 not in c["grid"] or min(c["grid"]) < 0 or not 0 <= c["max_loss"] <= 1:
        raise ValueError("invalid validation constraints")
    seed(c)
    src = Path(__file__).parent
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    inputs = list(root.glob("*.csv*")) + list(root.glob("*.jsonl*"))
    code = digest(src.glob("*.py"))
    encoder = Path(c["encoder"])
    if c["encoder"] != "hash" and action != "audit" and not encoder.is_dir():
        raise FileNotFoundError("local SentenceTransformer directory required")
    info = dict(
        synthetic=synthetic,
        config=c,
        code=code,
        data=digest(inputs),
        model=digest(p for p in encoder.rglob("*") if p.is_file()) if encoder.is_dir() else "hash",
        python=sys.version,
        platform=platform.platform(),
        deps={
            k: version(k)
            for k in (
                "torch",
                "numpy",
                "scipy",
                "lightgbm",
                "faiss-cpu",
                "scikit-learn",
                "pyarrow",
                "matplotlib",
            )
        },
    )
    if c["encoder"] != "hash" and action != "audit":
        info["deps"].update({k: version(k) for k in ("sentence-transformers", "transformers")})
    manifest = out / "manifest.json"
    if manifest.exists():
        old = read(manifest)
        if any(old.get(k) != v for k, v in info.items()):
            raise ValueError("cache identity changed; select a new --out")
    else:
        dump(manifest, dict(info, commit=git.stdout.strip()))
    d = Data(root, c, out)
    official = not synthetic and c["split"] == "official"
    audit = d.audit(official)
    dump(out / "audit.json", audit)
    print("Synthetic verification" if synthetic else "Local files", audit["stats"], flush=True)
    baseline, sample = popular_audit(d, c["seed"])
    dump(out / "popularity.json", baseline)
    dump(out / "sampled_only.json", sample)
    if official:
        ref = dict(
            zip(
                [
                    "Recall@10",
                    "Recall@20",
                    "Recall@50",
                    "Recall@100",
                    "Recall@300",
                    "NDCG@20",
                    "MRR@20",
                ],
                [0.008711, 0.013979, 0.025757, 0.040855, 0.083547, 0.006346, 0.004255],
            )
        )
        dump(out / "popularity_delta.json", {k: baseline[k] - v for k, v in ref.items()})
    if action == "audit":
        return
    if (
        (
            c["split"] == "official"
            and (d.check["valid_user_anomalies"] or d.check["test_user_anomalies"])
        )
        or d.check["timestamp_invalid"]
        or (c["split"] == "official" and d.check["partition_inversions"])
    ):
        raise ValueError("audit failed")
    models = train(d, c, out)
    if action == "train":
        return
    index = Retriever(d, d.p == 0, c, out / "base", True)
    if (out / "selection.json").exists():
        choice = read(out / "selection.json")
    else:
        print("Selecting on validation", flush=True)
        choice = choose_weights(d, index, c)
        validate(d, index, c, models, choice, out)
    ev = Evaluation(d, c, choice)
    blocks = [ev.rows]
    if c["rolling"]:
        if c["split"] != "global":
            raise ValueError("rolling needs global split")
        cuts = np.unique(
            np.quantile(d.t[ev.rows], np.arange(1, c["rolling"]) / c["rolling"], method="nearest")
        )
        labels = np.searchsorted(cuts, d.t[ev.rows], side="right")
        blocks = [ev.rows[labels == v] for v in np.unique(labels)]
    writer = (
        nullcontext()
        if action == "benchmark"
        else gzip.open(out / "requests.jsonl.gz", "wt", encoding="utf8", compresslevel=2)
    )
    with writer as log:
        for j, rows in enumerate(blocks):
            if c["rolling"] or c["rebuild"]:
                del index
                mask = (d.t < d.t[rows].min()) if c["rolling"] else (d.p < 2)
                index = Retriever(d, mask, c, out / f"replay{j}", True)
                dump(
                    out / f"frequency{j}.json",
                    dict(
                        known=len(index.pop),
                        bins=np.bincount(
                            np.searchsorted([1, 10, 501], index.freq[1:], side="right"), minlength=4
                        ),
                    ),
                )
            print("Testing", j, len(rows), flush=True)
            if j == 0:
                benchmark(d, rows, index, c, models, choice, out)
            if action != "benchmark":
                ev.consume(rows, index, models, log)
    if action == "benchmark":
        return
    score = ev.report()
    if not c["rebuild"] and not c["rolling"] and c["filter"] == "none":
        for key, v in baseline.items():
            if d.freq.astype(bool).sum() >= int(key.split("@")[1]) and not np.isclose(
                score["metrics"]["pop"]["all"][key], v
            ):
                raise AssertionError("popularity mismatch")
    dump(out / "evaluation.json", score)
    dump(out / "resources.json", resources())
    render(out)
    print("Report", out / "report.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["demo", "audit", "train", "evaluate", "benchmark", "report"]
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/demo"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--experiment", action="append", default=[])
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    c = read("configs/demo.json")
    if args.config:
        c.update(read(args.config))
    for name in args.experiment:
        c.update(read("configs/experiments.json")[name])
    if args.cpu:
        c.update(device="cpu", amp=False)
    synthetic = args.action == "demo"
    if not synthetic and not args.data and args.action != "report":
        parser.error("--data is required")
    if (
        not synthetic
        and args.data
        and args.data.name == "data"
        and (args.data.parent / "manifest.json").exists()
    ):
        if read(args.data.parent / "manifest.json").get("synthetic"):
            synthetic = True
    if synthetic and c["encoder"] != "hash":
        parser.error("demo uses hash only")
    with threadpool_limits(limits=c["threads"]):
        execute(
            args.action,
            args.out / "data" if args.action == "demo" else args.data,
            args.out,
            c,
            synthetic,
        )


if __name__ == "__main__":
    main()
